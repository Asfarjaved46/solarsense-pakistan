"""Stage 3 (Member A): validate and clean the raw NASA POWER data.

Steps, in order:
  1. Replace NASA's -999 marker with a real missing value.
  2. Put every city on a complete daily calendar, so absent dates count as gaps.
  3. Derive the clearness index (ALLSKY_KT) where NASA leaves it out. NASA only
     publishes it from 2001; before that it is computed as ground irradiance /
     top-of-atmosphere irradiance (FAO-56 formula). On 2001-2025, where both
     exist, this matches NASA's own value with correlation 0.999, MAE 0.005.
  4. Measure the missing share per parameter (reported, and checked).
  5. Fill gaps of up to MAX_GAP_DAYS by linear interpolation; drop longer gaps.
  6. Check: columns present, values in range, no duplicate or future dates,
     missing share below MAX_MISSING_SHARE.

If any check fails the script exits with status 1, which stops CI and Prefect.

Usage:
    python -m solarsense.validate                    # data/raw -> data/clean/clean.parquet
    python -m solarsense.validate tests/fixtures     # what CI runs
    python -m solarsense.validate --check-only       # validate without writing
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from solarsense.config import (
    CLEAN_FILE,
    FILL_VALUE,
    MAX_GAP_DAYS,
    MAX_MISSING_SHARE,
    POWER_PARAMETERS,
    RAW_COLUMNS,
    RAW_DIR,
    REPORTS_DIR,
    VALID_RANGES,
)

log = logging.getLogger(__name__)


class DataValidationError(Exception):
    """Raised when the data breaks one or more quality rules."""

    def __init__(self, failures: list[str]):
        self.failures = failures
        super().__init__("Data validation failed:\n  - " + "\n  - ".join(failures))


@dataclass
class QualityReport:
    """What validation found. Saved to reports/data_quality.json for the write-up."""

    rows_in: int = 0
    rows_out: int = 0
    cities: int = 0
    date_min: str = ""
    date_max: str = ""
    fill_values_replaced: int = 0
    calendar_days_added: int = 0
    kt_missing_before_derivation: float = 0.0
    kt_values_derived: int = 0
    missing_share: dict[str, float] = field(default_factory=dict)
    values_interpolated: int = 0
    rows_dropped_long_gaps: int = 0
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


# --- cleaning steps ------------------------------------------------------------


def replace_fill_values(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """-999 (and anything below it) means 'no data' in NASA POWER."""
    df = df.copy()
    values = df[POWER_PARAMETERS]
    mask = values <= FILL_VALUE
    df[POWER_PARAMETERS] = values.mask(mask)
    return df, int(mask.sum().sum())


def complete_calendar(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Give every city one row per day between its first and last date.

    A date NASA skipped entirely becomes a row of missing values, so it is
    treated as a gap rather than silently disappearing.
    """
    frames = []
    added = 0
    for _city, group in df.groupby("city", sort=True):
        group = group.sort_values("date").drop_duplicates("date", keep="first")
        full = pd.date_range(group["date"].min(), group["date"].max(), freq="D")
        filled = group.set_index("date").reindex(full)
        added += len(full) - len(group)
        for col in ["city", "province", "latitude", "longitude"]:
            filled[col] = group[col].iloc[0]
        frames.append(filled.rename_axis("date").reset_index())
    out = pd.concat(frames, ignore_index=True) if frames else df.iloc[0:0]
    return out[RAW_COLUMNS], added


def extraterrestrial_radiation(latitude_deg, day_of_year):
    """Daily sunlight at the top of the atmosphere, kWh/m^2/day (FAO-56, eq. 21).

    Depends only on latitude and date, so it is exact for any year.
    """
    phi = np.radians(np.asarray(latitude_deg, dtype=float))
    j = np.asarray(day_of_year, dtype=float)
    dr = 1 + 0.033 * np.cos(2 * np.pi * j / 365)  # inverse Earth-Sun distance
    decl = 0.409 * np.sin(2 * np.pi * j / 365 - 1.39)  # solar declination, rad
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(decl), -1, 1))  # sunset hour angle
    ra_mj = (
        (24 * 60 / np.pi)
        * 0.0820
        * dr
        * (ws * np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.sin(ws))
    )
    return ra_mj / 3.6  # MJ/m^2/day -> kWh/m^2/day


def derive_clearness_index(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Fill missing ALLSKY_KT as ALLSKY_SFC_SW_DWN / top-of-atmosphere irradiance."""
    df = df.copy()
    missing = df["ALLSKY_KT"].isna() & df["ALLSKY_SFC_SW_DWN"].notna()
    if missing.any():
        toa = extraterrestrial_radiation(
            df.loc[missing, "latitude"], df.loc[missing, "date"].dt.dayofyear
        )
        df.loc[missing, "ALLSKY_KT"] = (df.loc[missing, "ALLSKY_SFC_SW_DWN"] / toa).clip(0, 1)
    return df, int(missing.sum())


def gap_lengths(is_missing: pd.Series) -> pd.Series:
    """For each missing value, the length of the run of missing values it sits in
    (0 where the value is present). [ok, nan, nan, ok, nan] -> [0, 2, 2, 0, 1]."""
    run_id = (~is_missing).cumsum()
    lengths = is_missing.groupby(run_id).transform("sum")
    return lengths.where(is_missing, 0).astype(int)


def fill_short_gaps(df: pd.DataFrame, max_gap: int = MAX_GAP_DAYS) -> tuple[pd.DataFrame, int, int]:
    """Interpolate gaps of up to `max_gap` days inside each city, then drop rows
    that still have a missing value (long gaps, or gaps at the series edges).

    Returns (clean frame, values interpolated, rows dropped).
    Expects one row per city per day (see complete_calendar).
    """
    frames = []
    interpolated = 0
    for _, group in df.groupby("city", sort=True):
        group = group.sort_values("date").copy()
        for col in POWER_PARAMETERS:
            series = group[col]
            missing = series.isna()
            if not missing.any():
                continue
            short = missing & (gap_lengths(missing).to_numpy() <= max_gap)
            filled = series.interpolate(method="linear", limit_area="inside")
            # only keep interpolated values that sit inside a short gap
            group[col] = series.where(~short, filled)
            interpolated += int((short & group[col].notna()).sum())
        frames.append(group)
    out = pd.concat(frames, ignore_index=True) if frames else df.copy()
    before = len(out)
    out = out.dropna(subset=POWER_PARAMETERS).reset_index(drop=True)
    return out, interpolated, before - len(out)


# --- checks --------------------------------------------------------------------------


def check_columns(df: pd.DataFrame) -> list[str]:
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    return [f"missing columns: {missing}"] if missing else []


def check_missing_share(share: dict[str, float], limit: float = MAX_MISSING_SHARE) -> list[str]:
    return [
        f"{col} is missing on {s:.1%} of days (limit {limit:.0%})"
        for col, s in share.items()
        if s > limit
    ]


def check_ranges(df: pd.DataFrame) -> list[str]:
    failures = []
    for col, (low, high) in VALID_RANGES.items():
        values = df[col].dropna()
        bad = values[(values < low) | (values > high)]
        if len(bad):
            failures.append(
                f"{col}: {len(bad)} values outside [{low}, {high}] "
                f"(min {values.min():.2f}, max {values.max():.2f})"
            )
    return failures


def check_duplicates(df: pd.DataFrame) -> list[str]:
    dupes = int(df.duplicated(subset=["city", "date"]).sum())
    return [f"{dupes} duplicate (city, date) rows"] if dupes else []


def check_duplicate_locations(df: pd.DataFrame) -> list[str]:
    """Two cities whose every variable matches sit in the same NASA weather grid
    cell (~50 km), which would silently double-count one location.

    Irradiance alone is not enough: NASA's solar data uses a coarser ~1 degree
    grid, so nearby cities can share sunlight values while their weather differs.
    """
    rounded = df.set_index("city")[POWER_PARAMETERS].round(3)
    signature = rounded.groupby(level="city").apply(lambda g: hash(tuple(map(tuple, g.to_numpy()))))
    failures = []
    for _, cities in signature.groupby(signature):
        if len(cities) > 1:
            names = sorted(cities.index)
            failures.append(f"{' and '.join(names)} have identical data (same NASA grid cell)")
    return failures


def check_future_dates(df: pd.DataFrame, today: pd.Timestamp | None = None) -> list[str]:
    today = (today or pd.Timestamp.today()).normalize()
    future = int((df["date"] > today).sum())
    return [f"{future} rows dated after {today.date()}"] if future else []


# --- pipeline -------------------------------------------------------------------------


def validate_frame(
    raw: pd.DataFrame, *, raise_on_failure: bool = True
) -> tuple[pd.DataFrame, QualityReport]:
    """Clean a raw table and check it. Returns (clean table, report).

    Raises DataValidationError if any rule fails (unless raise_on_failure=False).
    """
    report = QualityReport(rows_in=len(raw))
    report.failures += check_columns(raw)
    if report.failures:
        if raise_on_failure:
            raise DataValidationError(report.failures)
        return raw, report

    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    # checks that need the data as delivered, before any reshaping
    report.failures += check_duplicates(df)
    report.failures += check_future_dates(df)

    df, report.fill_values_replaced = replace_fill_values(df)
    df, report.calendar_days_added = complete_calendar(df)
    report.kt_missing_before_derivation = round(float(df["ALLSKY_KT"].isna().mean()), 4)
    df, report.kt_values_derived = derive_clearness_index(df)
    report.missing_share = {col: round(float(df[col].isna().mean()), 4) for col in POWER_PARAMETERS}
    report.failures += check_missing_share(report.missing_share)

    df, report.values_interpolated, report.rows_dropped_long_gaps = fill_short_gaps(df)
    report.failures += check_ranges(df)
    report.failures += check_duplicate_locations(df)

    df = df.sort_values(["city", "date"]).reset_index(drop=True)
    report.rows_out = len(df)
    report.cities = int(df["city"].nunique())
    if len(df):
        report.date_min = str(df["date"].min().date())
        report.date_max = str(df["date"].max().date())

    if report.failures and raise_on_failure:
        raise DataValidationError(report.failures)
    return df, report


def load_raw(raw_dir: Path | str = RAW_DIR) -> pd.DataFrame:
    """Concatenate every <city>.parquet in a folder into one table."""
    files = sorted(Path(raw_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No .parquet files in {raw_dir}; run `python -m solarsense.ingest`"
        )
    return pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)


def validate_dir(
    raw_dir: Path | str = RAW_DIR,
    out_file: Path | str | None = CLEAN_FILE,
    report_file: Path | str | None = REPORTS_DIR / "data_quality.json",
) -> tuple[pd.DataFrame, QualityReport]:
    """Load, clean and check a folder of raw files; write outputs if asked.

    The report is written even when validation fails, so the failure is visible.
    """
    raw = load_raw(raw_dir)
    clean, report = validate_frame(raw, raise_on_failure=False)
    if report_file:
        Path(report_file).parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(report) | {"passed": report.passed, "source": str(raw_dir)}
        Path(report_file).write_text(json.dumps(payload, indent=2))
    if not report.passed:
        raise DataValidationError(report.failures)
    if out_file:
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        clean.to_parquet(out_file, index=False)
    return clean, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and clean raw NASA POWER data.")
    parser.add_argument("raw_dir", nargs="?", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=CLEAN_FILE)
    parser.add_argument("--report", type=Path, default=REPORTS_DIR / "data_quality.json")
    parser.add_argument("--check-only", action="store_true", help="do not write the clean file")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        clean, report = validate_dir(
            args.raw_dir, None if args.check_only else args.out, args.report
        )
    except (DataValidationError, FileNotFoundError) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1

    worst = max(report.missing_share.items(), key=lambda kv: kv[1], default=("-", 0.0))
    print(
        f"PASSED: {report.cities} cities, {report.rows_out:,} rows "
        f"({report.date_min} to {report.date_max}); "
        f"{report.fill_values_replaced:,} -999 values, "
        f"{report.values_interpolated:,} interpolated, "
        f"{report.rows_dropped_long_gaps:,} rows dropped; "
        f"{report.kt_values_derived:,} ALLSKY_KT derived; "
        f"most missing: {worst[0]} {worst[1]:.2%}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
