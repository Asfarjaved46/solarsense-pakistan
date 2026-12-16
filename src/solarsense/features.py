"""Stage 4 (Member B): the shared feature table every model trains on.

One row per city per day. The row for day `date` holds only what is known at
the end of that day, and its target is the NEXT day's irradiance:

    features observed up to `date`  ->  target = ALLSKY_SFC_SW_DWN on `target_date`

Naming of lags: `<col>_lag1` is the value on `date` itself (one day before the
target), `_lag2` the day before that, and so on up to `_lag7` (a week before
the target). So "lag k" always means "k days before the day being forecast".

Everything is computed inside each city on a complete daily calendar, so one
city's data never leaks into another's and a missing day is never silently
treated as "yesterday".

The time split lives here too (`split_by_time`), so the regression (B) and
the classifier (C) train, tune and test on exactly the same days:

    train       1984-2018   fit the models
    validation  2019-2022   pick hyper-parameters, thresholds, promotion
    test        2023-2025   reported once at the end

Usage:
    python -m solarsense.features      # data/clean/clean.parquet -> data/features/features.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from solarsense.config import CLEAN_FILE, DATA_DIR, TARGET_COLUMN
from solarsense.validate import extraterrestrial_radiation

FEATURES_FILE = DATA_DIR / "features" / "features.parquet"

# Columns whose recent history is used, and how far back.
LAG_COLUMNS = ["ALLSKY_SFC_SW_DWN", "ALLSKY_KT", "CLOUD_AMT", "RH2M", "T2M"]
LAGS = [1, 2, 3, 7]
ROLLING_COLUMNS = {"ALLSKY_SFC_SW_DWN": "ghi", "CLOUD_AMT": "cloud"}
ROLLING_WINDOWS = [7, 30]
HISTORY_DAYS = max(max(LAGS), max(ROLLING_WINDOWS))  # days of history one row needs

ID_COLUMNS = ["date", "target_date", "city", "province"]
TARGET = "target"

FEATURE_COLUMNS: list[str] = (
    [f"{col}_lag{lag}" for col in LAG_COLUMNS for lag in LAGS]
    + [f"{short}_roll{w}" for short in ROLLING_COLUMNS.values() for w in ROLLING_WINDOWS]
    + ["month", "doy_sin", "doy_cos", "toa_irradiance"]
    + ["latitude", "longitude"]
)

# Inputs NASA POWER publishes too late for a forecast of the real tomorrow:
# cloud amount arrives about 11 weeks late and humidity from Open-Meteo, the
# source that fills NASA's last few days, does not match NASA's (+16 points in
# Lahore). The live models (train_live.py) leave them out.
LIVE_EXCLUDED_COLUMNS = ["CLOUD_AMT", "RH2M"]
LIVE_FEATURE_COLUMNS: list[str] = [
    c
    for c in FEATURE_COLUMNS
    if not any(c.startswith(x) for x in LIVE_EXCLUDED_COLUMNS) and not c.startswith("cloud_")
]

# The time split shared by every model. Inclusive date ranges on `target_date`,
# so the label of every row falls inside its own period.
SPLITS: dict[str, tuple[str, str]] = {
    "train": ("1984-01-01", "2018-12-31"),
    "validation": ("2019-01-01", "2022-12-31"),
    "test": ("2023-01-01", "2025-12-31"),
}


def _city_features(group: pd.DataFrame, with_target: bool) -> pd.DataFrame:
    """Features for one city. `group` must hold a single city."""
    g = group.sort_values("date").set_index("date")
    # complete calendar: a missing day becomes NaN instead of shifting the series
    g = g.asfreq("D")
    out = pd.DataFrame(index=g.index)
    out["city"] = group["city"].iloc[0]
    out["province"] = group["province"].iloc[0]
    out["latitude"] = float(group["latitude"].iloc[0])
    out["longitude"] = float(group["longitude"].iloc[0])

    for col in LAG_COLUMNS:
        for lag in LAGS:
            out[f"{col}_lag{lag}"] = g[col].shift(lag - 1)

    for col, short in ROLLING_COLUMNS.items():
        for w in ROLLING_WINDOWS:
            out[f"{short}_roll{w}"] = g[col].rolling(w, min_periods=w).mean()

    target_date = out.index + pd.Timedelta(days=1)
    doy = target_date.dayofyear
    out["target_date"] = target_date
    out["month"] = target_date.month
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    # sunlight at the top of the atmosphere on the target day: pure astronomy,
    # known in advance, and the ceiling the forecast has to stay under
    out["toa_irradiance"] = extraterrestrial_radiation(out["latitude"].to_numpy(), doy)

    if with_target:
        out[TARGET] = g[TARGET_COLUMN].shift(-1)
    return out.rename_axis("date").reset_index()


def build_features(
    clean: pd.DataFrame,
    *,
    with_target: bool = True,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Turn the clean daily table (validate.py output) into the feature table.

    Returns columns ID_COLUMNS + FEATURE_COLUMNS (+ `target`), one row per city
    per day, sorted by city and date. Rows without a full history (the first
    30 days of each city) or without a next day are dropped. `columns` names
    the features a row must have (default FEATURE_COLUMNS); the live models
    pass LIVE_FEATURE_COLUMNS, so a missing cloud value does not drop the row.
    """
    columns_needed = FEATURE_COLUMNS if columns is None else columns
    needed = {"date", "city", "province", "latitude", "longitude", *LAG_COLUMNS}
    missing = needed - set(clean.columns)
    if missing:
        raise ValueError(f"clean data is missing columns: {sorted(missing)}")

    df = clean.copy()
    df["date"] = pd.to_datetime(df["date"])
    frames = [_city_features(group, with_target) for _, group in df.groupby("city", sort=True)]
    out = pd.concat(frames, ignore_index=True)

    keep = ID_COLUMNS + FEATURE_COLUMNS + ([TARGET] if with_target else [])
    out = out[keep].dropna(subset=columns_needed + ([TARGET] if with_target else []))
    out["month"] = out["month"].astype("int64")
    return out.sort_values(["city", "date"]).reset_index(drop=True)


def features_for_prediction(
    history: pd.DataFrame, columns: list[str] | None = None
) -> pd.DataFrame:
    """Feature row(s) for forecasting the day after the last date in `history`.

    `history` is clean daily data (same columns as validate.py output) for one
    or more cities, with at least HISTORY_DAYS (30) consecutive days each.
    Returns one row per city: the features for tomorrow's forecast. `columns`
    as in build_features.
    """
    table = build_features(history, with_target=False, columns=columns)
    if table.empty:
        raise ValueError(f"need at least {HISTORY_DAYS} consecutive days of history per city")
    return table.groupby("city", sort=True).tail(1).reset_index(drop=True)


def split_by_time(
    df: pd.DataFrame,
    splits: dict[str, tuple[str, str]] | None = None,
    date_column: str = "target_date",
) -> dict[str, pd.DataFrame]:
    """Split a table into train / validation / test by date.

    Uses `target_date`, so each label belongs to exactly one period. Pass
    `splits` to override the periods (the CI smoke run on two fixture years does).
    """
    splits = splits or SPLITS
    dates = pd.to_datetime(df[date_column])
    return {
        name: df[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
        for name, (start, end) in splits.items()
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the shared feature table.")
    parser.add_argument("--clean", type=Path, default=CLEAN_FILE)
    parser.add_argument("--out", type=Path, default=FEATURES_FILE)
    args = parser.parse_args(argv)

    table = build_features(pd.read_parquet(args.clean))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out, index=False)
    sizes = {name: len(part) for name, part in split_by_time(table).items()}
    print(f"{len(table):,} rows x {len(FEATURE_COLUMNS)} features -> {args.out}")
    print("split:", ", ".join(f"{k} {v:,}" for k, v in sizes.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
