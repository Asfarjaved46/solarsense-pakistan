"""Stage 11 (Member A): DeepChecks suites for data integrity and drift.

Two suites:
  * integrity - on the raw data (with -999 turned into real nulls and the
    pre-2001 clearness index derived, as validate.py does): duplicates,
    mixed null types, constant columns and the share of nulls. These BLOCK:
    a failure stops CI and the Prefect flow.
  * drift - training years vs test years, per parameter. This REPORTS how much
    the climate data shifts over time; only severe drift (score >= 0.5) blocks.

HTML reports land in reports/deepchecks/ (D uploads them as CI artefacts).

Usage (full data, for the report screenshots):
    python -m solarsense.quality
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from solarsense.config import (
    CLEAN_FILE,
    MAX_MISSING_SHARE,
    POWER_PARAMETERS,
    RAW_DIR,
    REPORTS_DIR,
)
from solarsense.validate import derive_clearness_index, load_raw, replace_fill_values

DEEPCHECKS_DIR = REPORTS_DIR / "deepchecks"

# Same years as B's time split (train 1984-2018, test 2023-2025).
TRAIN_YEARS = range(1984, 2019)
TEST_YEARS = range(2023, 2026)

DRIFT_NOTICE_SCORE = 0.2  # reported as "noticeable drift" in the write-up
DRIFT_BLOCK_SCORE = 0.5  # above this the data is treated as broken
REPORT_SAMPLE_ROWS = 50_000  # the full built-in suite is slow on 460k rows


def _save_html(result, path: Path) -> None:
    """DeepChecks writes 'name (1).html' if the file exists; overwrite instead."""
    path = Path(path)
    path.unlink(missing_ok=True)
    result.save_as_html(str(path))


def _dataset(df: pd.DataFrame):
    from deepchecks.tabular import Dataset

    return Dataset(df[POWER_PARAMETERS].reset_index(drop=True), cat_features=[])


def integrity_suite():
    """The checks that must pass before data is used for training."""
    from deepchecks.tabular import Suite
    from deepchecks.tabular.checks import (
        DataDuplicates,
        IsSingleValue,
        MixedNulls,
        PercentOfNulls,
    )

    return Suite(
        "SolarSense data integrity gate",
        DataDuplicates().add_condition_ratio_less_or_equal(0),
        MixedNulls().add_condition_different_nulls_less_equal_to(1),
        IsSingleValue().add_condition_not_single_value(),
        PercentOfNulls().add_condition_percent_of_nulls_not_greater_than(MAX_MISSING_SHARE),
    )


def run_integrity(raw: pd.DataFrame, out_dir: Path | None = DEEPCHECKS_DIR) -> list[str]:
    """Run the integrity gate on raw data. Returns the names of failed checks
    (empty list = passed). Also saves DeepChecks' full built-in integrity suite
    as an HTML report for the write-up."""
    from deepchecks.tabular.suites import data_integrity

    raw, _ = replace_fill_values(raw)  # -999 -> null, so nulls are counted honestly
    raw = raw.assign(date=pd.to_datetime(raw["date"]))
    raw, _ = derive_clearness_index(raw)  # NASA has no ALLSKY_KT before 2001
    gate = integrity_suite().run(_dataset(raw))

    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _save_html(gate, out_dir / "integrity_gate.html")
        sample = raw.sample(min(len(raw), REPORT_SAMPLE_ROWS), random_state=42)
        data_integrity().run(_dataset(sample)).save_as_html(str(out_dir / "integrity_full.html"))

    return [result.get_header() for result in gate.get_not_passed_checks()]


def split_years(
    df: pd.DataFrame, train_years=TRAIN_YEARS, test_years=TEST_YEARS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    years = pd.to_datetime(df["date"]).dt.year
    return df[years.isin(train_years)], df[years.isin(test_years)]


def run_drift(
    train: pd.DataFrame, test: pd.DataFrame, out_dir: Path | None = DEEPCHECKS_DIR
) -> dict[str, float]:
    """Drift score per parameter between two periods (0 = same distribution)."""
    from deepchecks.tabular.checks import FeatureDrift

    check = FeatureDrift().add_condition_drift_score_less_than(
        max_allowed_numeric_score=DRIFT_NOTICE_SCORE
    )
    result = check.run(train_dataset=_dataset(train), test_dataset=_dataset(test))
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        _save_html(result, Path(out_dir) / "drift.html")
    return {feature: float(info["Drift score"]) for feature, info in result.value.items()}


def severe_drift(scores: dict[str, float]) -> dict[str, float]:
    return {f: s for f, s in scores.items() if s >= DRIFT_BLOCK_SCORE}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run DeepChecks integrity and drift suites.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--clean", type=Path, default=CLEAN_FILE)
    parser.add_argument("--out-dir", type=Path, default=DEEPCHECKS_DIR)
    args = parser.parse_args(argv)

    failed = run_integrity(load_raw(args.raw_dir), args.out_dir)
    print("integrity:", "PASSED" if not failed else f"FAILED {failed}")

    train, test = split_years(pd.read_parquet(args.clean))
    scores = run_drift(train, test, args.out_dir)
    for feature, score in sorted(scores.items(), key=lambda kv: -kv[1]):
        flag = (
            "SEVERE"
            if score >= DRIFT_BLOCK_SCORE
            else ("noticeable" if score >= DRIFT_NOTICE_SCORE else "ok")
        )
        print(f"drift {feature:<18} {score:.3f}  {flag}")
    print(f"HTML reports in {args.out_dir}")
    return 1 if failed or severe_drift(scores) else 0


if __name__ == "__main__":
    sys.exit(main())
