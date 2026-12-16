"""Live models for a forecast of the real tomorrow (Member B).

The evaluated models (train_regression.py, train_classifier.py) use cloud
amount and humidity. NASA POWER publishes cloud amount about 11 weeks late,
and Open-Meteo humidity, which fills NASA's last days, does not match NASA's.
So the API's live forecast uses a second pair of models trained exactly like
the chosen ones, with the same split and settings, on LIVE_FEATURE_COLUMNS
(irradiance, clearness index, temperature, season, place): 20 of the 30 features.

  regression_live   LightGBM, the chosen regression settings
                    (learning rate 0.05, 31 leaves, 1000 trees)
  classifier_live   Random Forest, C's chosen settings (100 trees, depth 20,
                    min leaf 30), threshold tuned on validation F1

Both are saved through the registry like every other model, scored on the same
train / validation / test years, and written to reports/results.csv as tasks
"regression_live" and "classification_live".

Usage:
    python -m solarsense.train_live            # full data, writes results
    python -m solarsense.train_live --save     # ... and offer both to the registry
    python -m solarsense.train_live --smoke    # tiny run on the test fixtures (CI)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from solarsense import train_classifier as tc
from solarsense import train_regression as tr
from solarsense.config import CLEAN_FILE, FIXTURES_DIR, REPORTS_DIR
from solarsense.features import (
    FEATURES_FILE,
    LIVE_FEATURE_COLUMNS,
    SPLITS,
    build_features,
    split_by_time,
)

log = logging.getLogger(__name__)

RESULTS_FILE = REPORTS_DIR / "results.csv"
REGRESSION_NAME = "regression_live"
CLASSIFIER_NAME = "classifier_live"
REGRESSION_TASK = "regression_live"
CLASSIFICATION_TASK = "classification_live"

# The settings chosen on validation for the evaluated models.
LGBM_PARAMS = {"learning_rate": 0.05, "num_leaves": 31, "n_estimators": 1000}
RF_PARAMS = {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 30}
SMOKE_LGBM_PARAMS = {"learning_rate": 0.1, "num_leaves": 15, "n_estimators": 50}
SMOKE_RF_PARAMS = {"n_estimators": 30, "max_depth": 8, "min_samples_leaf": 5}


def _stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def train_regression(parts: dict[str, pd.DataFrame], params: dict) -> tuple[object, dict, list]:
    """Fit the live LightGBM; return (model, registry metrics, results rows)."""
    persistence = tr._evaluate(tr.Candidate("persistence", {}, tr.PersistenceModel(), 0.0), parts)
    cand = tr._fit(
        "lightgbm", params, tr.lgbm_pipeline(columns=LIVE_FEATURE_COLUMNS, **params), parts
    )

    metrics: dict = {"model": "lightgbm", "params": json.dumps(params)}
    for split, prefix in (("train", "train"), ("validation", "val"), ("test", "test")):
        for name, value in cand.scores.get(split, {}).items():
            metrics[f"{prefix}_{name}"] = round(value, 4)
    metrics["persistence_val_rmse"] = round(persistence.val_rmse, 4)
    metrics["skill_vs_persistence"] = round(1 - cand.val_rmse / persistence.val_rmse, 4)
    metrics["features"] = len(LIVE_FEATURE_COLUMNS)
    metrics["trained_at"] = _stamp()

    rows = [
        {
            "task": REGRESSION_TASK,
            "model": c.family,
            "params": json.dumps(c.params),
            "split": split,
            **{k: round(v, 4) for k, v in values.items()},
            "n_rows": len(parts[split]),
            "fit_seconds": round(c.fit_seconds, 1),
            "chosen": c is cand,
            "run_at": metrics["trained_at"],
        }
        for c in (persistence, cand)
        for split, values in c.scores.items()
    ]
    return cand.model, metrics, rows


def train_classifier(parts: dict[str, pd.DataFrame], params: dict) -> tuple[object, dict, list]:
    """Fit the live Random Forest with C's labels; return (model, metrics, rows)."""
    thresholds_map, fallback = tc.compute_monthly_thresholds(parts["train"])
    labels = {
        name: tc.add_low_sun_labels(df, thresholds_map, fallback)
        for name, df in parts.items()
        if len(df)
    }
    if labels["train"].nunique() < 2:
        raise ValueError("training split has only one class; need low-sun and normal days")
    cand = tc._fit_and_tune(
        "random_forest",
        params,
        tc.rf_pipeline(columns=LIVE_FEATURE_COLUMNS, **params),
        parts,
        labels,
        thresholds_map,
    )

    metrics: dict = {
        "model": "random_forest",
        "params": json.dumps(params),
        "threshold": cand.threshold,
        "low_sun_ratio": tc.LOW_SUN_RATIO,
        "low_sun_share_train": round(float(labels["train"].mean()), 4),
    }
    for split, prefix in (("train", "train"), ("validation", "val"), ("test", "test")):
        for name, value in cand.scores.get(split, {}).items():
            metrics[f"{prefix}_{name}"] = round(value, 4)
    metrics["features"] = len(LIVE_FEATURE_COLUMNS)
    metrics["trained_at"] = _stamp()

    rows = [
        {
            "task": CLASSIFICATION_TASK,
            "model": "random_forest",
            "params": json.dumps(params),
            "split": split,
            **{k: round(values[k], 4) for k in ("precision", "recall", "f1", "pr_auc")},
            "threshold": round(cand.threshold, 4),
            "n_rows": len(parts[split]),
            "fit_seconds": round(cand.fit_seconds, 1),
            "chosen": True,
            "run_at": metrics["trained_at"],
        }
        for split, values in cand.scores.items()
    ]
    return cand.model, metrics, rows


def write_results(rows: list[dict], results_file: Path = RESULTS_FILE) -> None:
    """Replace the live rows in the shared results.csv, keeping every other task's."""
    new = pd.DataFrame(rows)
    if results_file.exists():
        old = pd.read_csv(results_file)
        keep = ~old["task"].isin([REGRESSION_TASK, CLASSIFICATION_TASK])
        new = pd.concat([old[keep], new], ignore_index=True)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(results_file, index=False)


def train(
    features: pd.DataFrame | None = None,
    clean: pd.DataFrame | None = None,
    *,
    splits: dict[str, tuple[str, str]] | None = None,
    write: bool = True,
    smoke: bool = False,
) -> dict[str, tuple[object, dict]]:
    """Interface for the Prefect flow: {registry name: (model, metrics)}."""
    if features is None:
        if clean is None:
            raise ValueError("pass features= or clean=")
        features = build_features(clean)
    if smoke and splits is None:
        splits = tr.SMOKE_SPLITS
    parts = split_by_time(features, splits or SPLITS)
    empty = [name for name, df in parts.items() if df.empty and name != "test"]
    if empty:
        raise ValueError(f"no rows in split(s) {empty}; check the data's date range")

    reg, reg_metrics, reg_rows = train_regression(
        parts, SMOKE_LGBM_PARAMS if smoke else LGBM_PARAMS
    )
    clf, clf_metrics, clf_rows = train_classifier(parts, SMOKE_RF_PARAMS if smoke else RF_PARAMS)
    if write:
        write_results(reg_rows + clf_rows)
    return {REGRESSION_NAME: (reg, reg_metrics), CLASSIFIER_NAME: (clf, clf_metrics)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the live models for the real tomorrow.")
    parser.add_argument("--features", type=Path, default=FEATURES_FILE)
    parser.add_argument("--save", action="store_true", help="offer both models to the registry")
    parser.add_argument("--smoke", action="store_true", help="tiny run on the test fixtures")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.smoke:
        from solarsense.validate import load_raw, validate_frame

        clean, _ = validate_frame(load_raw(FIXTURES_DIR))
        features = build_features(clean)
    elif args.features.exists():
        features = pd.read_parquet(args.features)
    else:
        features = build_features(pd.read_parquet(CLEAN_FILE))

    models = train(features, smoke=args.smoke, write=not args.smoke)
    for name, (_, metrics) in models.items():
        shown = {k: v for k, v in metrics.items() if k.startswith(("val_", "test_", "skill"))}
        print(name, json.dumps(shown))
    if args.smoke:
        print("SMOKE OK")

    if args.save:
        from solarsense.registry import save_if_better

        for name, (model, metrics) in models.items():
            promoted = save_if_better(model, name, metrics)
            print(f"{name}: {'saved' if promoted else 'kept the current version'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
