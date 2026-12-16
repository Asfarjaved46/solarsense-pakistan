"""Stage 6 (Member C): predict whether tomorrow will be a low-sun day (classification).

Low-sun label definition (computed from training years only to avoid leakage):
    For each (city, calendar month), compute mean next-day irradiance on the
    training split (1984-2018). A day has label = 1 if tomorrow's irradiance
    is below 70% of that city-month normal, else 0.

Models compared on Member B's shared feature table and time split:
    logistic_regression   StandardScaler + LogisticRegression(class_weight="balanced")
    random_forest         RandomForestClassifier(class_weight="balanced"), small grid

Decision thresholds are tuned on the validation years (2019-2022) to maximise F1,
and test metrics (2023-2025) are evaluated once using that fixed threshold.

Usage:
    python -m solarsense.train_classifier              # full data, writes results + plots
    python -m solarsense.train_classifier --save       # ... and offer the best to the registry
    python -m solarsense.train_classifier --smoke      # tiny run on tests/fixtures (CI)
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from solarsense.config import CLEAN_FILE, FIXTURES_DIR, REPORTS_DIR
from solarsense.features import (
    FEATURE_COLUMNS,
    FEATURES_FILE,
    SPLITS,
    TARGET,
    build_features,
    split_by_time,
)
from solarsense.model_wrappers import ThresholdClassifier

log = logging.getLogger(__name__)

TASK = "classification"
MODEL_NAME = "classifier"
LOW_SUN_RATIO = 0.70
RESULTS_FILE = REPORTS_DIR / "results.csv"
GRID_FILE = REPORTS_DIR / "classification_grid.csv"

THRESHOLDS = np.linspace(0.10, 0.90, 81)
RF_GRID = {
    "n_estimators": [50, 100],
    "max_depth": [12, 20],
    "min_samples_leaf": [10, 30],
}

SMOKE_SPLITS = {
    "train": ("2023-01-01", "2023-12-31"),
    "validation": ("2024-01-01", "2024-06-30"),
    "test": ("2024-07-01", "2024-12-31"),
}
SMOKE_RF_GRID = {"n_estimators": [30], "max_depth": [8], "min_samples_leaf": [5]}


# --- labeling --------------------------------------------------------------------


def compute_monthly_thresholds(
    train_df: pd.DataFrame,
) -> tuple[dict[tuple[str, int], float], float]:
    """Mean target irradiance per (city, calendar month) computed on training data only."""
    grouped = train_df.groupby(["city", "month"])[TARGET].mean()
    thresholds = {(str(city), int(month)): float(val) for (city, month), val in grouped.items()}
    fallback = float(train_df[TARGET].mean())
    return thresholds, fallback


def add_low_sun_labels(
    df: pd.DataFrame,
    thresholds: dict[tuple[str, int], float],
    fallback_mean: float,
    ratio: float = LOW_SUN_RATIO,
) -> pd.Series:
    """Binary label: 1 if target irradiance < ratio * city-month training mean, else 0."""
    city_month_norm = [
        thresholds.get((str(c), int(m)), fallback_mean)
        for c, m in zip(df["city"], df["month"], strict=True)
    ]
    cutoff = ratio * np.asarray(city_month_norm, dtype=float)
    return pd.Series((df[TARGET].to_numpy(dtype=float) < cutoff).astype(int), index=df.index)


def low_sun_share_by_city(df: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Share of low-sun days per city (ordered highest to lowest)."""
    frame = pd.DataFrame(
        {
            "city": df["city"].to_numpy(),
            "low_sun": labels.to_numpy(dtype=int),
            TARGET: df[TARGET].to_numpy(dtype=float),
        }
    )
    summary = (
        frame.groupby("city", as_index=True)
        .agg(
            n_days=("low_sun", "size"),
            n_low_sun=("low_sun", "sum"),
            low_sun_share=("low_sun", "mean"),
            mean_irradiance=(TARGET, "mean"),
        )
        .sort_values("low_sun_share", ascending=False)
    )
    return summary


# --- models & threshold wrapper --------------------------------------------------


def _select_features(columns: list[str] | None = None) -> ColumnTransformer:
    return ColumnTransformer(
        [("features", "passthrough", list(columns or FEATURE_COLUMNS))],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def logistic_pipeline(c_reg: float = 1.0) -> Pipeline:
    return Pipeline(
        [
            ("select", _select_features()),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=c_reg,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def rf_pipeline(columns: list[str] | None = None, **params) -> Pipeline:
    model = RandomForestClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        **params,
    )
    return Pipeline([("select", _select_features(columns)), ("model", model)])


# --- scoring & tuning ------------------------------------------------------------


def tune_threshold(y_true, probs, grid: np.ndarray = THRESHOLDS) -> tuple[float, float]:
    """Find the probability cutoff on validation data that maximises F1."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=float)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        score = float(f1_score(y_arr, p_arr >= t, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 4), best_f1


def score_split(y_true, probs, threshold: float) -> tuple[dict[str, float], np.ndarray]:
    """Compute precision, recall, F1, PR-AUC, accuracy and 2x2 confusion matrix."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=float)
    y_pred = (p_arr >= threshold).astype(int)
    pr_auc = float(average_precision_score(y_arr, p_arr)) if len(np.unique(y_arr)) > 1 else 0.0
    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1])
    metrics = {
        "precision": float(precision_score(y_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_arr, y_pred, zero_division=0)),
        "pr_auc": pr_auc,
        "accuracy": float(accuracy_score(y_arr, y_pred)),
    }
    return metrics, cm


@dataclass
class Candidate:
    family: str
    params: dict
    model: ThresholdClassifier
    threshold: float
    fit_seconds: float
    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    confusion_matrices: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def val_f1(self) -> float:
        return self.scores["validation"]["f1"]


def _fit_and_tune(
    family: str,
    params: dict,
    estimator: Pipeline,
    parts: dict[str, pd.DataFrame],
    labels: dict[str, pd.Series],
    thresholds_map: dict[tuple[str, int], float],
) -> Candidate:
    train_df = parts["train"]
    y_train = labels["train"]
    start = time.perf_counter()
    estimator.fit(train_df, y_train)
    seconds = time.perf_counter() - start

    val_probs = estimator.predict_proba(parts["validation"])[:, 1]
    best_t, _ = tune_threshold(labels["validation"], val_probs)
    wrapped = ThresholdClassifier(
        estimator=estimator,
        threshold=best_t,
        city_month_means=thresholds_map,
        low_sun_ratio=LOW_SUN_RATIO,
    )

    cand = Candidate(family, params, wrapped, best_t, seconds)
    for split, df in parts.items():
        if len(df):
            probs = wrapped.predict_proba(df)[:, 1]
            sc, cm = score_split(labels[split], probs, best_t)
            cand.scores[split] = sc
            cand.confusion_matrices[split] = cm

    log.info(
        "%-20s %-55s val F1 %.4f  PR-AUC %.4f  t=%.2f  (%.1fs)",
        family,
        json.dumps(params),
        cand.val_f1,
        cand.scores["validation"]["pr_auc"],
        best_t,
        seconds,
    )
    return cand


@dataclass
class ClassificationRun:
    """Everything one classification training run produced."""

    parts: dict[str, pd.DataFrame]
    labels: dict[str, pd.Series]
    city_month_means: dict[tuple[str, int], float]
    baseline: Candidate
    best_rf: Candidate | None
    grid: list[Candidate]
    best: Candidate

    def all_models(self) -> dict[str, Candidate]:
        models = {"logistic_regression": self.baseline}
        if self.best_rf is not None:
            models["random_forest"] = self.best_rf
        return models


def run_experiments(
    features: pd.DataFrame,
    *,
    splits: dict[str, tuple[str, str]] | None = None,
    rf_grid: dict[str, list] = RF_GRID,
) -> ClassificationRun:
    parts = split_by_time(features, splits or SPLITS)
    empty = [name for name, df in parts.items() if df.empty and name != "test"]
    if empty:
        raise ValueError(f"no rows in split(s) {empty}; check the data's date range")

    thresholds_map, fallback = compute_monthly_thresholds(parts["train"])
    labels = {
        name: add_low_sun_labels(df, thresholds_map, fallback)
        for name, df in parts.items()
        if len(df)
    }

    if labels["train"].nunique() < 2:
        raise ValueError("training split has only one class; need low-sun and normal days")

    baseline = _fit_and_tune(
        "logistic_regression",
        {"C": 1.0, "class_weight": "balanced"},
        logistic_pipeline(c_reg=1.0),
        parts,
        labels,
        thresholds_map,
    )

    grid: list[Candidate] = []
    keys = list(rf_grid)
    for values in itertools.product(*(rf_grid[k] for k in keys)):
        params = dict(zip(keys, values, strict=True))
        grid.append(
            _fit_and_tune(
                "random_forest",
                params,
                rf_pipeline(**params),
                parts,
                labels,
                thresholds_map,
            )
        )

    best_rf = max(grid, key=lambda c: c.val_f1) if grid else None
    candidates = [baseline] + ([best_rf] if best_rf is not None else [])
    best = max(candidates, key=lambda c: c.val_f1)
    return ClassificationRun(parts, labels, thresholds_map, baseline, best_rf, grid, best)


# --- reporting & registry --------------------------------------------------------


def metrics_for_registry(run: ClassificationRun) -> dict:
    """Flat dict for the registry (must contain `val_f1`), Prefect alert and /model-info."""
    best = run.best
    metrics: dict = {
        "model": best.family,
        "params": json.dumps(best.params),
        "threshold": best.threshold,
        "low_sun_ratio": LOW_SUN_RATIO,
        "low_sun_share_train": round(float(run.labels["train"].mean()), 4),
    }
    for split in ("train", "validation", "test"):
        prefix = {"train": "train", "validation": "val", "test": "test"}[split]
        for name, value in best.scores.get(split, {}).items():
            metrics[f"{prefix}_{name}"] = round(value, 4)
    metrics["baseline_val_f1"] = round(run.baseline.val_f1, 4)
    metrics["baseline_val_pr_auc"] = round(run.baseline.scores["validation"]["pr_auc"], 4)
    metrics["trained_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    return metrics


def results_rows(run: ClassificationRun) -> pd.DataFrame:
    """One row per (model, split) for reports/results.csv."""
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    rows = []
    for name, cand in run.all_models().items():
        for split, values in cand.scores.items():
            rows.append(
                {
                    "task": TASK,
                    "model": name,
                    "params": json.dumps(cand.params),
                    "split": split,
                    "precision": round(values["precision"], 4),
                    "recall": round(values["recall"], 4),
                    "f1": round(values["f1"], 4),
                    "pr_auc": round(values["pr_auc"], 4),
                    "threshold": round(cand.threshold, 4),
                    "n_rows": len(run.parts[split]),
                    "fit_seconds": round(cand.fit_seconds, 1),
                    "chosen": name == run.best.family,
                    "run_at": stamp,
                }
            )
    return pd.DataFrame(rows)


def grid_rows(run: ClassificationRun) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": c.family,
                **c.params,
                "threshold": round(c.threshold, 4),
                "train_f1": round(c.scores["train"]["f1"], 4),
                "val_f1": round(c.val_f1, 4),
                "val_precision": round(c.scores["validation"]["precision"], 4),
                "val_recall": round(c.scores["validation"]["recall"], 4),
                "val_pr_auc": round(c.scores["validation"]["pr_auc"], 4),
                "fit_seconds": round(c.fit_seconds, 1),
            }
            for c in run.grid
        ]
    )


def write_results(run: ClassificationRun, results_file: Path = RESULTS_FILE) -> None:
    """Replace classification rows in the shared results.csv, keeping other tasks' rows."""
    new = results_rows(run)
    if results_file.exists():
        old = pd.read_csv(results_file)
        new = pd.concat([old[old["task"] != TASK], new], ignore_index=True)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(results_file, index=False)
    grid_rows(run).to_csv(results_file.parent / GRID_FILE.name, index=False)


# --- public interfaces (Prefect + API) -------------------------------------------


def train(
    features: pd.DataFrame | None = None,
    clean: pd.DataFrame | None = None,
    *,
    splits: dict[str, tuple[str, str]] | None = None,
    write: bool = True,
    smoke: bool = False,
):
    """Interface for the Prefect flow: returns (best model, metrics dict)."""
    if features is None:
        if clean is None:
            raise ValueError("pass features= or clean=")
        features = build_features(clean)
    run = run_experiments(
        features,
        splits=SMOKE_SPLITS if smoke and splits is None else splits,
        rf_grid=SMOKE_RF_GRID if smoke else RF_GRID,
    )
    if write:
        write_results(run)
    return run.best.model, metrics_for_registry(run)


def predict_low_sun(features: pd.DataFrame, model=None) -> dict | list[dict]:
    """Predict low-sun warning probability and yes/no flag for API feature rows.

    Returns a single dict when `features` has one row, or a list of dicts for
    multiple rows (for batch endpoints).
    """
    if model is None:
        from solarsense.registry import load_latest

        model = load_latest(MODEL_NAME)
    if features.empty:
        raise ValueError("features DataFrame is empty")

    probs = model.predict_proba(features)[:, 1]
    preds = model.predict(features)
    threshold = float(getattr(model, "threshold", 0.5))

    results = []
    for idx, (_, row) in enumerate(features.iterrows()):
        prob = round(float(probs[idx]), 4)
        flag = bool(int(preds[idx]))
        item = {
            "probability": prob,
            "low_sun": flag,
            "warning": "yes" if flag else "no",
            "threshold": round(threshold, 4),
        }
        if "city" in features.columns:
            item["city"] = str(row["city"])
        if "target_date" in features.columns:
            item["target_date"] = str(pd.Timestamp(row["target_date"]).date())
        results.append(item)
    return results[0] if len(results) == 1 else results


def _print_table(run: ClassificationRun) -> None:
    df = results_rows(run)
    print("\nLow-sun classification metrics (F1 / PR-AUC)")
    cols = ["model", "split", "precision", "recall", "f1", "pr_auc", "threshold"]
    print(df[cols].to_string(index=False))
    print(f"\nchosen: {run.best.family} {run.best.params} (threshold={run.best.threshold})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the low-sun warning classifier.")
    parser.add_argument("--features", type=Path, default=FEATURES_FILE)
    parser.add_argument("--clean", type=Path, default=CLEAN_FILE)
    parser.add_argument("--save", action="store_true", help="offer the best model to the registry")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--smoke", action="store_true", help="tiny run on tests/fixtures; writes nothing"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.smoke:
        from solarsense.validate import load_raw, validate_frame

        clean, _ = validate_frame(load_raw(FIXTURES_DIR))
        features = build_features(clean)
        run = run_experiments(features, splits=SMOKE_SPLITS, rf_grid=SMOKE_RF_GRID)
        _print_table(run)
        print("SMOKE OK")
        return 0

    if args.features.exists():
        features = pd.read_parquet(args.features)
    else:
        features = build_features(pd.read_parquet(args.clean))

    run = run_experiments(features)
    write_results(run)
    _print_table(run)
    print(f"results -> {RESULTS_FILE}")

    if not args.no_plots:
        from solarsense.classification_analysis import analyse

        out = analyse(run)
        print(f"plots and tables -> {out}")

    if args.save:
        from solarsense.registry import save_if_better

        promoted = save_if_better(run.best.model, MODEL_NAME, metrics_for_registry(run))
        print("registry:", "promoted" if promoted else "kept the current model")
    return 0


if __name__ == "__main__":
    sys.exit(main())
