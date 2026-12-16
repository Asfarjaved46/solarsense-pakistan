"""Stage 5 (Member B): forecast tomorrow's irradiance for a city (regression).

Four models, all scored the same way (RMSE, MAE, R^2 on train / validation / test):

  persistence   tomorrow = today                     (baseline 1)
  climatology   tomorrow = the city's average for that calendar day,
                computed on the training years       (baseline 2)
  ridge         linear model on scaled features; alpha picked on validation
  lightgbm      gradient-boosted trees; small grid picked on validation

The best of ridge / lightgbm on validation RMSE is returned (and, in the
Prefect flow, offered to the registry). Every model's scores go to
reports/results.csv; every grid candidate to reports/regression_grid.csv.

Each trained model is a scikit-learn Pipeline whose first step picks
FEATURE_COLUMNS out of a DataFrame, so callers can pass the whole feature
table (or the row from features_for_prediction) straight to .predict().

Usage:
    python -m solarsense.train_regression              # full data, writes results + plots
    python -m solarsense.train_regression --save       # ... and offer the best to the registry
    python -m solarsense.train_regression --smoke      # tiny run on the test fixtures (CI)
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
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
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

log = logging.getLogger(__name__)

TASK = "regression"
RESULTS_FILE = REPORTS_DIR / "results.csv"
GRID_FILE = REPORTS_DIR / "regression_grid.csv"

RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]
LGBM_GRID = {
    "learning_rate": [0.05, 0.1],
    "num_leaves": [31, 127],
    "n_estimators": [300, 1000],
}
# CI smoke run: two fixture years, one tiny model each
SMOKE_SPLITS = {
    "train": ("2023-01-01", "2023-12-31"),
    "validation": ("2024-01-01", "2024-06-30"),
    "test": ("2024-07-01", "2024-12-31"),
}
SMOKE_LGBM_GRID = {"learning_rate": [0.1], "num_leaves": [15], "n_estimators": [50]}
SMOKE_RIDGE_ALPHAS = [1.0]


# --- baselines ---------------------------------------------------------------------


class PersistenceModel(BaseEstimator, RegressorMixin):
    """Tomorrow's irradiance = today's."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.asarray(X["ALLSKY_SFC_SW_DWN_lag1"], dtype=float)


class ClimatologyModel(BaseEstimator, RegressorMixin):
    """Tomorrow's irradiance = that city's mean for the same calendar day.

    Day-of-year means are smoothed with a +/-7 day circular window, so each
    value averages ~35 years x 15 days instead of 35 noisy single days.
    Falls back to the city-month mean, then the overall mean.
    """

    def __init__(self, window: int = 7):
        self.window = window

    def fit(self, X, y):
        df = pd.DataFrame(
            {
                "city": np.asarray(X["city"]),
                "doy": pd.to_datetime(X["target_date"]).dt.dayofyear.to_numpy(),
                "month": np.asarray(X["month"]),
                "y": np.asarray(y, dtype=float),
            }
        )
        table = df.pivot_table(index="city", columns="doy", values="y", aggfunc="mean")
        table = table.reindex(columns=range(1, 367))
        # circular smoothing across the year boundary
        w = self.window
        wrapped = pd.concat([table.iloc[:, -w:], table, table.iloc[:, :w]], axis=1)
        smooth = wrapped.T.rolling(2 * w + 1, center=True, min_periods=1).mean().T
        self.doy_means_ = smooth.iloc[:, w:-w].set_axis(table.columns, axis=1)
        self.month_means_ = df.groupby(["city", "month"])["y"].mean()
        self.overall_mean_ = float(df["y"].mean())
        return self

    def predict(self, X):
        city = np.asarray(X["city"])
        doy = pd.to_datetime(X["target_date"]).dt.dayofyear.to_numpy()
        stacked = self.doy_means_.stack()
        pred = stacked.reindex(pd.MultiIndex.from_arrays([city, doy])).to_numpy()
        fallback = self.month_means_.reindex(
            pd.MultiIndex.from_arrays([city, np.asarray(X["month"])])
        ).to_numpy()
        pred = np.where(np.isnan(pred), fallback, pred)
        return np.where(np.isnan(pred), self.overall_mean_, pred)


# --- trainable models ------------------------------------------------------------


def _select_features(columns: list[str] | None = None) -> ColumnTransformer:
    return ColumnTransformer(
        [("features", "passthrough", list(columns or FEATURE_COLUMNS))],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def ridge_pipeline(alpha: float) -> Pipeline:
    return Pipeline(
        [("select", _select_features()), ("scale", StandardScaler()), ("model", Ridge(alpha))]
    )


def lgbm_pipeline(columns: list[str] | None = None, **params) -> Pipeline:
    from lightgbm import LGBMRegressor

    model = LGBMRegressor(random_state=42, verbose=-1, **params)
    return Pipeline([("select", _select_features(columns)), ("model", model)])


# --- scoring ---------------------------------------------------------------------


def score(y_true, y_pred) -> dict[str, float]:
    y_pred = np.clip(y_pred, 0, None)  # sunlight cannot be negative
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


@dataclass
class Candidate:
    family: str
    params: dict
    model: object
    fit_seconds: float
    scores: dict[str, dict[str, float]] = field(default_factory=dict)  # split -> metrics

    @property
    def val_rmse(self) -> float:
        return self.scores["validation"]["rmse"]


def _evaluate(cand: Candidate, parts: dict[str, pd.DataFrame]) -> Candidate:
    for split, df in parts.items():
        if len(df):
            cand.scores[split] = score(df[TARGET], cand.model.predict(df))
    return cand


def _fit(family, params, model, parts) -> Candidate:
    train = parts["train"]
    start = time.perf_counter()
    model.fit(train, train[TARGET])
    seconds = time.perf_counter() - start
    cand = _evaluate(Candidate(family, params, model, seconds), parts)
    log.info(
        "%-11s %-55s val RMSE %.4f  (%.1fs)", family, json.dumps(params), cand.val_rmse, seconds
    )
    return cand


@dataclass
class RegressionRun:
    """Everything one training run produced (for the analysis and the report)."""

    parts: dict[str, pd.DataFrame]
    baselines: dict[str, Candidate]
    best_per_family: dict[str, Candidate]
    grid: list[Candidate]
    best: Candidate

    def all_models(self) -> dict[str, Candidate]:
        return {**self.baselines, **self.best_per_family}


def run_experiments(
    features: pd.DataFrame,
    *,
    splits: dict[str, tuple[str, str]] | None = None,
    ridge_alphas=RIDGE_ALPHAS,
    lgbm_grid=LGBM_GRID,
) -> RegressionRun:
    parts = split_by_time(features, splits or SPLITS)
    empty = [name for name, df in parts.items() if df.empty and name != "test"]
    if empty:
        raise ValueError(f"no rows in split(s) {empty}; check the data's date range")

    baselines = {
        "persistence": _fit("persistence", {}, PersistenceModel(), parts),
        "climatology": _fit("climatology", {"window": 7}, ClimatologyModel(), parts),
    }

    grid: list[Candidate] = []
    for alpha in ridge_alphas:
        grid.append(_fit("ridge", {"alpha": alpha}, ridge_pipeline(alpha), parts))
    keys = list(lgbm_grid)
    for values in itertools.product(*(lgbm_grid[k] for k in keys)):
        params = dict(zip(keys, values, strict=True))
        grid.append(_fit("lightgbm", params, lgbm_pipeline(**params), parts))

    best_per_family = {}
    for cand in grid:
        incumbent = best_per_family.get(cand.family)
        if incumbent is None or cand.val_rmse < incumbent.val_rmse:
            best_per_family[cand.family] = cand
    best = min(best_per_family.values(), key=lambda c: c.val_rmse)
    return RegressionRun(parts, baselines, best_per_family, grid, best)


def metrics_for_registry(run: RegressionRun) -> dict:
    """Flat dict for the registry, the Prefect alert and /model-info."""
    best = run.best
    metrics: dict = {"model": best.family, "params": json.dumps(best.params)}
    for split in ("train", "validation", "test"):
        prefix = {"train": "train", "validation": "val", "test": "test"}[split]
        for name, value in best.scores.get(split, {}).items():
            metrics[f"{prefix}_{name}"] = round(value, 4)
    for name, cand in run.baselines.items():
        metrics[f"{name}_val_rmse"] = round(cand.val_rmse, 4)
    persistence = run.baselines["persistence"].val_rmse
    metrics["skill_vs_persistence"] = round(1 - best.val_rmse / persistence, 4)
    metrics["trained_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    return metrics


def results_rows(run: RegressionRun) -> pd.DataFrame:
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
                    **{k: round(v, 4) for k, v in values.items()},
                    "n_rows": len(run.parts[split]),
                    "fit_seconds": round(cand.fit_seconds, 1),
                    "chosen": name == run.best.family,
                    "run_at": stamp,
                }
            )
    return pd.DataFrame(rows)


def grid_rows(run: RegressionRun) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": c.family,
                **c.params,
                "train_rmse": round(c.scores["train"]["rmse"], 4),
                "val_rmse": round(c.val_rmse, 4),
                "fit_seconds": round(c.fit_seconds, 1),
            }
            for c in run.grid
        ]
    )


def write_results(run: RegressionRun, results_file: Path = RESULTS_FILE) -> None:
    """Replace this task's rows in the shared results.csv, keeping other tasks' rows."""
    new = results_rows(run)
    if results_file.exists():
        old = pd.read_csv(results_file)
        new = pd.concat([old[old["task"] != TASK], new], ignore_index=True)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(results_file, index=False)
    grid_rows(run).to_csv(results_file.parent / GRID_FILE.name, index=False)


def train(
    features: pd.DataFrame | None = None,
    clean: pd.DataFrame | None = None,
    *,
    splits: dict[str, tuple[str, str]] | None = None,
    write: bool = True,
    smoke: bool = False,
):
    """Interface for the Prefect flow: returns (best model, metrics dict).

    `clean` is accepted for the shared trainer interface; the regression only
    needs the feature table (built from `clean` if `features` is not given).
    """
    if features is None:
        if clean is None:
            raise ValueError("pass features= or clean=")
        features = build_features(clean)
    run = run_experiments(
        features,
        splits=SMOKE_SPLITS if smoke and splits is None else splits,
        ridge_alphas=SMOKE_RIDGE_ALPHAS if smoke else RIDGE_ALPHAS,
        lgbm_grid=SMOKE_LGBM_GRID if smoke else LGBM_GRID,
    )
    if write:
        write_results(run)
    return run.best.model, metrics_for_registry(run)


def _print_table(run: RegressionRun) -> None:
    rows = results_rows(run).pivot_table(index="model", columns="split", values="rmse", sort=False)[
        [s for s in ("train", "validation", "test") if s in run.parts]
    ]
    print("\nRMSE (kWh/m^2/day)")
    print(rows.round(3).to_string())
    print(f"\nchosen: {run.best.family} {run.best.params}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the irradiance forecast models.")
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
        run = run_experiments(
            features,
            splits=SMOKE_SPLITS,
            ridge_alphas=SMOKE_RIDGE_ALPHAS,
            lgbm_grid=SMOKE_LGBM_GRID,
        )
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
        from solarsense.regression_analysis import analyse

        out = analyse(run)
        print(f"plots and tables -> {out}")

    if args.save:
        from solarsense.registry import save_if_better

        promoted = save_if_better(run.best.model, TASK, metrics_for_registry(run))
        print("registry:", "promoted" if promoted else "kept the current model")
    return 0


if __name__ == "__main__":
    sys.exit(main())
