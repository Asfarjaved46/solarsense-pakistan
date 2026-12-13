"""Regression tests on the real fixtures (2 cities x 2 years, no network).

Includes the ML check from the plan: the trained model must beat the
persistence baseline ("tomorrow = today") on held-out days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from solarsense.energy import irradiance_to_kwh, kwp_for_daily_kwh
from solarsense.features import TARGET, build_features, features_for_prediction
from solarsense.train_regression import (
    SMOKE_LGBM_GRID,
    SMOKE_RIDGE_ALPHAS,
    SMOKE_SPLITS,
    ClimatologyModel,
    PersistenceModel,
    metrics_for_registry,
    results_rows,
    run_experiments,
    train,
)
from solarsense.validate import load_raw, validate_frame

from conftest import fixture_files, make_raw, requires_fixtures


@pytest.fixture(scope="module")
def fixture_features():
    clean, _ = validate_frame(load_raw(fixture_files()[0].parent))
    return clean, build_features(clean)


@pytest.fixture(scope="module")
def run(fixture_features):
    return run_experiments(
        fixture_features[1],
        splits=SMOKE_SPLITS,
        ridge_alphas=SMOKE_RIDGE_ALPHAS,
        lgbm_grid=SMOKE_LGBM_GRID,
    )


# --- baselines (synthetic data, always run) ---------------------------------------


def test_persistence_predicts_today():
    table = build_features(make_raw(days=60))
    pred = PersistenceModel().fit(table).predict(table)
    assert np.allclose(pred, table["ALLSKY_SFC_SW_DWN_lag1"])


def test_climatology_learns_city_calendar_means():
    a = make_raw("A", days=800, start="2020-01-01")
    b = make_raw("B", days=800, start="2020-01-01", seed=1)
    b["ALLSKY_SFC_SW_DWN"] += 2  # B is sunnier
    table = build_features(pd.concat([a, b]))
    model = ClimatologyModel().fit(table, table[TARGET])
    pred = pd.Series(model.predict(table), index=table.index)
    assert pred[table["city"] == "B"].mean() == pytest.approx(
        pred[table["city"] == "A"].mean() + 2, abs=0.05
    )
    assert np.isfinite(pred).all()


def test_energy_helper():
    assert irradiance_to_kwh(5.0, 3.0) == pytest.approx(5.0 * 3.0 * 0.78)
    assert kwp_for_daily_kwh(irradiance_to_kwh(5.0, 3.0), 5.0) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        irradiance_to_kwh(-1.0, 3.0)


# --- trained models on real fixtures ------------------------------------------------


@requires_fixtures
def test_model_beats_persistence_baseline(run):
    persistence = run.baselines["persistence"].val_rmse
    assert run.best.val_rmse < persistence, (
        f"{run.best.family} val RMSE {run.best.val_rmse:.3f} "
        f"does not beat persistence {persistence:.3f}"
    )


@requires_fixtures
def test_predictions_are_physically_sensible(run, fixture_features):
    _, table = fixture_features
    pred = run.best.model.predict(table)
    assert np.isfinite(pred).all()
    assert pred.min() > -0.5 and pred.max() < 12  # kWh/m^2/day


@requires_fixtures
def test_model_predicts_from_api_style_history(run, fixture_features):
    clean, _ = fixture_features
    history = clean[clean["date"] >= clean["date"].max() - pd.Timedelta(days=40)]
    rows = features_for_prediction(history)
    pred = run.best.model.predict(rows)  # extra id columns are ignored by the pipeline
    assert len(pred) == rows["city"].nunique()


@requires_fixtures
def test_metrics_and_results_shape(run):
    metrics = metrics_for_registry(run)
    for key in ("val_rmse", "val_mae", "val_r2", "test_rmse", "persistence_val_rmse"):
        assert isinstance(metrics[key], float)
    assert metrics["model"] in {"ridge", "lightgbm"}
    rows = results_rows(run)
    assert set(rows["model"]) == {"persistence", "climatology", "ridge", "lightgbm"}
    assert set(rows["split"]) == {"train", "validation", "test"}
    assert rows["chosen"].sum() == 3  # the chosen model on each split


@requires_fixtures
def test_train_interface_for_prefect(fixture_features):
    clean, features = fixture_features
    model, metrics = train(features=features, clean=clean, smoke=True, write=False)
    assert hasattr(model, "predict")
    assert "val_rmse" in metrics
