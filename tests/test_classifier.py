"""Classification tests: low-sun labeling, F1 floor, threshold tuning, and API helper."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from solarsense.features import TARGET, build_features, features_for_prediction
from solarsense.train_classifier import (
    SMOKE_RF_GRID,
    SMOKE_SPLITS,
    add_low_sun_labels,
    compute_monthly_thresholds,
    predict_low_sun,
    results_rows,
    run_experiments,
    train,
    tune_threshold,
)
from solarsense.validate import load_raw, validate_frame

from conftest import fixture_files, make_raw, requires_fixtures


@pytest.fixture(scope="module")
def fixture_data():
    clean, _ = validate_frame(load_raw(fixture_files()[0].parent))
    return clean, build_features(clean)


@pytest.fixture(scope="module")
def clf_run(fixture_data):
    return run_experiments(
        fixture_data[1],
        splits=SMOKE_SPLITS,
        rf_grid=SMOKE_RF_GRID,
    )


def test_low_sun_labels_depend_only_on_training_means():
    raw = make_raw("Lahore", days=120, start="2022-11-01", seed=42)
    features = build_features(raw)
    train_df = features.iloc[:60].copy()
    test_df = features.iloc[60:].copy()

    thresholds, fallback = compute_monthly_thresholds(train_df)
    y_test_before = add_low_sun_labels(test_df, thresholds, fallback)

    # Mutating test target values must not alter the training city-month thresholds
    test_mutated = test_df.copy()
    test_mutated[TARGET] = 0.5  # extreme low sun
    thresholds2, fallback2 = compute_monthly_thresholds(train_df)
    assert thresholds == thresholds2
    assert fallback == fallback2
    y_test_after = add_low_sun_labels(test_mutated, thresholds2, fallback2)
    assert y_test_after.sum() >= y_test_before.sum()
    assert (y_test_after == 1).all()


def test_tune_threshold_beats_or_matches_default():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=200)
    probs = np.clip(0.25 + 0.35 * y_true + rng.normal(0, 0.12, size=200), 0.01, 0.99)
    best_t, best_f1 = tune_threshold(y_true, probs)
    assert 0.10 <= best_t <= 0.90
    assert best_f1 >= 0.5


@requires_fixtures
def test_low_sun_share_is_imbalanced(clf_run):
    train_share = float(clf_run.labels["train"].mean())
    val_share = float(clf_run.labels["validation"].mean())
    assert 0.01 < train_share < 0.35
    assert 0.01 < val_share < 0.35


@requires_fixtures
def test_classifier_meets_f1_floor_on_fixtures(clf_run):
    assert clf_run.best.val_f1 >= 0.40, f"val F1 {clf_run.best.val_f1:.3f} below 0.40 floor"
    assert clf_run.best.scores["validation"]["pr_auc"] > clf_run.labels["validation"].mean()
    rows = results_rows(clf_run)
    assert set(rows["model"]) == {"logistic_regression", "random_forest"}
    assert {"precision", "recall", "f1", "pr_auc", "threshold"}.issubset(rows.columns)


@requires_fixtures
def test_predict_low_sun_interface(clf_run, fixture_data):
    clean, _ = fixture_data
    history = clean[clean["date"] >= clean["date"].max() - pd.Timedelta(days=40)]
    rows = features_for_prediction(history)

    preds = predict_low_sun(rows, model=clf_run.best.model)
    assert isinstance(preds, list) and len(preds) == rows["city"].nunique()
    single = predict_low_sun(rows.iloc[[0]], model=clf_run.best.model)
    assert isinstance(single, dict)
    assert 0.0 <= single["probability"] <= 1.0
    assert isinstance(single["low_sun"], bool)
    assert single["warning"] in {"yes", "no"}
    assert "threshold" in single


@requires_fixtures
def test_train_interface_for_prefect(fixture_data):
    clean, features = fixture_data
    model, metrics = train(features=features, clean=clean, smoke=True, write=False)
    assert hasattr(model, "predict_proba")
    assert "val_f1" in metrics and metrics["val_f1"] > 0
