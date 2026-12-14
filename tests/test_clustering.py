"""Clustering tests: city feature table, cluster validity, zone lookup."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from solarsense.train_clustering import (
    CLUSTER_FEATURE_COLUMNS,
    build_city_table,
    get_zone,
    metrics_for_registry,
    run_clustering,
    train,
)
from solarsense.validate import load_raw, validate_frame

from conftest import fixture_files, make_raw, requires_fixtures


def _synthetic_pakistan_cities() -> pd.DataFrame:
    """Create 6 synthetic cities in 3 clear solar-climate regimes over 3 years."""
    specs = [
        ("Multan", "Punjab", 30.2, 71.5, 6.2, 35.0, 0.0),
        ("Jacobabad", "Sindh", 28.3, 68.4, 6.3, 37.0, 0.0),
        ("Sialkot", "Punjab", 32.5, 74.5, 4.9, 31.0, -1.5),
        ("Mingora", "KP", 34.8, 72.4, 4.7, 29.0, -1.6),
        ("Skardu", "GB", 35.3, 75.6, 3.8, 18.0, 0.2),
        ("Gilgit", "GB", 35.9, 74.3, 3.9, 20.0, 0.1),
    ]
    frames = []
    for idx, (city, prov, lat, lon, base_ghi, base_t2m, monsoon_shift) in enumerate(specs):
        df = make_raw(city, days=1095, start="2021-01-01", seed=idx + 10)
        df["province"] = prov
        df["latitude"] = lat
        df["longitude"] = lon
        months = df["date"].dt.month
        df["ALLSKY_SFC_SW_DWN"] = base_ghi + np.where(months.isin([7, 8]), monsoon_shift, 0.0)
        df["T2M"] = base_t2m - 8.0 * months.isin([12, 1, 2]).astype(float)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def test_city_table_columns_and_shapes():
    clean = _synthetic_pakistan_cities()
    table = build_city_table(clean)
    assert len(table) == 6
    for col in CLUSTER_FEATURE_COLUMNS:
        assert col in table.columns
    assert not table[CLUSTER_FEATURE_COLUMNS].isna().any().any()


def test_clustering_separates_solar_regimes_and_looks_up_zones():
    clean = _synthetic_pakistan_cities()
    run = run_clustering(clean)
    assert 2 <= run.best_k <= 6
    assert run.silhouette > 0.4
    assert run.city_table["zone"].nunique() == run.best_k

    # Same regime cities should cluster together
    zones = dict(zip(run.city_table["city"], run.city_table["zone"], strict=True))
    assert zones["Multan"] == zones["Jacobabad"]
    assert zones["Skardu"] == zones["Gilgit"]
    assert zones["Multan"] != zones["Skardu"]

    info = get_zone("multan", model=run.model)
    assert info["city"] == "Multan"
    assert info["zone"] == zones["Multan"]
    assert len(info["monthly_ghi"]) == 12

    metrics = metrics_for_registry(run)
    assert "silhouette" in metrics
    assert metrics["silhouette"] == pytest.approx(run.silhouette, abs=1e-4)

    with pytest.raises(ValueError, match="Unknown city"):
        get_zone("Atlantis", model=run.model)


@requires_fixtures
def test_clustering_smoke_on_fixtures():
    clean, _ = validate_frame(load_raw(fixture_files()[0].parent))
    model, metrics = train(clean=clean, write=False, smoke=True)
    assert "silhouette" in metrics
    assert model.get_zone("Lahore")["city"] == "Lahore"
