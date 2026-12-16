"""Tests for PCA (dimensionality), the city recommender and the association rules.

Synthetic data with known answers, so they run in a second without NASA data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from solarsense import dimensionality, train_association, train_recommender
from solarsense.train_association import apriori, rules_for

# city -> (mean irradiance, monsoon dip, province)
CLIMATES = {
    "SunnyA": (6.0, -0.2, "P1"),
    "SunnyB": (5.9, -0.25, "P1"),
    "MonsoonA": (5.0, -1.5, "P2"),
    "MonsoonB": (5.1, -1.4, "P2"),
    "CloudyA": (4.0, -0.5, "P3"),
    "CloudyB": (4.1, -0.45, "P3"),
}


def synthetic_clean(years=range(2016, 2022), seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31", freq="D")
    month = dates.month.to_numpy()
    frames = []
    for i, (city, (mean, dip, province)) in enumerate(CLIMATES.items()):
        season = 1.5 * np.sin((month - 3) / 12 * 2 * np.pi)
        monsoon = np.where(np.isin(month, [7, 8]), dip, 0.0)
        cloud = rng.uniform(0, 100, len(dates))
        ghi = mean + season + monsoon - 0.03 * (cloud - 50) + rng.normal(0, 0.2, len(dates))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "city": city,
                    "province": province,
                    "latitude": 25.0 + i,
                    "longitude": 67.0 + i,
                    "ALLSKY_SFC_SW_DWN": ghi.clip(0.3, 9),
                    "T2M": 25 + 8 * np.sin((month - 4) / 12 * 2 * np.pi) - i,
                    "CLOUD_AMT": cloud,
                    "RH2M": rng.uniform(20, 90, len(dates)),
                    "WS10M": rng.uniform(0, 8, len(dates)),
                    "PRECTOTCORR": np.where(cloud > 85, rng.uniform(1, 20, len(dates)), 0.0),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def clean():
    return synthetic_clean()


# --- PCA ---------------------------------------------------------------------------


def test_pca_keeps_few_components_and_reaches_target(clean):
    from solarsense.train_clustering import build_city_table

    result = dimensionality.fit_pca(build_city_table(clean))
    assert 1 <= result.n_components < 17
    assert result.explained_kept >= dimensionality.VARIANCE_TARGET - 1e-9
    assert list(result.embedding.columns[:2]) == ["city", "province"]


def test_pca_collapses_perfectly_correlated_features():
    table = pd.DataFrame({"city": list("abcd"), "province": "p", "x": [1.0, 2, 3, 4]})
    table["y"] = 2 * table["x"]
    result = dimensionality.fit_pca(table, feature_columns=["x", "y"])
    assert result.n_components == 1
    assert result.explained[0] == pytest.approx(1.0)


def test_pca_needs_two_cities():
    with pytest.raises(ValueError):
        dimensionality.fit_pca(pd.DataFrame({"city": ["a"], "province": ["p"], "x": [1.0]}),
                               feature_columns=["x"])


# --- recommender ---------------------------------------------------------------------


def test_recommender_pairs_cities_with_the_same_climate(clean):
    model, _ = train_recommender.fit(clean)
    for a, b in [("SunnyA", "SunnyB"), ("MonsoonA", "MonsoonB"), ("CloudyA", "CloudyB")]:
        assert model.neighbours(a, 1)[0][0] == b
    similar = model.similar("SunnyA", 3)
    assert [s["city"] for s in similar][0] == "SunnyB"
    assert all(0 <= s["similarity"] <= 1 for s in similar)
    assert similar == sorted(similar, key=lambda s: -s["similarity"])


def test_recommender_never_recommends_the_city_itself(clean):
    model, _ = train_recommender.fit(clean)
    for city in model.cities:
        assert city not in [c for c, _ in model.neighbours(city, 5)]


def test_recommender_beats_a_random_pick(clean):
    model, metrics = train_recommender.train(clean=clean, write=False)
    assert metrics["holdout_profile_rmse"] < metrics["random_profile_rmse"]
    assert metrics["skill_vs_random"] > 0
    assert 0 <= metrics["neighbour_stability"] <= 1
    with pytest.raises(ValueError):
        model.similar("Atlantis")


# --- association rules ----------------------------------------------------------------


def test_apriori_supports_and_pruning():
    table = pd.DataFrame(
        {
            "a": [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
            "b": [1, 1, 1, 0, 0, 0, 0, 0, 0, 1],
            "c": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        },
        dtype=bool,
    )
    support = apriori(table, min_support=0.2, max_len=3)
    assert support[frozenset("a")] == pytest.approx(0.4)
    assert support[frozenset("ab")] == pytest.approx(0.3)
    assert frozenset("c") not in support  # 0.1 < 0.2
    assert frozenset("bc") not in support  # pruned: c is not frequent


def test_rules_confidence_lift_and_redundancy():
    # 'cloud' alone gives low_sun 80% of the time; adding 'winter' adds nothing
    rows = (
        [{"cloud": True, "winter": True, "low_sun": True}] * 4
        + [{"cloud": True, "winter": False, "low_sun": True}] * 4
        + [{"cloud": True, "winter": True, "low_sun": False}] * 1
        + [{"cloud": True, "winter": False, "low_sun": False}] * 1
        + [{"cloud": False, "winter": True, "low_sun": False}] * 10
    )
    table = pd.DataFrame(rows)
    rules = rules_for(apriori(table, 0.05, 3), min_confidence=0.3, min_lift=1.5)
    antecedents = list(rules["antecedent"])
    assert ("cloud",) in antecedents
    assert ("cloud", "winter") not in antecedents  # not more confident than 'cloud' alone
    cloud = rules[rules["antecedent"] == ("cloud",)].iloc[0]
    assert cloud["confidence"] == pytest.approx(0.8)
    assert cloud["lift"] == pytest.approx(0.8 / 0.4)


def test_association_finds_the_cloud_pattern_and_checks_it_on_holdout(clean):
    model, metrics = train_association.train(clean=clean, write=False)
    assert metrics["rules_found"] >= 1
    # in this data rain only falls on very cloudy days, so either item marks the pattern
    cloud_items = {"cloud_high", "rain", "heavy_rain"}
    assert all(set(r) & cloud_items for r in model.rules["antecedent"].head(3))
    assert metrics["holdout_mean_lift"] > 1
    rule = model.describe(1)[0]
    assert rule["text"].startswith("When ") and "x as likely as usual" in rule["text"]
    assert {"support", "confidence", "lift", "holdout_confidence", "holdout_lift"} <= set(rule)


def test_baskets_use_training_thresholds_only(clean):
    train, holdout = train_association.split_years(clean)
    limits = train_association.thresholds(train)
    baskets = train_association.baskets(holdout, limits)
    assert len(baskets) == len(holdout)
    assert baskets.dtypes.eq(bool).all()
    assert {"winter", "cloud_high", "rain", "low_sun_yesterday", "low_sun"} <= set(baskets)
