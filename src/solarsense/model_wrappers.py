"""Picklable model wrappers used by Member C's classifier and clustering pipelines.

Kept in an importable module (never __main__) so models saved via
`python -m solarsense.train_classifier --save` or
`python -m solarsense.train_clustering --save` always unpickle cleanly inside
Prefect and Member D's FastAPI service.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class ThresholdClassifier(BaseEstimator, ClassifierMixin):
    """Wraps a probabilistic classifier pipeline with a validation-tuned threshold."""

    def __init__(
        self,
        estimator,
        threshold: float = 0.5,
        city_month_means: dict[tuple[str, int], float] | None = None,
        low_sun_ratio: float = 0.70,
    ):
        self.estimator = estimator
        self.threshold = float(threshold)
        self.city_month_means = city_month_means or {}
        self.low_sun_ratio = float(low_sun_ratio)

    def fit(self, X, y):
        self.estimator.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)

    def predict(self, X):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= self.threshold).astype(int)

    @property
    def classes_(self):
        return self.estimator.classes_


class SolarZoneModel:
    """Picklable clustering model + per-city zone profiles for registry and API."""

    def __init__(
        self,
        scaler: StandardScaler,
        kmeans: KMeans,
        feature_columns: list[str],
        city_table: pd.DataFrame,
        zone_names: dict[int, str],
    ):
        self.scaler = scaler
        self.kmeans = kmeans
        self.feature_columns = list(feature_columns)
        self.city_table = city_table.copy()
        self.zone_names = dict(zone_names)
        self.zone_profiles = self._build_zone_profiles()
        self._lookup = {row["city"].lower(): row for _, row in self.city_table.iterrows()}

    def _build_zone_profiles(self) -> dict[str, dict]:
        profiles: dict[str, dict] = {}
        for zone_name, group in self.city_table.groupby("zone", sort=True):
            monthly = {m: round(float(group[f"ghi_m{m:02d}"].mean()), 3) for m in range(1, 13)}
            profiles[str(zone_name)] = {
                "zone_id": int(group["zone_id"].iloc[0]),
                "zone": str(zone_name),
                "n_cities": int(len(group)),
                "cities": sorted(group["city"].tolist()),
                "annual_mean_ghi": round(float(group["annual_mean_ghi"].mean()), 3),
                "interannual_std_ghi": round(float(group["interannual_std_ghi"].mean()), 3),
                "low_sun_share": round(float(group["low_sun_share"].mean()), 4),
                "monsoon_dip": round(float(group["monsoon_dip"].mean()), 3),
                "summer_mean_t2m": round(float(group["summer_mean_t2m"].mean()), 2),
                "monthly_ghi": monthly,
            }
        return profiles

    def predict(self, city_features: pd.DataFrame) -> np.ndarray:
        scaled = self.scaler.transform(city_features[self.feature_columns])
        return self.kmeans.predict(scaled)

    def get_zone(self, city: str) -> dict:
        key = city.strip().lower()
        if key not in self._lookup:
            known = sorted(self.city_table["city"].tolist())
            raise ValueError(f"Unknown city '{city}'. Known cities: {known}")
        row = self._lookup[key]
        zone_name = str(row["zone"])
        monthly = {m: round(float(row[f"ghi_m{m:02d}"]), 3) for m in range(1, 13)}
        return {
            "city": str(row["city"]),
            "province": str(row["province"]),
            "latitude": round(float(row["latitude"]), 4),
            "longitude": round(float(row["longitude"]), 4),
            "zone_id": int(row["zone_id"]),
            "zone": zone_name,
            "mean_ghi": round(float(row["annual_mean_ghi"]), 3),
            "low_sun_share": round(float(row["low_sun_share"]), 4),
            "interannual_std_ghi": round(float(row["interannual_std_ghi"]), 3),
            "monsoon_dip": round(float(row["monsoon_dip"]), 3),
            "summer_mean_t2m": round(float(row["summer_mean_t2m"]), 2),
            "monthly_ghi": monthly,
            "zone_profile": self.zone_profiles[zone_name],
        }

    def export_city_stats(self) -> dict[str, dict]:
        """Compact per-city dictionary used by sizing.py and offline fallback."""
        return {
            str(row["city"]): {
                "city": str(row["city"]),
                "province": str(row["province"]),
                "latitude": round(float(row["latitude"]), 4),
                "longitude": round(float(row["longitude"]), 4),
                "zone_id": int(row["zone_id"]),
                "zone": str(row["zone"]),
                "mean_ghi": round(float(row["annual_mean_ghi"]), 4),
                "low_sun_share": round(float(row["low_sun_share"]), 4),
                "interannual_std_ghi": round(float(row["interannual_std_ghi"]), 4),
                "monsoon_dip": round(float(row["monsoon_dip"]), 4),
                "summer_mean_t2m": round(float(row["summer_mean_t2m"]), 2),
                "monthly_ghi": {
                    str(m): round(float(row[f"ghi_m{m:02d}"]), 3) for m in range(1, 13)
                },
            }
            for _, row in self.city_table.iterrows()
        }


class CityRecommender:
    """'Cities like yours': nearest neighbours in the PCA space of city climates.

    Holds the fitted StandardScaler and PCA, so a city's position can be
    explained, plus each city's embedding. Similarity is 1 - d / d_max, where d
    is the Euclidean distance between two cities in PCA space and d_max the
    largest distance between any two cities (so 1 = identical climate,
    0 = the least alike pair in Pakistan).
    """

    def __init__(
        self,
        city_table: pd.DataFrame,
        scaler: StandardScaler,
        pca,
        feature_columns: list[str],
    ) -> None:
        self.feature_columns = list(feature_columns)
        self.scaler = scaler
        self.pca = pca
        self.cities = [str(c) for c in city_table["city"]]
        self.provinces = dict(zip(self.cities, city_table["province"].astype(str), strict=True))
        self.annual_mean_ghi = dict(
            zip(self.cities, city_table["annual_mean_ghi"].astype(float), strict=True)
        )
        self.embedding = pca.transform(scaler.transform(city_table[self.feature_columns]))
        diffs = self.embedding[:, None, :] - self.embedding[None, :, :]
        self.distances = np.sqrt((diffs**2).sum(axis=2))
        self.max_distance = float(self.distances.max()) or 1.0

    def neighbours(self, city: str, k: int = 3) -> list[tuple[str, float]]:
        """[(city, distance)] for the k most similar other cities, nearest first."""
        if city not in self.cities:
            raise ValueError(f"unknown city '{city}'")
        i = self.cities.index(city)
        order = [j for j in np.argsort(self.distances[i], kind="stable") if j != i]
        return [(self.cities[j], float(self.distances[i, j])) for j in order[:k]]

    def similar(self, city: str, k: int = 3) -> list[dict]:
        """The k most similar cities, with a 0-1 similarity score, for the API."""
        return [
            {
                "city": other,
                "province": self.provinces[other],
                "similarity": round(1.0 - distance / self.max_distance, 3),
                "annual_mean_ghi": round(self.annual_mean_ghi[other], 3),
            }
            for other, distance in self.neighbours(city, k)
        ]


class LowSunRules:
    """Association rules 'conditions -> low-sun day', with plain-language text."""

    def __init__(self, rules: pd.DataFrame, base_rate: float, item_text: dict[str, str]):
        self.rules = rules.reset_index(drop=True)
        self.base_rate = float(base_rate)
        self.item_text = dict(item_text)

    def describe(self, limit: int = 5) -> list[dict]:
        out = []
        for _, rule in self.rules.head(limit).iterrows():
            items = list(rule["antecedent"])
            words = [self.item_text.get(i, i) for i in items]
            out.append(
                {
                    "conditions": items,
                    "text": (
                        f"When {' and '.join(words)}, a low-sun day is "
                        f"{rule['lift']:.1f}x as likely as usual "
                        f"({rule['confidence']:.0%} of such days)."
                    ),
                    "support": round(float(rule["support"]), 4),
                    "confidence": round(float(rule["confidence"]), 3),
                    "lift": round(float(rule["lift"]), 2),
                    "holdout_confidence": round(float(rule["holdout_confidence"]), 3),
                    "holdout_lift": round(float(rule["holdout_lift"]), 2),
                }
            )
        return out
