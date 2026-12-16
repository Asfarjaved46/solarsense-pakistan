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
