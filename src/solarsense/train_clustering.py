"""Stage 7 (Member C): group Pakistan's cities into solar-climate zones (clustering).

Builds a per-city summary table from clean daily NASA POWER data:
  - 12 monthly mean irradiance values (ghi_m01 .. ghi_m12)
  - annual_mean_ghi       overall mean ALLSKY_SFC_SW_DWN (kWh/m^2/day)
  - interannual_std_ghi   year-to-year standard deviation of annual mean GHI
  - low_sun_share         share of days below 70% of that city-month's normal GHI
  - monsoon_dip           (July-August mean GHI) - annual_mean_ghi
  - summer_mean_t2m       mean June-August 2m air temperature (deg C)

All 17 features are standardised with StandardScaler, then K-Means is evaluated
across k = 2..7 using silhouette score and inertia (elbow), alongside
Agglomerative clustering as a comparison.

Usage:
    python -m solarsense.train_clustering              # full data -> results + plots
    python -m solarsense.train_clustering --save       # ... and offer to registry
    python -m solarsense.train_clustering --smoke      # quick check on fixtures (CI)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from solarsense.config import CLEAN_FILE, FIXTURES_DIR, REPORTS_DIR, TARGET_COLUMN
from solarsense.model_wrappers import SolarZoneModel
from solarsense.train_classifier import LOW_SUN_RATIO

log = logging.getLogger(__name__)

TASK = "clustering"
MODEL_NAME = "clustering"
RESULTS_FILE = REPORTS_DIR / "results.csv"
K_SELECTION_FILE = REPORTS_DIR / "clustering_k_selection.csv"
CITY_STATS_FILE = Path(__file__).resolve().parent / "city_stats.json"

MONTH_COLUMNS = [f"ghi_m{m:02d}" for m in range(1, 13)]
CLUSTER_FEATURE_COLUMNS: list[str] = MONTH_COLUMNS + [
    "annual_mean_ghi",
    "interannual_std_ghi",
    "low_sun_share",
    "monsoon_dip",
    "summer_mean_t2m",
]
K_RANGE = range(2, 8)


# --- city feature table ----------------------------------------------------------


def build_city_table(clean: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily clean data into one solar-climate row per city."""
    needed = {"date", "city", "province", "latitude", "longitude", TARGET_COLUMN, "T2M"}
    missing = needed - set(clean.columns)
    if missing:
        raise ValueError(f"clean data is missing columns: {sorted(missing)}")

    df = clean.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year

    # Low-sun day indicator relative to each city & calendar month (70% rule)
    city_month_norm = df.groupby(["city", "month"])[TARGET_COLUMN].transform("mean")
    df["_low_sun"] = (df[TARGET_COLUMN] < LOW_SUN_RATIO * city_month_norm).astype(float)

    rows = []
    for city, g in df.groupby("city", sort=True):
        annual_mean = float(g[TARGET_COLUMN].mean())
        yearly_means = g.groupby("year")[TARGET_COLUMN].mean()
        interannual_std = float(yearly_means.std(ddof=1)) if len(yearly_means) > 1 else 0.0

        monthly = g.groupby("month")[TARGET_COLUMN].mean()
        month_vals = {
            f"ghi_m{m:02d}": float(monthly.get(m, annual_mean)) for m in range(1, 13)
        }

        jul_aug = g[g["month"].isin([7, 8])][TARGET_COLUMN]
        monsoon_dip = float(jul_aug.mean() - annual_mean) if len(jul_aug) else 0.0

        summer = g[g["month"].isin([6, 7, 8])]["T2M"]
        summer_t2m = float(summer.mean()) if len(summer) else float(g["T2M"].mean())

        rows.append(
            {
                "city": str(city),
                "province": str(g["province"].iloc[0]),
                "latitude": float(g["latitude"].iloc[0]),
                "longitude": float(g["longitude"].iloc[0]),
                **month_vals,
                "annual_mean_ghi": annual_mean,
                "interannual_std_ghi": interannual_std,
                "low_sun_share": float(g["_low_sun"].mean()),
                "monsoon_dip": monsoon_dip,
                "summer_mean_t2m": summer_t2m,
            }
        )

    return pd.DataFrame(rows).sort_values("city").reset_index(drop=True)


# --- zone naming & model bundle --------------------------------------------------


def name_clusters(city_table: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Assign descriptive, unique solar-climate names from each cluster's profile."""
    df = city_table.copy()
    df["_cid"] = labels
    centroids = df.groupby("_cid").mean(numeric_only=True)
    global_ghi = float(df["annual_mean_ghi"].mean())
    global_t2m = float(df["summer_mean_t2m"].mean())
    global_low = float(df["low_sun_share"].mean())
    global_dip = float(df["monsoon_dip"].mean())

    names: dict[int, str] = {}
    used: set[str] = set()
    for cid, row in centroids.iterrows():
        ghi = float(row["annual_mean_ghi"])
        t2m = float(row["summer_mean_t2m"])
        dip = float(row["monsoon_dip"])
        low = float(row["low_sun_share"])
        swing = float(row[MONTH_COLUMNS].max() - row[MONTH_COLUMNS].min())

        if t2m < global_t2m - 4.0 and ghi < global_ghi:
            label = "Cool north, seasonal mountains"
        elif low > global_low + 0.02 and dip < global_dip:
            label = "Monsoon-influenced, higher variability"
        elif ghi >= global_ghi and swing < 3.5 and t2m <= global_t2m + 1.0:
            label = "Mild coastal / southern belt"
        elif ghi >= global_ghi and t2m >= global_t2m:
            label = "High sun, hot arid plains"
        elif ghi >= global_ghi:
            label = "High sun, dry plateau"
        else:
            label = "Moderate sun, seasonal climate"

        if label in used:
            # Disambiguate cleanly using relative irradiance and temperature
            tag = "sunnier" if ghi >= global_ghi else "cloudier"
            candidate = f"{label} ({tag})"
            idx = 2
            while candidate in used:
                candidate = f"{label} ({tag} {idx})"
                idx += 1
            label = candidate

        used.add(label)
        names[int(cid)] = label
    return names


# --- experiment runner -----------------------------------------------------------


@dataclass
class ClusteringRun:
    city_table: pd.DataFrame
    scaled_features: np.ndarray
    k_selection: pd.DataFrame
    best_k: int
    silhouette: float
    agglomerative_silhouette: float
    ari_kmeans_vs_agglomerative: float
    fit_seconds: float
    model: SolarZoneModel


def run_clustering(clean: pd.DataFrame, k_range: range = K_RANGE) -> ClusteringRun:
    start = time.perf_counter()
    city_table = build_city_table(clean)
    n_cities = len(city_table)
    if n_cities < 2:
        raise ValueError(f"need at least 2 cities for clustering, got {n_cities}")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(city_table[CLUSTER_FEATURE_COLUMNS])

    valid_ks = [k for k in k_range if 2 <= k <= n_cities - 1]
    if not valid_ks:
        # Edge case: e.g. 2-city fixture smoke run where silhouette_score is undefined
        k = n_cities
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(scaled)
        k_df = pd.DataFrame(
            [
                {
                    "k": k,
                    "kmeans_silhouette": 0.0,
                    "kmeans_inertia": float(km.inertia_),
                    "agglomerative_silhouette": 0.0,
                    "ari_vs_agglomerative": 1.0,
                }
            ]
        )
        zone_names = name_clusters(city_table, labels)
        city_table["zone_id"] = labels
        city_table["zone"] = [zone_names[int(c)] for c in labels]
        model = SolarZoneModel(scaler, km, CLUSTER_FEATURE_COLUMNS, city_table, zone_names)
        return ClusteringRun(
            city_table=city_table,
            scaled_features=scaled,
            k_selection=k_df,
            best_k=k,
            silhouette=0.0,
            agglomerative_silhouette=0.0,
            ari_kmeans_vs_agglomerative=1.0,
            fit_seconds=time.perf_counter() - start,
            model=model,
        )

    records = []
    fitted_km: dict[int, tuple[KMeans, np.ndarray]] = {}
    for k in valid_ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        km_labels = km.fit_predict(scaled)
        km_sil = float(silhouette_score(scaled, km_labels))

        agg = AgglomerativeClustering(n_clusters=k)
        agg_labels = agg.fit_predict(scaled)
        agg_sil = float(silhouette_score(scaled, agg_labels))
        ari = float(adjusted_rand_score(km_labels, agg_labels))

        fitted_km[k] = (km, km_labels)
        records.append(
            {
                "k": k,
                "kmeans_silhouette": round(km_sil, 4),
                "kmeans_inertia": round(float(km.inertia_), 3),
                "agglomerative_silhouette": round(agg_sil, 4),
                "ari_vs_agglomerative": round(ari, 4),
            }
        )

    k_df = pd.DataFrame(records)
    best_row = k_df.loc[k_df["kmeans_silhouette"].idxmax()]
    best_k = int(best_row["k"])
    km_best, labels_best = fitted_km[best_k]

    zone_names = name_clusters(city_table, labels_best)
    city_table["zone_id"] = labels_best
    city_table["zone"] = [zone_names[int(c)] for c in labels_best]
    model = SolarZoneModel(scaler, km_best, CLUSTER_FEATURE_COLUMNS, city_table, zone_names)

    return ClusteringRun(
        city_table=city_table,
        scaled_features=scaled,
        k_selection=k_df,
        best_k=best_k,
        silhouette=float(best_row["kmeans_silhouette"]),
        agglomerative_silhouette=float(best_row["agglomerative_silhouette"]),
        ari_kmeans_vs_agglomerative=float(best_row["ari_vs_agglomerative"]),
        fit_seconds=time.perf_counter() - start,
        model=model,
    )


# --- reporting & registry --------------------------------------------------------


def metrics_for_registry(run: ClusteringRun) -> dict:
    """Flat dict for the registry (must contain `silhouette`)."""
    return {
        "model": "kmeans",
        "k": run.best_k,
        "silhouette": round(run.silhouette, 4),
        "agglomerative_silhouette": round(run.agglomerative_silhouette, 4),
        "ari_vs_agglomerative": round(run.ari_kmeans_vs_agglomerative, 4),
        "n_cities": int(len(run.city_table)),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def results_rows(run: ClusteringRun) -> pd.DataFrame:
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    rows = [
        {
            "task": TASK,
            "model": "kmeans",
            "params": json.dumps({"k": run.best_k, "n_init": 10}),
            "split": "all_cities",
            "silhouette": round(run.silhouette, 4),
            "n_rows": len(run.city_table),
            "fit_seconds": round(run.fit_seconds, 2),
            "chosen": True,
            "run_at": stamp,
        },
        {
            "task": TASK,
            "model": "agglomerative",
            "params": json.dumps({"k": run.best_k, "linkage": "ward"}),
            "split": "all_cities",
            "silhouette": round(run.agglomerative_silhouette, 4),
            "n_rows": len(run.city_table),
            "fit_seconds": round(run.fit_seconds, 2),
            "chosen": False,
            "run_at": stamp,
        },
    ]
    return pd.DataFrame(rows)


def write_results(run: ClusteringRun, results_file: Path = RESULTS_FILE) -> None:
    new = results_rows(run)
    if results_file.exists():
        old = pd.read_csv(results_file)
        new = pd.concat([old[old["task"] != TASK], new], ignore_index=True)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(results_file, index=False)
    run.k_selection.to_csv(results_file.parent / K_SELECTION_FILE.name, index=False)


def save_city_stats(model: SolarZoneModel, path: Path = CITY_STATS_FILE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.export_city_stats(), indent=2))
    return path


def load_city_stats(path: Path = CITY_STATS_FILE) -> dict[str, dict]:
    """Load city stats from the active clustering model or committed city_stats.json."""
    try:
        from solarsense.registry import load_latest

        model = load_latest(MODEL_NAME)
        if hasattr(model, "export_city_stats"):
            return model.export_city_stats()
    except FileNotFoundError:
        pass
    if path.exists():
        return json.loads(path.read_text())
    raise FileNotFoundError(
        f"no clustering model in registry and no fallback {path}; run train_clustering first"
    )


# --- public interfaces (Prefect + API) -------------------------------------------


def train(
    features: pd.DataFrame | None = None,
    clean: pd.DataFrame | None = None,
    *,
    write: bool = True,
    smoke: bool = False,
):
    """Interface for the Prefect flow: returns (SolarZoneModel, metrics dict)."""
    del features, smoke  # clustering uses the clean daily table per city
    if clean is None:
        raise ValueError("pass clean= daily DataFrame for clustering")
    run = run_clustering(clean)
    if write:
        write_results(run)
        save_city_stats(run.model)
    return run.model, metrics_for_registry(run)


def get_zone(city: str, model: SolarZoneModel | None = None) -> dict:
    """Return a city's solar-climate zone label and profile (for API /zones/{city})."""
    if model is not None:
        return model.get_zone(city)
    try:
        from solarsense.registry import load_latest

        loaded = load_latest(MODEL_NAME)
        return loaded.get_zone(city)
    except FileNotFoundError:
        stats = load_city_stats()
        lookup = {k.lower(): v for k, v in stats.items()}
        key = city.strip().lower()
        if key not in lookup:
            raise ValueError(f"Unknown city '{city}'. Known cities: {sorted(stats)}") from None
        return lookup[key]


def _print_summary(run: ClusteringRun) -> None:
    print("\nK-Means k selection (k = 2..7)")
    print(run.k_selection.to_string(index=False))
    print(f"\nChosen k={run.best_k} (silhouette={run.silhouette:.4f})")
    cols = ["city", "province", "zone", "annual_mean_ghi", "low_sun_share", "monsoon_dip"]
    print(run.city_table[cols].sort_values(["zone", "city"]).round(3).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cluster Pakistani cities into solar zones.")
    parser.add_argument("--clean", type=Path, default=CLEAN_FILE)
    parser.add_argument("--save", action="store_true", help="offer the model to the registry")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--smoke", action="store_true", help="tiny run on tests/fixtures; writes nothing"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.smoke:
        from solarsense.validate import load_raw, validate_frame

        clean, _ = validate_frame(load_raw(FIXTURES_DIR))
        run = run_clustering(clean)
        _print_summary(run)
        print("SMOKE OK")
        return 0

    clean = pd.read_parquet(args.clean)
    run = run_clustering(clean)
    write_results(run)
    save_city_stats(run.model)
    _print_summary(run)
    print(f"results -> {RESULTS_FILE}")

    if not args.no_plots:
        from solarsense.clustering_analysis import analyse

        out = analyse(run)
        print(f"plots and tables -> {out}")

    if args.save:
        from solarsense.registry import save_if_better

        promoted = save_if_better(run.model, MODEL_NAME, metrics_for_registry(run))
        print("registry:", "promoted" if promoted else "kept the current model")
    return 0


if __name__ == "__main__":
    sys.exit(main())
