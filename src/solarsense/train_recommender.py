"""Stage 9: "cities like yours" recommender (content-based nearest neighbours).

For each city, recommend the K cities whose solar climate is most similar,
measured as distance in the PCA space from solarsense.dimensionality. Use: a
household or installer can learn from cities with the same sun (how systems
perform there, which designs work), and it lets a user whose town is not one
of the 30 cities check that their nearest listed city really is a good proxy.

Evaluation (does similar on paper mean similar in reality?):
    The recommender is fitted on TRAIN_YEARS only, then judged on HOLDOUT_YEARS
    it has never seen: for each city, the RMSE between its monthly sunlight
    profile and each recommended city's profile in the holdout years.
    Baseline = the same RMSE averaged over all other cities (a random pick).
    skill_vs_random = 1 - recommender / baseline (higher is better).
    neighbour_stability = overlap of each city's top-K between a fit on the
    training years and a fit on the holdout years (1 = same recommendations).

The served model is then refitted on all years.

Usage:
    python -m solarsense.train_recommender              # full data -> results
    python -m solarsense.train_recommender --save       # ... and offer to registry
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from solarsense.config import CLEAN_FILE, REPORTS_DIR
from solarsense.dimensionality import fit_pca, summary, write_report
from solarsense.model_wrappers import CityRecommender
from solarsense.train_clustering import CLUSTER_FEATURE_COLUMNS, MONTH_COLUMNS, build_city_table

log = logging.getLogger(__name__)

MODEL_NAME = "recommender"
K = 3
TRAIN_YEARS = range(1984, 2019)  # same split as the DeepChecks drift check
HOLDOUT_YEARS = range(2019, 2026)
RESULTS_FILE = REPORTS_DIR / "recommender_results.json"
RECOMMENDATIONS_FILE = REPORTS_DIR / "recommendations.csv"


def split_years(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train / holdout by year; on short data (test fixtures) the first 70% of dates."""
    years = pd.to_datetime(clean["date"]).dt.year
    train, holdout = clean[years.isin(TRAIN_YEARS)], clean[years.isin(HOLDOUT_YEARS)]
    if train["city"].nunique() < 2 or holdout["city"].nunique() < 2:
        dates = pd.to_datetime(clean["date"])
        cut = dates.quantile(0.7)
        train, holdout = clean[dates <= cut], clean[dates > cut]
    return train, holdout


def fit(clean: pd.DataFrame) -> tuple[CityRecommender, object]:
    table = build_city_table(clean)
    result = fit_pca(table)
    return CityRecommender(table, result.scaler, result.pca, CLUSTER_FEATURE_COLUMNS), result


def _profile_rmse(profiles: pd.DataFrame, a: str, b: str) -> float:
    diff = profiles.loc[a, MONTH_COLUMNS].to_numpy() - profiles.loc[b, MONTH_COLUMNS].to_numpy()
    return float(np.sqrt(np.mean(diff.astype(float) ** 2)))


def evaluate(clean: pd.DataFrame, k: int = K) -> dict:
    train, holdout = split_years(clean)
    model, _ = fit(train)
    holdout_model, _ = fit(holdout)
    profiles = build_city_table(holdout).set_index("city")
    cities = [c for c in model.cities if c in profiles.index]
    k = max(1, min(k, len(cities) - 1))

    rec_errors, random_errors, overlaps = [], [], []
    for city in cities:
        picks = [c for c, _ in model.neighbours(city, k) if c in profiles.index]
        rec_errors.append(np.mean([_profile_rmse(profiles, city, p) for p in picks]))
        others = [c for c in cities if c != city]
        random_errors.append(np.mean([_profile_rmse(profiles, city, o) for o in others]))
        if city in holdout_model.cities:
            later = {c for c, _ in holdout_model.neighbours(city, k)}
            overlaps.append(len(later & set(picks)) / k)

    rec, rnd = float(np.mean(rec_errors)), float(np.mean(random_errors))
    return {
        "k": k,
        "n_cities": len(cities),
        "holdout_profile_rmse": round(rec, 4),
        "random_profile_rmse": round(rnd, 4),
        "skill_vs_random": round(1.0 - rec / rnd, 4) if rnd > 0 else 0.0,
        "neighbour_stability": round(float(np.mean(overlaps)), 4) if overlaps else 0.0,
    }


def recommendations_table(model: CityRecommender, k: int = K) -> pd.DataFrame:
    rows = []
    for city in model.cities:
        for rank, rec in enumerate(model.similar(city, min(k, len(model.cities) - 1)), start=1):
            rows.append({"city": city, "rank": rank, **rec})
    return pd.DataFrame(rows)


def train(
    features: pd.DataFrame | None = None,
    clean: pd.DataFrame | None = None,
    *,
    write: bool = True,
    smoke: bool = False,
):
    """Interface for the Prefect flow: returns (CityRecommender, metrics dict).

    `features` is accepted for the shared trainer interface but not used: the
    recommender works on per-city climate profiles built from the clean data.
    """
    if clean is None:
        raise ValueError("the recommender needs clean= (daily clean data)")
    metrics = evaluate(clean)
    model, pca_result = fit(clean)
    metrics.update(summary(pca_result))
    metrics["trained_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    if write and not smoke:
        write_report(pca_result)
        RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_FILE.write_text(json.dumps(metrics, indent=2))
        recommendations_table(model).to_csv(RECOMMENDATIONS_FILE, index=False)
    return model, metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", action="store_true", help="offer the model to the registry")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    model, metrics = train(clean=pd.read_parquet(CLEAN_FILE))
    print(json.dumps(metrics, indent=2))
    for city in ("Lahore", "Karachi", "Quetta"):
        if city in model.cities:
            print(city, "->", [r["city"] for r in model.similar(city)])
    if args.save:
        from solarsense.registry import save_if_better

        print("promoted:", save_if_better(model, MODEL_NAME, metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

