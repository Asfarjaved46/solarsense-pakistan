"""Stage 10 (Member A): the whole SolarSense pipeline as one Prefect flow.

    ingest (retries) -> validate -> DeepChecks integrity gate -> PCA -> features (B)
      -> train regression (B), classifier (C), clustering (C),
         recommender (PCA space), association rules (low-sun days)
      -> evaluate -> save if better (B's registry) -> Discord alert

Teammates' stages plug in through a fixed interface (see README, "Interfaces"):
    solarsense.features.build_features(clean_df) -> features_df
    solarsense.<trainer>.train(features=..., clean=...) -> (model, metrics_dict)
    solarsense.registry.save_if_better(model, name, metrics) -> bool
Until a teammate's module is merged, its stage is skipped and the Discord
message says so; pass --strict to make a missing stage fail the run instead.

Usage:
    python flows/retrain.py                 # run once
    python flows/retrain.py --serve         # register the monthly schedule and wait
    python flows/retrain.py --break-url     # demo: bad NASA URL -> 3 retries -> failure alert
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict

import pandas as pd
from prefect import flow, get_run_logger, task

from solarsense.config import CLEAN_FILE, DATA_DIR, POWER_URL, RAW_DIR, REPORTS_DIR
from solarsense.ingest import ingest_all
from solarsense.notify import format_metrics, notify, optional_import
from solarsense.quality import run_integrity
from solarsense.validate import DataValidationError, load_raw, validate_dir

FEATURES_FILE = DATA_DIR / "features" / "features.parquet"
METRICS_FILE = REPORTS_DIR / "latest_metrics.json"
MONTHLY_CRON = "0 3 1 * *"  # 03:00 UTC (08:00 PKT) on the 1st of every month

# registry name -> module that provides train(features=..., clean=...)
TRAINERS = {
    "regression": "solarsense.train_regression",  # Member B
    "classifier": "solarsense.train_classifier",  # Member C
    "clustering": "solarsense.train_clustering",  # Member C
    "recommender": "solarsense.train_recommender",  # PCA space -> "cities like yours"
    "association": "solarsense.train_association",  # Apriori rules behind low-sun days
}


@task(name="ingest NASA POWER", retries=3, retry_delay_seconds=30)
def ingest_task(force: bool = False, url: str = POWER_URL) -> int:
    """Download any missing city files. Cached cities are skipped, so a retry
    resumes where the failed attempt stopped."""
    return len(ingest_all(force=force, url=url))


@task(name="validate and clean")
def validate_task() -> dict:
    _, report = validate_dir(RAW_DIR, CLEAN_FILE)
    return asdict(report)


@task(name="DeepChecks integrity gate")
def integrity_task() -> None:
    failed = run_integrity(load_raw(RAW_DIR))
    if failed:
        raise DataValidationError([f"DeepChecks: {name}" for name in failed])


@task(name="build features")
def features_task() -> bool:
    features = optional_import("solarsense.features")
    if features is None:
        get_run_logger().warning("solarsense.features not merged yet; skipping training")
        return False
    table = features.build_features(pd.read_parquet(CLEAN_FILE))
    FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(FEATURES_FILE, index=False)
    get_run_logger().info("features: %d rows x %d columns", *table.shape)
    return True


@task(name="dimensionality reduction (PCA)")
def pca_task() -> dict | None:
    """PCA of the 30 city climate profiles: report files and a one-line summary."""
    dimensionality = optional_import("solarsense.dimensionality")
    if dimensionality is None:
        get_run_logger().warning("solarsense.dimensionality not merged yet; skipping PCA")
        return None
    summary = dimensionality.run(pd.read_parquet(CLEAN_FILE))
    get_run_logger().info("PCA: %s", summary)
    return summary


@task(name="train model")
def train_task(name: str, module: str) -> dict | None:
    trainer = optional_import(module)
    if trainer is None:
        get_run_logger().warning("%s not merged yet; skipping %s", module, name)
        return None
    model, metrics = trainer.train(
        features=pd.read_parquet(FEATURES_FILE), clean=pd.read_parquet(CLEAN_FILE)
    )
    return {"name": name, "model": model, "metrics": metrics}


@task(name="evaluate")
def evaluate_task(trained: list[dict]) -> dict[str, dict]:
    metrics = {t["name"]: t["metrics"] for t in trained}
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.write_text(json.dumps(metrics, indent=2, default=float))
    return metrics


@task(name="save if better")
def save_if_better_task(trained: list[dict]) -> dict[str, bool]:
    registry = optional_import("solarsense.registry")
    if registry is None:
        get_run_logger().warning("solarsense.registry not merged yet; models not saved")
        return {}
    return {
        t["name"]: bool(registry.save_if_better(t["model"], t["name"], t["metrics"]))
        for t in trained
    }


@flow(name="solarsense-retrain", log_prints=True)
def retrain(force_download: bool = False, power_url: str = POWER_URL, strict: bool = False):
    start = time.monotonic()
    try:
        cities = ingest_task(force_download, power_url)
        quality = validate_task()
        integrity_task()

        trained: list[dict] = []
        pca = pca_task()
        if features_task():
            for name, module in TRAINERS.items():
                result = train_task(name, module)
                if result:
                    trained.append(result)

        skipped = sorted(set(TRAINERS) - {t["name"] for t in trained})
        if strict and skipped:
            raise RuntimeError(f"stages not available: {skipped}")

        metrics = evaluate_task(trained)
        promoted = save_if_better_task(trained)

        minutes = (time.monotonic() - start) / 60
        message = (
            f"✅ SolarSense retrain OK in {minutes:.1f} min\n"
            f"data: {cities} cities, {quality['rows_out']:,} clean rows "
            f"({quality['date_min']} to {quality['date_max']})\n"
            + (
                f"pca: {pca['pca_features']} features -> {pca['pca_components']} components "
                f"({pca['pca_explained_variance']:.0%} of variance)\n"
                if pca
                else ""
            )
            + f"{format_metrics(metrics)}\n"
            f"promoted: {promoted or 'none'}"
            + (f"\nskipped (not merged yet): {skipped}" if skipped else "")
        )
        notify(message)
        return {"metrics": metrics, "promoted": promoted, "skipped": skipped}
    except Exception as exc:
        minutes = (time.monotonic() - start) / 60
        notify(f"❌ SolarSense retrain FAILED after {minutes:.1f} min\n{type(exc).__name__}: {exc}")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or schedule the SolarSense pipeline.")
    parser.add_argument("--serve", action="store_true", help="serve the monthly schedule")
    parser.add_argument("--force", action="store_true", help="re-download all NASA data")
    parser.add_argument("--strict", action="store_true", help="fail if a stage is not merged")
    parser.add_argument(
        "--break-url",
        action="store_true",
        help="demo a failure: wrong NASA URL, cache ignored -> retries then a failure alert",
    )
    args = parser.parse_args()

    if args.serve:
        retrain.serve(name="solarsense-monthly", cron=MONTHLY_CRON)
        return
    if args.break_url:
        retrain(force_download=True, power_url=POWER_URL.replace("daily", "dailyy"))
        return
    retrain(force_download=args.force, strict=args.strict)


if __name__ == "__main__":
    main()
