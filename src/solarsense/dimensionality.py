"""Stage 8: dimensionality reduction of the 30 city climate profiles (PCA).

Each city is described by C's 17 solar-climate features (12 monthly mean
irradiance values, annual mean, year-to-year variability, low-sun share,
monsoon dip, summer temperature). The 12 monthly values move together, so the
table is highly redundant. PCA on the standardised features keeps the fewest
components that explain at least VARIANCE_TARGET of the variance.

The PCA space is what the "cities like yours" recommender measures distances
in, and the 2-D map (PC1 vs PC2) shows why the clustering zones separate.

Outputs (in reports/):
    pca_explained_variance.csv   variance explained per component
    pca_loadings.csv             how each original feature maps to each component
    pca_city_map.csv / .png      every city's position on PC1 and PC2

Usage:
    python -m solarsense.dimensionality            # full clean data -> reports
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from solarsense.config import CLEAN_FILE, REPORTS_DIR
from solarsense.train_clustering import CLUSTER_FEATURE_COLUMNS, build_city_table

log = logging.getLogger(__name__)

VARIANCE_TARGET = 0.90


@dataclass
class PcaResult:
    scaler: StandardScaler
    pca: PCA
    n_components: int
    explained: np.ndarray  # variance ratio of every component of the full PCA
    embedding: pd.DataFrame  # city, province, PC1..PCk

    @property
    def explained_kept(self) -> float:
        return float(self.explained[: self.n_components].sum())


def fit_pca(
    city_table: pd.DataFrame,
    variance_target: float = VARIANCE_TARGET,
    feature_columns: list[str] = CLUSTER_FEATURE_COLUMNS,
) -> PcaResult:
    """Standardise the city features and keep the fewest components reaching the target."""
    if len(city_table) < 2:
        raise ValueError(f"need at least 2 cities for PCA, got {len(city_table)}")
    scaler = StandardScaler().fit(city_table[feature_columns])
    scaled = scaler.transform(city_table[feature_columns])

    full = PCA(n_components=min(scaled.shape)).fit(scaled)
    cumulative = np.cumsum(full.explained_variance_ratio_)
    n = int(np.searchsorted(cumulative, variance_target - 1e-9) + 1)
    n = max(1, min(n, len(cumulative)))

    pca = PCA(n_components=n).fit(scaled)
    coords = pca.transform(scaled)
    embedding = city_table[["city", "province"]].reset_index(drop=True).copy()
    for i in range(n):
        embedding[f"PC{i + 1}"] = coords[:, i]
    return PcaResult(scaler, pca, n, full.explained_variance_ratio_, embedding)


def loadings(result: PcaResult, feature_columns: list[str] = CLUSTER_FEATURE_COLUMNS):
    """Feature x component table: how strongly each original feature drives each PC."""
    return pd.DataFrame(
        result.pca.components_.T,
        index=feature_columns,
        columns=[f"PC{i + 1}" for i in range(result.n_components)],
    )


def describe_components(result: PcaResult, top: int = 3) -> list[str]:
    """One plain line per kept component: its variance and strongest features."""
    table = loadings(result)
    lines = []
    for i, column in enumerate(table.columns):
        strongest = table[column].abs().sort_values(ascending=False).head(top).index
        parts = [f"{f} ({table.loc[f, column]:+.2f})" for f in strongest]
        lines.append(f"{column}: {result.explained[i]:.0%} of variance; " + ", ".join(parts))
    return lines


def summary(result: PcaResult) -> dict:
    return {
        "pca_features": len(result.scaler.mean_),
        "pca_components": result.n_components,
        "pca_explained_variance": round(result.explained_kept, 4),
        "pca_pc1_variance": round(float(result.explained[0]), 4),
    }


def write_report(
    result: PcaResult,
    zones: dict[str, str] | None = None,
    out_dir: Path | None = REPORTS_DIR,
) -> None:
    if out_dir is None:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "component": [f"PC{i + 1}" for i in range(len(result.explained))],
            "explained_variance": result.explained.round(4),
            "cumulative": np.cumsum(result.explained).round(4),
            "kept": [i < result.n_components for i in range(len(result.explained))],
        }
    ).to_csv(out_dir / "pca_explained_variance.csv", index=False)
    loadings(result).round(4).to_csv(out_dir / "pca_loadings.csv")
    city_map = result.embedding.copy()
    if zones:
        city_map["zone"] = city_map["city"].map(zones)
    city_map.round(4).to_csv(out_dir / "pca_city_map.csv", index=False)
    _plot_city_map(result, city_map, out_dir / "pca_city_map.png")


def _plot_city_map(result: PcaResult, city_map: pd.DataFrame, path: Path) -> None:
    if result.n_components < 2:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # plots are a report extra, never a reason to fail
        return
    fig, ax = plt.subplots(figsize=(8, 6))
    groups = city_map.groupby("zone") if "zone" in city_map else [("cities", city_map)]
    for name, group in groups:
        ax.scatter(group["PC1"], group["PC2"], s=40, label=str(name))
    for _, row in city_map.iterrows():
        ax.annotate(
            row["city"],
            (row["PC1"], row["PC2"]),
            fontsize=8,
            xytext=(3, 3),
            textcoords="offset points",
        )
    ax.set_xlabel(f"PC1 ({result.explained[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({result.explained[1]:.0%} of variance)")
    ax.set_title("Pakistani cities in PCA space of solar-climate features")
    ax.axhline(0, color="#ccc", lw=0.8)
    ax.axvline(0, color="#ccc", lw=0.8)
    if "zone" in city_map:
        ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(clean: pd.DataFrame, zones: dict[str, str] | None = None, write: bool = True) -> dict:
    """Prefect stage: PCA of the city table, report files, and a summary for the alert."""
    result = fit_pca(build_city_table(clean))
    if write:
        write_report(result, zones if zones is not None else _known_zones())
    for line in describe_components(result):
        log.info(line)
    return summary(result)


def _known_zones() -> dict[str, str] | None:
    """Zone per city from C's committed city_stats.json, to colour the PCA map."""
    try:
        from solarsense.train_clustering import load_city_stats

        return {city: stats["zone"] for city, stats in load_city_stats().items()}
    except Exception:  # the map is a report extra; never fail the flow for it
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = fit_pca(build_city_table(pd.read_parquet(CLEAN_FILE)))
    write_report(result, _known_zones())
    print(summary(result))
    for line in describe_components(result):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
