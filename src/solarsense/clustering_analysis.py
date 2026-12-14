"""Analysis of the solar-climate clustering run (Member C): plots and tables.

    k_selection.png     silhouette score and inertia elbow plot for k = 2..7
    zone_map.png        Pakistan cities lat/lon scatter coloured by solar zone
    zone_profiles.png   12-month irradiance profile per solar zone
    city_clusters.csv, zone_summary.csv
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from solarsense.config import REPORTS_DIR  # noqa: E402
from solarsense.train_clustering import MONTH_COLUMNS  # noqa: E402

OUT_DIR = REPORTS_DIR / "figures" / "clustering"

SERIES = ["#257de0", "#f47230", "#00b894", "#8e44ad", "#d63031", "#e1b12c", "#2d3436"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _style(ax, title: str, ylabel: str | None = None, xlabel: str | None = None) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=12)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_k_selection(run, out: Path) -> None:
    df = run.k_selection
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))

    ax1.plot(
        df["k"],
        df["kmeans_silhouette"],
        color=SERIES[0],
        linewidth=2,
        marker="o",
        label="K-Means",
    )
    ax1.plot(
        df["k"],
        df["agglomerative_silhouette"],
        color=SERIES[1],
        linewidth=2,
        linestyle="--",
        marker="s",
        label="Agglomerative",
    )
    ax1.axvline(run.best_k, color=TEXT, linestyle=":", linewidth=1.2)
    _style(ax1, "Silhouette score by k", ylabel="Silhouette score", xlabel="Number of clusters (k)")
    ax1.set_xticks(df["k"])
    ax1.legend(frameon=False, fontsize=9, labelcolor=TEXT_2)

    ax2.plot(df["k"], df["kmeans_inertia"], color=SERIES[2], linewidth=2, marker="o")
    ax2.axvline(run.best_k, color=TEXT, linestyle=":", linewidth=1.2)
    _style(
        ax2,
        "Elbow plot (K-Means inertia)",
        ylabel="Inertia (WCSS)",
        xlabel="Number of clusters (k)",
    )
    ax2.set_xticks(df["k"])

    fig.tight_layout()
    _save(fig, out / "k_selection.png")


def plot_zone_map(run, out: Path) -> None:
    table = run.city_table
    zones = sorted(table["zone"].unique())
    fig, ax = plt.subplots(figsize=(8.2, 6.8))

    for idx, zone in enumerate(zones):
        sub = table[table["zone"] == zone]
        color = SERIES[idx % len(SERIES)]
        ax.scatter(
            sub["longitude"],
            sub["latitude"],
            s=85,
            color=color,
            label=f"{zone} ({len(sub)})",
            edgecolors="white",
            linewidths=1.5,
            zorder=3,
        )
        for _, row in sub.iterrows():
            city = row["city"]
            offset = (4, 4)
            ha = "left"
            if city == "Dera Ghazi Khan":
                offset = (-5, -3)
                ha = "right"
            elif city == "Abbottabad":
                offset = (4, -8)
            ax.annotate(
                city,
                (row["longitude"], row["latitude"]),
                xytext=offset,
                textcoords="offset points",
                ha=ha,
                fontsize=7.5,
                color=TEXT,
            )

    _style(
        ax,
        f"Pakistan solar-climate zones (K-Means, k={run.best_k})",
        ylabel="Latitude (°N)",
        xlabel="Longitude (°E)",
    )
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5, labelcolor=TEXT)
    _save(fig, out / "zone_map.png")


def plot_zone_profiles(run, out: Path) -> None:
    table = run.city_table
    zones = sorted(table["zone"].unique())
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(1, 13)
    ax.axvspan(6.5, 8.5, color="#f3f3f3", zorder=0)
    ax.text(
        7.5,
        table[MONTH_COLUMNS].to_numpy().max() * 1.03,
        "Jul–Aug monsoon",
        ha="center",
        fontsize=8.5,
        color=TEXT_2,
    )

    for idx, zone in enumerate(zones):
        sub = table[table["zone"] == zone]
        profile = sub[MONTH_COLUMNS].mean().to_numpy()
        ax.plot(
            x,
            profile,
            color=SERIES[idx % len(SERIES)],
            linewidth=2.2,
            marker="o",
            markersize=4.5,
            label=zone,
        )

    ax.set_xticks(x, MONTHS)
    ax.set_ylim(0, table[MONTH_COLUMNS].to_numpy().max() * 1.12)
    _style(ax, "Monthly solar irradiance profile per zone", ylabel="Mean GHI (kWh/m²/day)")
    ax.legend(frameon=False, loc="lower center", fontsize=8.5, labelcolor=TEXT, ncol=2)
    _save(fig, out / "zone_profiles.png")


def save_tables(run, out: Path) -> None:
    run.city_table.round(4).to_csv(out / "city_clusters.csv", index=False)
    summary = (
        run.city_table.groupby(["zone_id", "zone"], as_index=False)
        .agg(
            n_cities=("city", "size"),
            annual_mean_ghi=("annual_mean_ghi", "mean"),
            interannual_std_ghi=("interannual_std_ghi", "mean"),
            low_sun_share=("low_sun_share", "mean"),
            monsoon_dip=("monsoon_dip", "mean"),
            summer_mean_t2m=("summer_mean_t2m", "mean"),
            cities=("city", lambda s: ", ".join(sorted(s))),
        )
        .sort_values("zone_id")
    )
    summary.round(4).to_csv(out / "zone_summary.csv", index=False)


def analyse(run, out_dir: Path = OUT_DIR) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_tables(run, out_dir)
    plot_k_selection(run, out_dir)
    plot_zone_map(run, out_dir)
    plot_zone_profiles(run, out_dir)
    return out_dir
