"""Analysis of the regression run (Member B): plots and tables for the report.

    train_vs_validation.png   RMSE on train / validation / test per model (over/underfitting)
    error_by_month.png        test RMSE per calendar month (is the monsoon hardest?)
    error_by_city.png         test RMSE per city, chosen model vs persistence
    predicted_vs_actual.png   one city over one test year
    error_by_month.csv, error_by_city.csv, overfitting.csv

Everything is computed on the TEST years (2023-2025), which no model or
hyper-parameter choice has seen.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (CI, Docker)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from solarsense.config import REPORTS_DIR  # noqa: E402
from solarsense.features import TARGET  # noqa: E402

OUT_DIR = REPORTS_DIR / "figures" / "regression"

# Reference categorical palette (fixed order) and recessive inks.
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
MUTED = "#9c9c9c"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
LABELS = {
    "persistence": "Persistence",
    "climatology": "Climatology",
    "ridge": "Ridge",
    "lightgbm": "LightGBM",
}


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


def _rmse(df: pd.DataFrame, pred_col: str) -> float:
    return float(np.sqrt(np.mean((df[TARGET] - df[pred_col]) ** 2)))


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_train_vs_validation(run, out: Path) -> pd.DataFrame:
    models = run.all_models()
    rows = [
        {
            "model": name,
            **{
                split: c.scores[split]["rmse"]
                for split in ("train", "validation", "test")
                if split in c.scores
            },
        }
        for name, c in models.items()
    ]
    table = pd.DataFrame(rows).set_index("model")
    table["gap_val_minus_train"] = table["validation"] - table["train"]
    table.round(4).to_csv(out / "overfitting.csv")

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(table))[::-1]
    for i, (_, row) in enumerate(table.iterrows()):
        ax.plot([row["train"], row["validation"]], [y[i], y[i]], color=GRID, linewidth=2, zorder=1)
    splits = [s for s in ("train", "validation", "test") if s in table]
    for color, split in zip(SERIES, splits, strict=False):
        ax.scatter(
            table[split],
            y,
            s=64,
            color=color,
            label=split.capitalize(),
            zorder=2,
            edgecolors="white",
            linewidths=2,
        )
    ax.set_yticks(y, [LABELS.get(m, m) for m in table.index])
    _style(ax, "RMSE by model: training vs held-out years", xlabel="RMSE (kWh/m²/day)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=9,
        labelcolor=TEXT_2,
        handletextpad=0.3,
    )
    ax.set_title(
        "RMSE by model: training vs held-out years", loc="left", fontsize=12, color=TEXT, pad=30
    )
    _save(fig, out / "train_vs_validation.png")
    return table


def _test_predictions(run) -> pd.DataFrame:
    test = run.parts["test"].copy()
    test["pred_best"] = np.clip(run.best.model.predict(test), 0, None)
    test["pred_persistence"] = run.baselines["persistence"].model.predict(test)
    test["pred_climatology"] = run.baselines["climatology"].model.predict(test)
    return test


def plot_error_by_month(test: pd.DataFrame, best_name: str, out: Path) -> pd.DataFrame:
    cols = {
        "pred_best": LABELS.get(best_name, best_name),
        "pred_persistence": "Persistence",
        "pred_climatology": "Climatology",
    }
    table = pd.DataFrame(
        {
            label: test.groupby("month").apply(_rmse, col, include_groups=False)
            for col, label in cols.items()
        }
    )
    table.index.name = "month"
    # relative error: RMSE as a share of that month's mean irradiance, so sunny
    # and cloudy months can be compared fairly
    mean_sun = test.groupby("month")[TARGET].mean()
    csv = table.copy()
    for label in table.columns:
        csv[f"{label} nRMSE"] = table[label] / mean_sun
    csv["mean_irradiance"] = mean_sun
    csv.round(4).to_csv(out / "error_by_month.csv")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axvspan(6.5, 9.5, color="#f3f3f3", zorder=0)
    ax.text(8, table.to_numpy().max() * 1.04, "monsoon", ha="center", fontsize=9, color=TEXT_2)
    for color, label in zip(SERIES, table.columns, strict=True):
        ax.plot(
            table.index,
            table[label],
            color=color,
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=1.5,
        )
    # end labels, nudged apart so they never overlap
    ends = table.iloc[-1].sort_values()
    gap = table.to_numpy().max() * 0.07
    placed: list[float] = []
    for label, value in ends.items():
        y = max(value, placed[-1] + gap) if placed else value
        placed.append(y)
        ax.annotate(
            label,
            (12, value),
            xytext=(12.25, y),
            textcoords="data",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    ax.set_xticks(range(1, 13), MONTHS)
    ax.set_xlim(0.6, 13.6)
    ax.set_ylim(0, table.to_numpy().max() * 1.12)
    _style(ax, "Forecast error by month, test years 2023–2025", ylabel="RMSE (kWh/m²/day)")
    _save(fig, out / "error_by_month.png")
    return table


def plot_error_by_city(test: pd.DataFrame, best_name: str, out: Path) -> pd.DataFrame:
    best_label = LABELS.get(best_name, best_name)
    table = pd.DataFrame(
        {
            best_label: test.groupby("city").apply(_rmse, "pred_best", include_groups=False),
            "Persistence": test.groupby("city").apply(
                _rmse, "pred_persistence", include_groups=False
            ),
        }
    ).sort_values(best_label)
    table["skill_vs_persistence"] = 1 - table[best_label] / table["Persistence"]
    table.index.name = "city"
    table.round(4).to_csv(out / "error_by_city.csv")

    fig, ax = plt.subplots(figsize=(7.5, 8))
    y = np.arange(len(table))[::-1]
    for i, (_, row) in enumerate(table.iterrows()):
        ax.plot(
            [row[best_label], row["Persistence"]], [y[i], y[i]], color=GRID, linewidth=2, zorder=1
        )
    for color, label in zip(SERIES, [best_label, "Persistence"], strict=False):
        ax.scatter(
            table[label],
            y,
            s=56,
            color=color,
            label=label,
            zorder=2,
            edgecolors="white",
            linewidths=1.5,
        )
    ax.set_yticks(y, table.index)
    _style(ax, "Test RMSE by city", xlabel="RMSE (kWh/m²/day)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        fontsize=9,
        labelcolor=TEXT_2,
    )
    ax.set_title("Test RMSE by city", loc="left", fontsize=12, color=TEXT, pad=26)
    _save(fig, out / "error_by_city.png")
    return table


def plot_predicted_vs_actual(
    test: pd.DataFrame, best_name: str, out: Path, city: str = "Lahore", year: int = 2024
) -> None:
    sub = test[(test["city"] == city) & (pd.to_datetime(test["target_date"]).dt.year == year)]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 3.8))
    dates = pd.to_datetime(sub["target_date"])
    ax.plot(dates, sub[TARGET], color=MUTED, linewidth=1.2, label="Actual (NASA POWER)")
    ax.plot(
        dates,
        sub["pred_best"],
        color=SERIES[0],
        linewidth=2,
        label=f"Forecast ({LABELS.get(best_name, best_name)})",
    )
    rmse = _rmse(sub, "pred_best")
    _style(
        ax,
        f"{city} {year}: next-day irradiance, forecast vs actual (RMSE {rmse:.2f})",
        ylabel="kWh/m²/day",
    )
    ax.set_ylim(0, None)
    ax.legend(frameon=False, loc="lower left", fontsize=9, labelcolor=TEXT_2, ncol=2)
    _save(fig, out / "predicted_vs_actual.png")


def analyse(run, out_dir: Path = OUT_DIR) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_train_vs_validation(run, out_dir)
    if run.parts["test"].empty:
        return out_dir
    test = _test_predictions(run)
    plot_error_by_month(test, run.best.family, out_dir)
    plot_error_by_city(test, run.best.family, out_dir)
    plot_predicted_vs_actual(test, run.best.family, out_dir)
    return out_dir
