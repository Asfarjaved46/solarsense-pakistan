"""Analysis of the low-sun classification run (Member C): plots and tables.

    confusion_matrices.png    test confusion matrices: Logistic Regression vs Random Forest
    importance.png            permutation importance (F1 drop) on the Random Forest
    threshold_tuning.png      validation precision / recall / F1 across thresholds
    pr_curve.png              precision-recall curve on test years (2023-2025)
    low_sun_by_city.png       share of low-sun days per city (imbalance overview)
    confusion_matrices.csv, feature_importance.csv, low_sun_by_city.csv, weather_findings.csv
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from solarsense.config import REPORTS_DIR  # noqa: E402
from solarsense.features import FEATURE_COLUMNS  # noqa: E402
from solarsense.train_classifier import THRESHOLDS, low_sun_share_by_city  # noqa: E402

OUT_DIR = REPORTS_DIR / "figures" / "classification"

SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
MUTED = "#9c9c9c"

LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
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


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_confusion_matrices(run, out: Path) -> pd.DataFrame:
    split = "test" if "test" in run.parts and len(run.parts["test"]) else "validation"
    models = run.all_models()
    rows = []
    for name, cand in models.items():
        cm = cand.confusion_matrices[split]
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
        rows.append(
            {
                "model": name,
                "split": split,
                "threshold": cand.threshold,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "f1": round(cand.scores[split]["f1"], 4),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(out / "confusion_matrices.csv", index=False)

    fig, axes = plt.subplots(1, len(models), figsize=(4.5 * len(models), 3.8))
    if len(models) == 1:
        axes = [axes]
    for ax, (name, cand) in zip(axes, models.items(), strict=True):
        cm = cand.confusion_matrices[split]
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        norm = cm / row_sums
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                color = "white" if norm[i, j] > 0.55 else TEXT
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}\n({norm[i, j]:.1%})",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9,
                )
        ax.set_xticks([0, 1], ["Normal (0)", "Low-sun (1)"])
        ax.set_yticks([0, 1], ["Normal (0)", "Low-sun (1)"])
        ax.set_xlabel("Predicted", color=TEXT_2, fontsize=9)
        ax.set_ylabel("Actual", color=TEXT_2, fontsize=9)
        ax.set_title(
            f"{LABELS.get(name, name)}\n({split}, t={cand.threshold:.2f}, "
            f"F1={cand.scores[split]['f1']:.3f})",
            fontsize=10,
            color=TEXT,
            pad=10,
        )
    fig.suptitle("Confusion matrices on held-out years", x=0.02, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    _save(fig, out / "confusion_matrices.png")
    return table


def plot_threshold_tuning(run, out: Path) -> None:
    val_df = run.parts["validation"]
    y_val = run.labels["validation"]
    cand = run.best
    probs = cand.model.predict_proba(val_df)[:, 1]

    prec, rec, f1s = [], [], []
    for t in THRESHOLDS:
        preds = (probs >= t).astype(int)
        prec.append(precision_score(y_val, preds, zero_division=0))
        rec.append(recall_score(y_val, preds, zero_division=0))
        f1s.append(f1_score(y_val, preds, zero_division=0))

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(THRESHOLDS, prec, color=SERIES[0], linewidth=2, label="Precision")
    ax.plot(THRESHOLDS, rec, color=SERIES[1], linewidth=2, label="Recall")
    ax.plot(THRESHOLDS, f1s, color=SERIES[2], linewidth=2.5, label="F1")
    ax.axvline(cand.threshold, color=TEXT, linestyle="--", linewidth=1.2)
    ax.annotate(
        f"chosen t={cand.threshold:.2f}\n(val F1={cand.val_f1:.3f})",
        xy=(cand.threshold, cand.val_f1),
        xytext=(min(cand.threshold + 0.06, 0.72), max(cand.val_f1 - 0.14, 0.1)),
        fontsize=9,
        color=TEXT,
        arrowprops={"arrowstyle": "->", "color": TEXT_2, "lw": 1},
    )
    ax.set_ylim(0, 1.02)
    _style(
        ax,
        f"Decision threshold tuning on validation years ({LABELS.get(cand.family, cand.family)})",
        ylabel="Score",
        xlabel="Probability threshold",
    )
    ax.legend(frameon=False, loc="lower left", fontsize=9, labelcolor=TEXT_2, ncol=3)
    _save(fig, out / "threshold_tuning.png")


def plot_pr_curve(run, out: Path) -> None:
    split = "test" if "test" in run.parts and len(run.parts["test"]) else "validation"
    df = run.parts[split]
    y = run.labels[split]
    baseline_rate = float(y.mean())

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for color, (name, cand) in zip(SERIES, run.all_models().items(), strict=False):
        probs = cand.model.predict_proba(df)[:, 1]
        prec, rec, _ = precision_recall_curve(y, probs)
        ap = cand.scores[split]["pr_auc"]
        ax.plot(
            rec,
            prec,
            color=color,
            linewidth=2,
            label=f"{LABELS.get(name, name)} (PR-AUC {ap:.3f})",
        )
    ax.axhline(
        baseline_rate,
        color=MUTED,
        linestyle="--",
        linewidth=1.2,
        label=f"No-skill baseline ({baseline_rate:.3f})",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    _style(
        ax,
        f"Precision–Recall curve on {split} years",
        ylabel="Precision",
        xlabel="Recall",
    )
    ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=TEXT_2)
    _save(fig, out / "pr_curve.png")


def plot_low_sun_by_city(run, out: Path) -> pd.DataFrame:
    full_df = pd.concat(list(run.parts.values()), ignore_index=True)
    full_labels = pd.concat(list(run.labels.values()), ignore_index=True)
    summary = low_sun_share_by_city(full_df, full_labels)
    summary.round(4).to_csv(out / "low_sun_by_city.csv")

    fig, ax = plt.subplots(figsize=(7.5, 8))
    y = np.arange(len(summary))[::-1]
    ax.barh(y, summary["low_sun_share"] * 100, color=SERIES[0], height=0.65)
    mean_pct = float(full_labels.mean() * 100)
    ax.axvline(mean_pct, color=SERIES[1], linestyle="--", linewidth=1.4)
    ax.text(
        mean_pct + 0.4,
        len(summary) - 0.8,
        f"overall {mean_pct:.1f}%",
        color=SERIES[1],
        fontsize=9,
    )
    ax.set_yticks(y, summary.index)
    _style(
        ax,
        "Share of low-sun days (<70% city-month mean) by city",
        xlabel="Low-sun days (%)",
    )
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _save(fig, out / "low_sun_by_city.png")
    return summary


def plot_permutation_importance(
    run, out: Path, sample_rows: int = 12_000, n_repeats: int = 5
) -> pd.DataFrame:
    cand = run.best_rf or run.best
    split = "test" if "test" in run.parts and len(run.parts["test"]) else "validation"
    df = run.parts[split]
    y = run.labels[split]
    if len(df) > sample_rows:
        idx = df.sample(sample_rows, random_state=42).index
        df = df.loc[idx]
        y = y.loc[idx]

    result = permutation_importance(
        cand.model,
        df,
        y,
        scoring="f1",
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=1,
    )
    imp = pd.DataFrame(
        {
            "feature": list(df.columns),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    imp = imp[imp["feature"].isin(FEATURE_COLUMNS)].sort_values("importance_mean", ascending=False)
    imp.round(5).to_csv(out / "feature_importance.csv", index=False)

    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    y_pos = np.arange(len(top))
    ax.barh(
        y_pos,
        top["importance_mean"],
        xerr=top["importance_std"],
        color=SERIES[0],
        height=0.62,
        error_kw={"ecolor": TEXT_2, "lw": 1},
    )
    ax.set_yticks(y_pos, top["feature"])
    _style(
        ax,
        "Top 12 drivers of low-sun warnings (permutation importance on F1)",
        xlabel="Mean F1 drop when feature is permuted",
    )
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _save(fig, out / "importance.png")
    return imp


def summarize_weather_findings(run, out: Path) -> pd.DataFrame:
    """Compare feature distributions on low-sun vs normal days for plain findings."""
    split = "test" if "test" in run.parts and len(run.parts["test"]) else "validation"
    df = run.parts[split].copy()
    df["low_sun"] = run.labels[split].to_numpy()
    df["cloud_3d_change"] = df["CLOUD_AMT_lag1"] - df["CLOUD_AMT_lag3"]
    df["rh_3d_change"] = df["RH2M_lag1"] - df["RH2M_lag3"]

    cols = [
        "ALLSKY_SFC_SW_DWN_lag1",
        "ALLSKY_KT_lag1",
        "CLOUD_AMT_lag1",
        "RH2M_lag1",
        "ghi_roll7",
        "cloud_roll7",
        "cloud_3d_change",
        "rh_3d_change",
    ]
    means = df.groupby("low_sun")[cols].mean().T
    means.columns = ["normal_day_mean", "low_sun_day_mean"]
    means["diff_low_sun_minus_normal"] = means["low_sun_day_mean"] - means["normal_day_mean"]
    means.index.name = "feature"
    means.round(3).to_csv(out / "weather_findings.csv")
    return means


def analyse(run, out_dir: Path = OUT_DIR) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_confusion_matrices(run, out_dir)
    plot_threshold_tuning(run, out_dir)
    plot_pr_curve(run, out_dir)
    plot_low_sun_by_city(run, out_dir)
    plot_permutation_importance(run, out_dir)
    summarize_weather_findings(run, out_dir)
    return out_dir
