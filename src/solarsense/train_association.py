"""Stage 10: association rules behind low-sun days (Apriori).

Turns every city-day into a "basket" of yes/no weather conditions and mines
rules of the form  {conditions} -> low-sun day.  Conditions are relative to
the same city and calendar month (e.g. "cloudier than usual for Lahore in
January"), so the rules describe weather situations, not just "the north is
cloudier". Thresholds come from TRAIN_YEARS only, so the holdout years test
the rules honestly.

Items (one per column of the basket table):
    winter / spring / monsoon / autumn   season of the day
    cloud_high    CLOUD_AMT  >= that city-month's 75th percentile
    humid_high    RH2M       >= that city-month's 75th percentile
    windy         WS10M      >= that city-month's 75th percentile
    cool_day      T2M        <= that city-month's 25th percentile
    rain          PRECTOTCORR >= 1 mm
    heavy_rain    PRECTOTCORR >= 10 mm
    low_sun_yesterday   the previous day in the same city was a low-sun day
    low_sun       (the consequent) sunlight < 70% of the city-month normal,
                  the same definition as C's low-sun classifier

Rules are kept when support >= MIN_SUPPORT, confidence >= MIN_CONFIDENCE and
lift >= MIN_LIFT, and dropped when a simpler rule (subset of its conditions)
is at least as confident. Each kept rule is then re-measured on HOLDOUT_YEARS.

Usage:
    python -m solarsense.train_association            # full data -> rules CSV
    python -m solarsense.train_association --save     # ... and offer to registry
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from itertools import combinations

import pandas as pd

from solarsense.config import CLEAN_FILE, REPORTS_DIR, TARGET_COLUMN
from solarsense.model_wrappers import LowSunRules
from solarsense.train_classifier import LOW_SUN_RATIO

log = logging.getLogger(__name__)

MODEL_NAME = "association"
TARGET = "low_sun"
TRAIN_YEARS = range(1984, 2019)
HOLDOUT_YEARS = range(2019, 2026)
MIN_SUPPORT = 0.005  # a pattern must occur on at least 0.5% of city-days
MIN_CONFIDENCE = 0.30
MIN_LIFT = 1.5
MAX_CONDITIONS = 3
RULES_FILE = REPORTS_DIR / "association_rules.csv"
RESULTS_FILE = REPORTS_DIR / "association_results.json"

SEASONS = {
    12: "winter",
    1: "winter",
    2: "winter",
    3: "spring",
    4: "spring",
    5: "spring",
    6: "monsoon",
    7: "monsoon",
    8: "monsoon",
    9: "monsoon",
    10: "autumn",
    11: "autumn",
}
ITEM_TEXT = {
    "winter": "it is winter (Dec-Feb)",
    "spring": "it is spring (Mar-May)",
    "monsoon": "it is monsoon season (Jun-Sep)",
    "autumn": "it is autumn (Oct-Nov)",
    "cloud_high": "clouds are heavier than usual",
    "humid_high": "humidity is higher than usual",
    "windy": "it is windier than usual",
    "cool_day": "it is cooler than usual",
    "rain": "it rains (1 mm or more)",
    "heavy_rain": "it rains heavily (10 mm or more)",
    "low_sun_yesterday": "yesterday was a low-sun day",
}
RELATIVE = {  # item -> (column, quantile, "high" or "low")
    "cloud_high": ("CLOUD_AMT", 0.75, "high"),
    "humid_high": ("RH2M", 0.75, "high"),
    "windy": ("WS10M", 0.75, "high"),
    "cool_day": ("T2M", 0.25, "low"),
}


# --- baskets -----------------------------------------------------------------


def split_years(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train / holdout by year; on short data (test fixtures) the first 70% of dates."""
    dates = pd.to_datetime(clean["date"])
    train, holdout = (
        clean[dates.dt.year.isin(TRAIN_YEARS)],
        clean[dates.dt.year.isin(HOLDOUT_YEARS)],
    )
    if train.empty or holdout.empty:
        cut = dates.quantile(0.7)
        train, holdout = clean[dates <= cut], clean[dates > cut]
    return train, holdout


def thresholds(train: pd.DataFrame) -> pd.DataFrame:
    """Per city and calendar month: the normal sunlight and the relative cut-offs."""
    df = train.assign(month=pd.to_datetime(train["date"]).dt.month)
    grouped = df.groupby(["city", "month"])
    table = grouped[TARGET_COLUMN].mean().rename("ghi_normal").to_frame()
    for item, (column, q, _) in RELATIVE.items():
        table[item] = grouped[column].quantile(q)
    return table


def baskets(clean: pd.DataFrame, limits: pd.DataFrame) -> pd.DataFrame:
    """One row per city-day, one boolean column per item (plus the target)."""
    df = clean.sort_values(["city", "date"]).copy()
    df["month"] = pd.to_datetime(df["date"]).dt.month
    df = df.join(limits, on=["city", "month"], rsuffix="_limit")
    out = pd.DataFrame(index=df.index)
    season = df["month"].map(SEASONS)
    for name in ("winter", "spring", "monsoon", "autumn"):
        out[name] = season.eq(name)
    for item, (column, _, side) in RELATIVE.items():
        limit = df[item]  # joined cut-off for this city-month
        out[item] = df[column] >= limit if side == "high" else df[column] <= limit
    out["rain"] = df["PRECTOTCORR"] >= 1.0
    out["heavy_rain"] = df["PRECTOTCORR"] >= 10.0
    low = df[TARGET_COLUMN] < LOW_SUN_RATIO * df["ghi_normal"]
    out["low_sun_yesterday"] = low.groupby(df["city"]).shift(1, fill_value=False).astype(bool)
    out[TARGET] = low
    return out.astype(bool).reset_index(drop=True)


# --- apriori -------------------------------------------------------------------


def apriori(table: pd.DataFrame, min_support: float, max_len: int) -> dict[frozenset, float]:
    """Frequent itemsets (level-wise Apriori) -> support. Columns must be boolean."""
    data = table.to_numpy(dtype=bool)
    names = list(table.columns)
    n = len(data)
    support: dict[frozenset, float] = {}
    level = []
    for j, name in enumerate(names):
        s = data[:, j].mean()
        if s >= min_support:
            support[frozenset([name])] = float(s)
            level.append(frozenset([name]))
    index = {name: j for j, name in enumerate(names)}
    size = 1
    while level and size < max_len:
        size += 1
        frequent = set(level)
        candidates = {a | b for a, b in combinations(level, 2) if len(a | b) == size}
        # Apriori pruning: every subset of a frequent itemset is frequent
        candidates = {
            c
            for c in candidates
            if all(frozenset(s) in frequent for s in combinations(c, size - 1))
        }
        level = []
        for c in candidates:
            s = data[:, [index[i] for i in c]].all(axis=1).sum() / n
            if s >= min_support:
                support[c] = float(s)
                level.append(c)
    return support


def rules_for(
    support: dict[frozenset, float],
    target: str = TARGET,
    min_confidence: float = MIN_CONFIDENCE,
    min_lift: float = MIN_LIFT,
) -> pd.DataFrame:
    """Rules {conditions} -> target from frequent itemsets, simplest first when tied."""
    base = support.get(frozenset([target]), 0.0)
    rows = []
    for itemset, s in support.items():
        if target not in itemset or len(itemset) < 2:
            continue
        antecedent = itemset - {target}
        confidence = s / support[antecedent]
        lift = confidence / base if base else 0.0
        if confidence >= min_confidence and lift >= min_lift:
            rows.append(
                {
                    "antecedent": tuple(sorted(antecedent)),
                    "support": s,
                    "confidence": confidence,
                    "lift": lift,
                }
            )
    rules = pd.DataFrame(rows, columns=["antecedent", "support", "confidence", "lift"])
    if rules.empty:
        return rules
    # drop a rule when a simpler rule (subset of its conditions) is at least as confident
    best = {frozenset(r.antecedent): r.confidence for r in rules.itertuples()}
    keep = []
    for r in rules.itertuples():
        a = frozenset(r.antecedent)
        simpler = [
            best[frozenset(s)]
            for k in range(1, len(a))
            for s in combinations(a, k)
            if frozenset(s) in best
        ]
        keep.append(not simpler or r.confidence > max(simpler) + 1e-9)
    rules = rules[keep]
    rules = rules.assign(n_conditions=rules["antecedent"].map(len))
    return rules.sort_values(["lift", "n_conditions"], ascending=[False, True]).reset_index(
        drop=True
    )


def measure(rules: pd.DataFrame, table: pd.DataFrame, target: str = TARGET) -> pd.DataFrame:
    """Confidence and lift of the given rules on another basket table (the holdout)."""
    base = table[target].mean()
    conf, lift = [], []
    for antecedent in rules["antecedent"]:
        mask = table[list(antecedent)].all(axis=1)
        c = float(table.loc[mask, target].mean()) if mask.any() else 0.0
        conf.append(c)
        lift.append(c / base if base else 0.0)
    return rules.assign(holdout_confidence=conf, holdout_lift=lift)


# --- trainer interface ---------------------------------------------------------------


def train(
    features: pd.DataFrame | None = None,
    clean: pd.DataFrame | None = None,
    *,
    write: bool = True,
    smoke: bool = False,
):
    """Interface for the Prefect flow: returns (LowSunRules, metrics dict)."""
    if clean is None:
        raise ValueError("association rules need clean= (daily clean data)")
    train_part, holdout_part = split_years(clean)
    limits = thresholds(train_part)
    train_baskets = baskets(train_part, limits)
    holdout_baskets = baskets(holdout_part, limits)

    support = apriori(train_baskets, MIN_SUPPORT, MAX_CONDITIONS + 1)
    rules = measure(rules_for(support), holdout_baskets)
    base_rate = float(train_baskets[TARGET].mean())
    model = LowSunRules(rules, base_rate, ITEM_TEXT)

    metrics = {
        "rules_found": int(len(rules)),
        "base_rate_train": round(base_rate, 4),
        "base_rate_holdout": round(float(holdout_baskets[TARGET].mean()), 4),
        "top_lift": round(float(rules["lift"].max()), 3) if len(rules) else 0.0,
        "top_confidence": round(float(rules["confidence"].max()), 3) if len(rules) else 0.0,
        "holdout_mean_confidence": round(float(rules["holdout_confidence"].mean()), 3)
        if len(rules)
        else 0.0,
        "holdout_mean_lift": round(float(rules["holdout_lift"].mean()), 3) if len(rules) else 0.0,
        "min_support": MIN_SUPPORT,
        "min_confidence": MIN_CONFIDENCE,
        "min_lift": MIN_LIFT,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if write and not smoke:
        RULES_FILE.parent.mkdir(parents=True, exist_ok=True)
        out = rules.assign(antecedent=rules["antecedent"].map(" & ".join))
        out.round(4).to_csv(RULES_FILE, index=False)
        RESULTS_FILE.write_text(json.dumps(metrics, indent=2))
    return model, metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", action="store_true", help="offer the rules to the registry")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    model, metrics = train(clean=pd.read_parquet(CLEAN_FILE))
    print(json.dumps(metrics, indent=2))
    for rule in model.describe(8):
        print("-", rule["text"], f"(holdout confidence {rule['holdout_confidence']:.0%})")
    if args.save:
        from solarsense.registry import save_if_better

        print("promoted:", save_if_better(model, MODEL_NAME, metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
