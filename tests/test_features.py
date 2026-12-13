"""Feature tests: alignment of lags and target, no leakage, the shared time split."""

from __future__ import annotations

import pandas as pd
import pytest

from solarsense.features import (
    FEATURE_COLUMNS,
    HISTORY_DAYS,
    ID_COLUMNS,
    TARGET,
    build_features,
    features_for_prediction,
    split_by_time,
)

from conftest import make_raw


def _series(df, city, col):
    return df[df["city"] == city].set_index("date")[col]


@pytest.fixture
def clean():
    a = make_raw("A", days=120, seed=0)
    b = make_raw("B", days=120, seed=1)
    return pd.concat([a, b], ignore_index=True)


def test_columns_and_row_count(clean):
    table = build_features(clean)
    assert list(table.columns) == ID_COLUMNS + FEATURE_COLUMNS + [TARGET]
    # each city loses its first HISTORY_DAYS-1 days (no full history) and its last day (no target)
    assert (table.groupby("city").size() == 120 - (HISTORY_DAYS - 1) - 1).all()
    assert not table[FEATURE_COLUMNS + [TARGET]].isna().any().any()


def test_target_is_next_day_and_lag1_is_today(clean):
    table = build_features(clean)
    raw = _series(clean, "A", "ALLSKY_SFC_SW_DWN")
    row = table[table["city"] == "A"].iloc[10]
    day = row["date"]
    assert row["target_date"] == day + pd.Timedelta(days=1)
    assert row[TARGET] == raw[day + pd.Timedelta(days=1)]
    assert row["ALLSKY_SFC_SW_DWN_lag1"] == raw[day]
    assert row["ALLSKY_SFC_SW_DWN_lag2"] == raw[day - pd.Timedelta(days=1)]
    assert row["ALLSKY_SFC_SW_DWN_lag7"] == raw[day - pd.Timedelta(days=6)]
    assert row["ghi_roll7"] == pytest.approx(raw[day - pd.Timedelta(days=6) : day].mean())


def test_no_future_information_in_features(clean):
    """Changing tomorrow's value must change only the target, never a feature."""
    table = build_features(clean)
    day = table["date"].iloc[40]
    tomorrow = day + pd.Timedelta(days=1)
    changed = clean.copy()
    changed.loc[(changed["city"] == "A") & (changed["date"] == tomorrow), "ALLSKY_SFC_SW_DWN"] = 0.1
    table2 = build_features(changed)
    sel = (table["city"] == "A") & (table["date"] == day)
    pd.testing.assert_frame_equal(table.loc[sel, FEATURE_COLUMNS], table2.loc[sel, FEATURE_COLUMNS])
    assert table2.loc[sel, TARGET].item() == 0.1


def test_cities_do_not_leak_into_each_other(clean):
    table = build_features(clean)
    first_b = table[table["city"] == "B"].iloc[0]
    raw_b = _series(clean, "B", "ALLSKY_SFC_SW_DWN")
    assert first_b["date"] == raw_b.index[HISTORY_DAYS - 1]  # B's own 30-day history
    assert first_b["ALLSKY_SFC_SW_DWN_lag7"] == raw_b.iloc[HISTORY_DAYS - 7]


def test_missing_day_is_not_treated_as_yesterday(clean):
    gap_day = clean["date"].iloc[60]
    holed = clean[~((clean["city"] == "A") & (clean["date"] == gap_day))]
    table = build_features(holed)
    a_dates = set(table.loc[table["city"] == "A", "date"])
    # the day before the gap has no target, and no row whose 30-day history
    # spans the gap may exist (its lags/rolling means would be misaligned)
    assert gap_day - pd.Timedelta(days=1) not in a_dates
    for offset in range(HISTORY_DAYS):
        assert gap_day + pd.Timedelta(days=offset) not in a_dates
    assert gap_day + pd.Timedelta(days=HISTORY_DAYS) in a_dates  # full history again
    # city B is untouched
    assert len(table[table["city"] == "B"]) == 120 - HISTORY_DAYS


def test_toa_and_season_features_are_sensible(clean):
    table = build_features(clean)
    assert table["toa_irradiance"].between(0, 12.5).all()
    assert ((table["doy_sin"] ** 2 + table["doy_cos"] ** 2) - 1).abs().max() < 1e-9
    assert (table["month"] == table["target_date"].dt.month).all()


def test_split_by_time_uses_target_date_and_does_not_overlap():
    dates = pd.date_range("2018-12-29", "2019-01-03", freq="D")
    df = pd.DataFrame({"date": dates, "target_date": dates + pd.Timedelta(days=1)})
    parts = split_by_time(df)
    assert parts["train"]["target_date"].max() == pd.Timestamp("2018-12-31")
    assert parts["validation"]["target_date"].min() == pd.Timestamp("2019-01-01")
    assert sum(len(p) for p in parts.values()) == len(df)


def test_default_split_years():
    df = pd.DataFrame({"target_date": pd.to_datetime(["1990-06-01", "2020-06-01", "2024-06-01"])})
    parts = split_by_time(df)
    assert [len(parts[k]) for k in ("train", "validation", "test")] == [1, 1, 1]


def test_features_for_prediction(clean):
    rows = features_for_prediction(clean)
    assert len(rows) == 2 and set(rows["city"]) == {"A", "B"}
    last = clean["date"].max()
    assert (rows["date"] == last).all()
    assert (rows["target_date"] == last + pd.Timedelta(days=1)).all()
    assert TARGET not in rows.columns


def test_features_for_prediction_needs_enough_history():
    with pytest.raises(ValueError, match="at least"):
        features_for_prediction(make_raw(days=10))


def test_missing_input_column_fails(clean):
    with pytest.raises(ValueError, match="missing columns"):
        build_features(clean.drop(columns=["CLOUD_AMT"]))
