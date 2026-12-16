"""Tests for the live data used to forecast the real tomorrow (Member B).

No network: the NASA and Open-Meteo downloads are replaced by small tables.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from solarsense import live
from solarsense.features import (
    FEATURE_COLUMNS,
    HISTORY_DAYS,
    LIVE_FEATURE_COLUMNS,
    build_features,
    features_for_prediction,
)

from conftest import make_raw

CITIES = pd.DataFrame(
    {"city": ["Testville"], "province": ["Test"], "latitude": [30.0], "longitude": [70.0]}
)
TODAY = pd.Timestamp("2026-12-16")


def nasa_until(days_late: int, n: int = 120) -> pd.DataFrame:
    """NASA-like data for Testville ending `days_late` days before TODAY."""
    end = TODAY - pd.Timedelta(days=days_late)
    raw = make_raw(days=n, start=str((end - pd.Timedelta(days=n - 1)).date()))
    return raw


def open_meteo_like(nasa: pd.DataFrame, ratio: float = 1.0, offset: float = 0.0) -> pd.DataFrame:
    """Open-Meteo-like data up to TODAY: NASA's values / ratio, temperature - offset."""
    dates = pd.date_range(nasa["date"].min(), TODAY, freq="D")
    frame = pd.DataFrame({"date": dates, "city": "Testville"})
    base = nasa.set_index("date").reindex(dates)
    frame["ALLSKY_SFC_SW_DWN"] = base["ALLSKY_SFC_SW_DWN"].fillna(4.0).to_numpy() / ratio
    frame["T2M"] = base["T2M"].fillna(20.0).to_numpy() - offset
    frame["T2M_MAX"] = frame["T2M"] + 6
    return frame


# --- live features ---------------------------------------------------------------


def test_live_features_drop_cloud_and_humidity():
    assert set(LIVE_FEATURE_COLUMNS) < set(FEATURE_COLUMNS)
    assert len(LIVE_FEATURE_COLUMNS) == 20
    assert not [c for c in LIVE_FEATURE_COLUMNS if "CLOUD" in c or "cloud" in c or "RH2M" in c]
    assert "ALLSKY_SFC_SW_DWN_lag1" in LIVE_FEATURE_COLUMNS
    assert "toa_irradiance" in LIVE_FEATURE_COLUMNS


def test_live_rows_survive_missing_cloud():
    raw = make_raw(days=60)
    raw.loc[raw.index[-10:], ["CLOUD_AMT", "RH2M"]] = np.nan  # NASA has not published them
    row = features_for_prediction(raw, columns=LIVE_FEATURE_COLUMNS)
    assert row["date"].iloc[0] == raw["date"].max()  # forecast from the latest day
    # the evaluated model's features need cloud, so they stop 10 days earlier
    assert features_for_prediction(raw)["date"].iloc[0] < raw["date"].max()
    full = build_features(raw, columns=LIVE_FEATURE_COLUMNS)
    assert full["date"].max() == raw["date"].max() - pd.Timedelta(days=1)


# --- calibration -----------------------------------------------------------------


def test_calibration_recovers_ratio_and_offset():
    nasa = nasa_until(5)
    cal = live.calibrate(nasa, open_meteo_like(nasa, ratio=1.1, offset=-3.0))["Testville"]
    assert cal.irradiance_ratio == pytest.approx(1.1, rel=1e-6)
    assert cal.temperature_offset == pytest.approx(-3.0, abs=1e-6)
    assert cal.overlap_days == len(nasa)


def test_calibration_needs_enough_days_and_stays_in_bounds():
    short = nasa_until(5, n=live.MIN_OVERLAP_DAYS - 1)
    cal = live.calibrate(short, open_meteo_like(short, ratio=1.1))["Testville"]
    assert (cal.irradiance_ratio, cal.temperature_offset) == (1.0, 0.0)

    nasa = nasa_until(5)
    wild = live.calibrate(nasa, open_meteo_like(nasa, ratio=3.0, offset=-40))["Testville"]
    assert wild.irradiance_ratio == live.RATIO_LIMITS[1]
    assert wild.temperature_offset == -live.OFFSET_LIMIT


# --- combining -------------------------------------------------------------------


def test_combine_prefers_nasa_and_fills_the_rest_up_to_today():
    nasa = nasa_until(5)
    nasa.loc[nasa.index[-3:], ["T2M"]] = np.nan  # temperature published 2 days later
    om = open_meteo_like(nasa, ratio=1.25, offset=2.0)
    cal = {"Testville": live.Calibration(1.25, 2.0, 100)}
    out = live.combine(CITIES, TODAY, nasa=nasa, open_meteo=om, calibration=cal)

    assert out["date"].max() == TODAY
    assert len(out) == live.LIVE_DAYS
    last_nasa = nasa["date"].max()
    from_nasa = out[out["date"] <= last_nasa]
    filled = out[out["date"] > last_nasa]
    assert (from_nasa["source"] == "nasa").all()
    assert (filled["source"] == "open-meteo").all() and len(filled) == 5
    # NASA's own values are untouched
    merged = from_nasa.merge(nasa, on="date", suffixes=("", "_nasa"))
    assert np.allclose(merged["ALLSKY_SFC_SW_DWN"], merged["ALLSKY_SFC_SW_DWN_nasa"])
    # filled days are corrected onto NASA's scale
    om_today = om.set_index("date").loc[TODAY]
    today = out.set_index("date").loc[TODAY]
    assert today["ALLSKY_SFC_SW_DWN"] == pytest.approx(om_today["ALLSKY_SFC_SW_DWN"] * 1.25)
    assert today["T2M"] == pytest.approx(om_today["T2M"] + 2.0)
    # clearness index derived for the filled days, inside (0, 1)
    assert filled["ALLSKY_KT"].between(0, 1).all()
    # every live input is there for the last 30 days
    assert out.tail(HISTORY_DAYS)[live.LIVE_INPUTS].notna().all().all()


def test_live_history_gives_a_forecast_for_tomorrow():
    nasa = nasa_until(5)
    out = live.combine(CITIES, TODAY, nasa=nasa, open_meteo=open_meteo_like(nasa))
    data = live.LiveData(out, TODAY, nasa["date"].max(), datetime.now(UTC))
    assert data.complete_cities() == ["Testville"]
    row = features_for_prediction(out, columns=LIVE_FEATURE_COLUMNS)
    assert row["target_date"].iloc[0] == TODAY + pd.Timedelta(days=1)
    summary = data.summary()
    assert summary["as_of"] == "2026-12-16" and summary["open_meteo_days"] == 5


def test_city_with_a_missing_recent_day_is_not_ready():
    nasa = nasa_until(5)
    om = open_meteo_like(nasa)
    om = om[om["date"] != TODAY - pd.Timedelta(days=1)]  # Open-Meteo missed yesterday
    out = live.combine(CITIES, TODAY, nasa=nasa, open_meteo=om)
    assert live.LiveData(out, TODAY, None, datetime.now(UTC)).complete_cities() == []


def test_today_is_pakistan_time():
    late_evening_utc = datetime(2026, 12, 16, 20, 0, tzinfo=UTC)  # 01:00 on the 17th in PKT
    assert live.today_in_pakistan(late_evening_utc) == pd.Timestamp("2026-12-17")


# --- downloads (fake HTTP) -------------------------------------------------------


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, payload):
        self.payload, self.params = payload, None

    def get(self, url, params=None, timeout=None):
        self.params = params
        return FakeResponse(self.payload)


def test_fetch_open_meteo_converts_units():
    daily = {
        "time": ["2026-12-15", "2026-12-16"],
        "shortwave_radiation_sum": [18.0, None],  # MJ/m^2; a missing day stays missing
        "temperature_2m_mean": [12.0, 13.0],
        "temperature_2m_max": [20.0, 21.0],
    }
    session = FakeSession({"daily": daily})  # one location: a single object, not a list
    out = live.fetch_open_meteo(CITIES, past_days=1, session=session)
    assert out["ALLSKY_SFC_SW_DWN"].iloc[0] == pytest.approx(5.0)  # 18 MJ = 5 kWh
    assert np.isnan(out["ALLSKY_SFC_SW_DWN"].iloc[1])
    assert list(out["city"]) == ["Testville", "Testville"]
    assert session.params["timezone"] == "Asia/Karachi"


def test_fetch_open_meteo_rejects_a_short_reply():
    two = pd.concat([CITIES, CITIES.assign(city="Other")], ignore_index=True)
    with pytest.raises(ValueError, match="2 cities"):
        live.fetch_open_meteo(two, session=FakeSession([{"daily": {}}]))


def test_refresh_survives_a_nasa_outage(monkeypatch):
    nasa = nasa_until(5)
    monkeypatch.setattr(live, "fetch_open_meteo", lambda *a, **k: open_meteo_like(nasa))
    monkeypatch.setattr(
        live, "fetch_nasa_recent", lambda *a, **k: pd.DataFrame(columns=["date", "city"])
    )
    data = live.refresh(CITIES, today=TODAY)
    assert data.nasa_until is None and data.calibration == {}
    assert data.complete_cities() == ["Testville"]  # Open-Meteo filled every day


# --- training --------------------------------------------------------------------


def test_live_models_train_and_register(tmp_path):
    pytest.importorskip("lightgbm")
    from conftest import fixture_files

    if not fixture_files():
        pytest.skip("NASA fixtures not available")
    from solarsense import train_live
    from solarsense.registry import load_latest, save_if_better
    from solarsense.validate import load_raw, validate_frame

    clean, _ = validate_frame(load_raw(fixture_files()[0].parent))
    models = train_live.train(build_features(clean), smoke=True, write=False)
    assert set(models) == {"regression_live", "classifier_live"}
    for name, (model, metrics) in models.items():
        assert metrics["features"] == len(LIVE_FEATURE_COLUMNS)
        assert save_if_better(model, name, metrics, directory=tmp_path)
        loaded = load_latest(name, directory=tmp_path)
        row = features_for_prediction(clean[clean["city"] == "Lahore"], LIVE_FEATURE_COLUMNS)
        assert len(loaded.predict(row)) == 1
