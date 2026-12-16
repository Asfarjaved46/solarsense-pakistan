"""API tests (Member D): every endpoint returns 200 on good input and 422 on bad
input, and predictions fall in sensible ranges.

The real models are too slow to train in CI, so the fixture trains B's and C's
models in smoke mode on the real NASA fixtures (Lahore and Quetta, 2023-2024),
saves them to a temporary registry, and starts the app against that.
"""

from __future__ import annotations

import io
import re
from datetime import datetime

import pandas as pd
import pytest

from conftest import fixture_files, requires_fixtures

pytest.importorskip("fastapi")
pytest.importorskip("lightgbm")
pytest.importorskip("pyarrow")

pytestmark = requires_fixtures

CITY = "Lahore"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from solarsense.features import build_features
    from solarsense.registry import save_model
    from solarsense.validate import load_raw, validate_frame

    models_dir = tmp_path_factory.mktemp("models")
    history_file = models_dir / "recent_history.csv"

    clean, _ = validate_frame(load_raw(fixture_files()[0].parent))
    features = build_features(clean)
    clean.groupby("city").tail(60).to_csv(history_file, index=False)

    from solarsense import train_classifier, train_clustering, train_regression

    for name, trainer in [
        ("regression", train_regression),
        ("classifier", train_classifier),
        ("clustering", train_clustering),
    ]:
        model, metrics = trainer.train(features=features, clean=clean, smoke=True, write=False)
        save_model(model, name, metrics, directory=models_dir)

    from solarsense import train_live

    for name, (model, metrics) in train_live.train(features, smoke=True, write=False).items():
        save_model(model, name, metrics, directory=models_dir)

    mp = pytest.MonkeyPatch()
    mp.setenv("SOLARSENSE_MODELS_DIR", str(models_dir))
    # no background downloads in tests: live data is put in place by the live tests
    mp.setenv("SOLARSENSE_LIVE", "0")
    from api import service

    mp.setattr(service, "HISTORY_FILE", history_file)
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as test_client:
        test_client.clean = clean  # for building custom-history requests
        yield test_client
    mp.undo()


def custom_history(clean: pd.DataFrame, days: int = 35) -> list[dict]:
    rows = clean[clean["city"] == CITY].tail(days)
    names = {
        "ALLSKY_SFC_SW_DWN": "irradiance",
        "CLRSKY_SFC_SW_DWN": "clear_sky_irradiance",
        "ALLSKY_KT": "clearness_index",
        "T2M": "temperature",
        "T2M_MAX": "temperature_max",
        "RH2M": "humidity",
        "PRECTOTCORR": "precipitation",
        "WS10M": "wind_speed",
        "PS": "pressure",
        "CLOUD_AMT": "cloud_amount",
    }
    out = rows[["date", *names]].rename(columns=names)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out.to_dict("records")


# --- service endpoints ------------------------------------------------------------


def test_home_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    # the page only calls endpoints that exist
    endpoints = ("/zones", "/forecast/irradiance", "/forecast/low-sun", "/size-system")
    for path in endpoints + ("/size-system/upload",):
        assert path in page
    assert "/" not in client.get("/openapi.json").json()["paths"]  # kept out of the API docs
    # electricity use is an explicit choice: typed bills or an uploaded file
    assert 'name="usage" value="season"' in page
    assert 'name="usage" value="upload"' in page
    assert 'download="sample-bills.csv"' in page


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert set(body["models"]) == {
        "regression",
        "classifier",
        "clustering",
        "regression_live",
        "classifier_live",
    }
    assert all(v == 1 for v in body["models"].values())
    assert body["cities"] == 30
    assert "X-Process-Time-Ms" in r.headers


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    models = r.json()["models"]
    assert {"regression", "classifier", "clustering"} <= set(models)
    assert "val_rmse" in models["regression"]["metrics"]


# --- forecasts ----------------------------------------------------------------------


def test_irradiance_forecast_with_stored_history(client):
    r = client.post("/forecast/irradiance", json={"city": "  lahore ", "kwp": 5})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["city"] == CITY
    assert 0 <= body["irradiance_kwh_m2"] <= 12
    assert body["expected_kwh"] == pytest.approx(body["irradiance_kwh_m2"] * 5 * 0.78, abs=0.02)
    forecast, until = pd.Timestamp(body["forecast_date"]), pd.Timestamp(body["data_until"])
    assert forecast - until == pd.Timedelta(days=1)
    assert body["mode"] == "archive"  # no live data loaded yet


def test_irradiance_forecast_with_custom_history(client):
    r = client.post(
        "/forecast/irradiance",
        json={"city": CITY, "kwp": 3, "history": custom_history(client.clean)},
    )
    assert r.status_code == 200, r.text
    assert 0 <= r.json()["irradiance_kwh_m2"] <= 12


@pytest.fixture
def live_today(client):
    """Put live data ending today in the running app (as a refresh would)."""
    from api import main, service
    from solarsense.live import LiveData, combine, today_in_pakistan

    today = today_in_pakistan()
    recent = client.clean.sort_values("date").groupby("city").tail(40).copy()
    # the fixture data is 2023-2024: move each city's last 40 days to end today
    recent["date"] = recent["date"] + (today - recent.groupby("city")["date"].transform("max"))
    cities = service.load_city_table()
    cities = cities[cities["city"].isin(recent["city"].unique())]
    history = combine(cities, today, nasa=recent)
    main.state["live"] = LiveData(history, today, today - pd.Timedelta(days=5), datetime.now())
    yield today
    main.state.pop("live", None)


def test_live_forecast_is_for_the_real_tomorrow(client, live_today):
    for path in ("/forecast/irradiance", "/forecast/low-sun"):
        r = client.post(path, json={"city": CITY, "kwp": 5})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["mode"] == "live"
        assert pd.Timestamp(body["forecast_date"]) == live_today + pd.Timedelta(days=1)
        assert pd.Timestamp(body["data_until"]) == live_today
        assert pd.Timestamp(body["nasa_until"]) == live_today - pd.Timedelta(days=5)
    assert client.get("/health").json()["live"]["as_of"] == str(live_today.date())


def test_city_without_live_data_falls_back_to_archive(client, live_today):
    from api import main

    live = main.state["live"]
    # drop Quetta's latest days, as if both sources had failed for it
    main.state["live"] = type(live)(
        live.history[~((live.history["city"] == "Quetta") & (live.history["date"] == live.as_of))],
        live.as_of,
        live.nasa_until,
        live.refreshed_at,
    )
    r = client.post("/forecast/irradiance", json={"city": "Quetta"})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "archive"


def test_custom_history_uses_the_evaluated_model(client, live_today):
    r = client.post(
        "/forecast/irradiance",
        json={"city": CITY, "kwp": 3, "history": custom_history(client.clean)},
    )
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "custom"


def test_low_sun_forecast(client):
    r = client.post("/forecast/low-sun", json={"city": "Quetta"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["probability"] <= 1
    assert body["warning"] in {"yes", "no"}
    assert body["low_sun"] == (body["warning"] == "yes")


@pytest.mark.parametrize(
    "payload",
    [
        {"city": "Atlantis"},  # unknown city
        {"kwp": 5},  # city missing
        {"city": CITY, "kwp": -1},  # negative system size
        {"city": CITY, "kwp": "five"},  # wrong type
    ],
)
def test_forecast_rejects_bad_input(client, payload):
    assert client.post("/forecast/irradiance", json=payload).status_code == 422
    assert client.post("/forecast/low-sun", json=payload).status_code == 422


def test_forecast_rejects_bad_history(client):
    good = custom_history(client.clean)

    too_short = good[:10]
    assert (
        client.post("/forecast/irradiance", json={"city": CITY, "history": too_short}).status_code
        == 422
    )

    with_gap = good[:15] + good[16:]
    r = client.post("/forecast/irradiance", json={"city": CITY, "history": with_gap})
    assert r.status_code == 422 and "consecutive" in r.text

    impossible = [dict(day) for day in good]
    impossible[0]["humidity"] = 150
    assert (
        client.post("/forecast/irradiance", json={"city": CITY, "history": impossible}).status_code
        == 422
    )


# --- zones ---------------------------------------------------------------------------


def test_zones(client):
    r = client.get("/zones")
    assert r.status_code == 200
    cities = {z["city"] for z in r.json()}
    assert {"Lahore", "Quetta"} <= cities

    r = client.get("/zones/quetta")
    assert r.status_code == 200
    body = r.json()
    assert body["city"] == "Quetta" and body["zone"]
    assert 0 < body["mean_ghi"] <= 12

    assert client.get("/zones/Atlantis").status_code == 404


# --- sizing ---------------------------------------------------------------------------


# The smoke clustering model only knows the two fixture cities, so sizing tests
# use Lahore and Quetta; with the real model all 30 cities work.


def test_size_system(client):
    from solarsense.sizing import ROOF_M2_PER_KWP

    r = client.post(
        "/size-system",
        json={"city": "Lahore", "monthly_kwh": 450, "roof_m2": 40, "needs_backup": False},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 < body["kwp"] <= 40 / ROOF_M2_PER_KWP  # never more than the roof can hold
    assert body["panels"] >= 1
    assert body["expected_monthly_kwh"] > 0


@pytest.mark.parametrize(
    "payload",
    [
        {"city": "Lahore", "monthly_kwh": 0, "roof_m2": 40},
        {"city": "Lahore", "monthly_kwh": 450, "roof_m2": -5},
        {"city": "Atlantis", "monthly_kwh": 450, "roof_m2": 40},
        {"city": "Lahore", "roof_m2": 40},
    ],
)
def test_size_system_rejects_bad_input(client, payload):
    assert client.post("/size-system", json=payload).status_code == 422


def _upload(client, csv_text: str, **form):
    data = {"city": "Quetta", "roof_m2": "60", **form}
    files = {"file": ("bills.csv", io.BytesIO(csv_text.encode()), "text/csv")}
    return client.post("/size-system/upload", data=data, files=files)


def test_size_from_uploaded_bills(client):
    bills = "month,kwh\n" + "\n".join(f"{m},{300 + 20 * m}" for m in range(1, 13))
    r = _upload(client, bills, needs_backup="true")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["bills_read"] == 12
    assert body["monthly_kwh_used"] == pytest.approx(sum(300 + 20 * m for m in range(1, 13)) / 12)
    assert body["battery_recommended"] is True  # backup was requested


@pytest.mark.parametrize(
    "csv_text",
    ["", "month,kwh\n1,300\n2,-50\n", "hello world\n", "a,b\n1,2\n"],
)
def test_upload_rejects_bad_files(client, csv_text):
    assert _upload(client, csv_text).status_code == 422


# --- bill CSVs as people really export them -------------------------------------

BOM = "\ufeff"  # Excel's "CSV UTF-8" starts the file with this


@pytest.mark.parametrize(
    ("csv_text", "expected"),
    [
        ('Month,Units\nMay,610\nJun,"1,250"\nJul,"1,180"\nAug,690\n', [610, 1250, 1180, 690]),
        ("Month,Units\nJan,180 kWh\nFeb,210 units\nMar,320\n", [180, 210, 320]),
        ("Billing Month,Units Consumed,Amount (Rs)\nJan,180,9500\nFeb,210,11200\n", [180, 210]),
        ("Month,Units (kWh)\nJan,180\nFeb,210\n", [180, 210]),
        (BOM + "Month,Units,Amount (Rs)\nJan,180,9500\nFeb,210,11200\n", [180, 210]),
        ("Month;Units\nJan;180\nFeb;210\n", [180, 210]),
        ("Month,kWh\nJan,180\n\nFeb,210\n,\n", [180, 210]),  # blank rows skipped
        ("units\n450.5\n", [450.5]),
    ],
)
def test_read_bills_formats(csv_text, expected):
    from api.service import read_bills

    assert read_bills(csv_text.encode()) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("csv_text", "message"),
    [
        ("Month,Units\nJan,180\nFeb,about 200\nMar,320\n", "row 3: 'about 200'"),
        ('Month,Units\nJan,"1,5"\n', "row 2: '1,5'"),  # not a thousands comma
        ("Month,Units\nJan,180\nFeb,-50\n", "positive"),
        ("Month,Amount (Rs)\nJan,9500\nFeb,11200\n", "found columns: ['Month', 'Amount (Rs)']"),
    ],
)
def test_read_bills_never_drops_a_month_silently(csv_text, message):
    from api.service import read_bills

    with pytest.raises(ValueError, match=re.escape(message)):
        read_bills(csv_text.encode())


def test_upload_with_thousands_commas_sizes_from_every_month(client):
    r = _upload(client, 'Month,Units\nMay,610\nJun,"1,250"\nJul,"1,180"\nAug,690\n')
    assert r.status_code == 200, r.text
    assert r.json()["bills_read"] == 4
    assert r.json()["monthly_kwh_used"] == pytest.approx(932.5)


def test_upload_names_the_bad_row(client):
    r = _upload(client, "Month,Units\nJan,180\nFeb,n/a\n")
    assert r.status_code == 422
    assert "row 3" in r.text
