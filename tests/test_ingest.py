"""Ingestion tests. NASA is never called: a fake session returns a canned reply."""

from __future__ import annotations

import pandas as pd
import pytest

from solarsense.config import CITIES_CSV, POWER_PARAMETERS, RAW_COLUMNS
from solarsense.ingest import city_slug, fetch_city, ingest_city, load_cities

DATES = ["20240101", "20240102", "20240103"]


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, payload, status=200):
        self.response = FakeResponse(payload, status)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        return self.response


def nasa_payload(params=POWER_PARAMETERS):
    return {"properties": {"parameter": {p: {d: 1.0 for d in DATES} for p in params}}}


def test_fetch_city_returns_tidy_table():
    session = FakeSession(nasa_payload())
    df = fetch_city("Lahore", 31.55, 74.34, "Punjab", session=session)

    assert list(df.columns) == RAW_COLUMNS
    assert len(df) == len(DATES)
    assert df["date"].dtype.kind == "M"
    assert (df["city"] == "Lahore").all() and (df["province"] == "Punjab").all()
    sent = session.calls[0]
    assert sent["community"] == "RE" and sent["format"] == "JSON"
    assert sent["parameters"].split(",") == POWER_PARAMETERS


def test_fetch_city_rejects_incomplete_reply():
    session = FakeSession(nasa_payload(POWER_PARAMETERS[:-1]))
    with pytest.raises(ValueError, match="did not return"):
        fetch_city("Lahore", 31.55, 74.34, session=session)


def test_fetch_city_raises_on_http_error():
    import requests

    with pytest.raises(requests.HTTPError):
        fetch_city("Lahore", 31.55, 74.34, session=FakeSession({}, status=500))


def test_ingest_city_skips_cached_file(tmp_path):
    pytest.importorskip("pyarrow")
    row = pd.Series(
        {"city": "Dera Ghazi Khan", "province": "Punjab", "latitude": 30.05, "longitude": 70.63}
    )
    session = FakeSession(nasa_payload())

    path, downloaded = ingest_city(row, tmp_path, session=session)
    assert downloaded and path.name == "dera_ghazi_khan.parquet" and path.exists()

    _, downloaded_again = ingest_city(row, tmp_path, session=session)
    assert not downloaded_again
    assert len(session.calls) == 1  # second run hit the cache, not NASA


def test_city_slug():
    assert city_slug("Dera Ghazi Khan") == "dera_ghazi_khan"
    assert city_slug("  Mirpur (AJK) ") == "mirpur_ajk"


def test_city_list_covers_pakistan():
    cities = load_cities(CITIES_CSV)
    assert 25 <= len(cities) <= 30
    assert {
        "Sindh",
        "Punjab",
        "Khyber Pakhtunkhwa",
        "Balochistan",
        "Gilgit-Baltistan",
        "Azad Jammu and Kashmir",
        "Islamabad Capital Territory",
    } <= set(cities["province"])
    # every point sits inside Pakistan's rough bounding box
    assert cities["latitude"].between(23.5, 37.5).all()
    assert cities["longitude"].between(60.5, 77.5).all()
