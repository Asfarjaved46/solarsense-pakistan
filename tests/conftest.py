"""Shared test helpers: a small synthetic table shaped exactly like NASA POWER raw data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from solarsense.config import FIXTURES_DIR, POWER_PARAMETERS, RAW_COLUMNS

TYPICAL = {
    "ALLSKY_SFC_SW_DWN": 5.0,
    "CLRSKY_SFC_SW_DWN": 6.5,
    "ALLSKY_KT": 0.6,
    "T2M": 25.0,
    "T2M_MAX": 32.0,
    "RH2M": 50.0,
    "PRECTOTCORR": 1.0,
    "WS10M": 3.0,
    "PS": 99.0,
    "CLOUD_AMT": 30.0,
}


def make_raw(city: str = "Testville", days: int = 200, start: str = "2023-01-01", seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    df = pd.DataFrame(
        {"date": dates, "city": city, "province": "Test", "latitude": 30.0, "longitude": 70.0}
    )
    for col in POWER_PARAMETERS:
        df[col] = TYPICAL[col] * (1 + rng.uniform(-0.03, 0.03, days))
    return df[RAW_COLUMNS]


@pytest.fixture
def raw():
    return make_raw()


def fixture_files():
    return sorted(FIXTURES_DIR.glob("*.parquet"))


requires_fixtures = pytest.mark.skipif(
    not fixture_files(),
    reason="no real fixtures yet: run `python -m solarsense.ingest` "
    "then `python scripts/make_fixtures.py`",
)
