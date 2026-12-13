"""Shared settings and the data contract every member relies on.

Change a column name or path here, not inside individual scripts, so the
features, models and API keep agreeing with each other.
"""

from __future__ import annotations

import os
from pathlib import Path

# --- Paths -----------------------------------------------------------------
# Repo root (src/solarsense/config.py -> parents[2]). Override the data folder
# with SOLARSENSE_DATA_DIR, e.g. inside Docker or CI.
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SOLARSENSE_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"
CLEAN_FILE = CLEAN_DIR / "clean.parquet"
CITIES_CSV = DATA_DIR / "cities.csv"
FIXTURES_DIR = ROOT / "tests" / "fixtures"
REPORTS_DIR = ROOT / "reports"

# --- NASA POWER request ----------------------------------------------------
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
COMMUNITY = "RE"  # renewable energy community: irradiance in kWh/m^2/day
START_DATE = "19840101"
END_DATE = "20251231"
REQUEST_TIMEOUT = 120  # seconds; 42 years of daily data is a big response
FILL_VALUE = -999.0  # NASA's marker for "no data"

# Order matters only for readability; every raw/clean table has these columns.
POWER_PARAMETERS = [
    "ALLSKY_SFC_SW_DWN",  # irradiance reaching the ground, kWh/m^2/day (the target)
    "CLRSKY_SFC_SW_DWN",  # irradiance on a cloud-free day, kWh/m^2/day
    "ALLSKY_KT",  # clearness index, 0-1 (all-sky / top-of-atmosphere)
    "T2M",  # mean air temperature at 2 m, deg C
    "T2M_MAX",  # max air temperature at 2 m, deg C
    "RH2M",  # relative humidity at 2 m, %
    "PRECTOTCORR",  # precipitation, mm/day
    "WS10M",  # wind speed at 10 m, m/s
    "PS",  # surface pressure, kPa
    "CLOUD_AMT",  # cloud amount, %
]

ID_COLUMNS = ["date", "city", "province", "latitude", "longitude"]
RAW_COLUMNS = ID_COLUMNS + POWER_PARAMETERS
TARGET_COLUMN = "ALLSKY_SFC_SW_DWN"
IRRADIANCE_COLUMNS = ["ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN"]

# --- Validation rules --------------------------------------------------------
MAX_GAP_DAYS = 3  # gaps up to this length are interpolated; longer ones dropped
MAX_MISSING_SHARE = 0.05  # fail if any parameter is missing more than 5% of days

# Physically sensible ranges (inclusive). Irradiance range is from the brief.
VALID_RANGES: dict[str, tuple[float, float]] = {
    "ALLSKY_SFC_SW_DWN": (0.0, 12.0),
    "CLRSKY_SFC_SW_DWN": (0.0, 12.0),
    "ALLSKY_KT": (0.0, 1.0),
    "T2M": (-50.0, 55.0),
    "T2M_MAX": (-45.0, 60.0),
    "RH2M": (0.0, 100.0),
    "PRECTOTCORR": (0.0, 1000.0),  # Pakistan's record day is ~620 mm (Islamabad, 2001)
    "WS10M": (0.0, 60.0),
    "PS": (40.0, 110.0),  # Skardu/Gilgit sit near 70-80 kPa
    "CLOUD_AMT": (0.0, 100.0),
}
