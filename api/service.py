"""The work behind each endpoint, kept free of FastAPI so it is easy to test.

Members B and C provide the models and helpers; this module only joins them:
history -> B's features_for_prediction -> B's regression / C's classifier,
plus C's zones and sizing.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import pandas as pd

from solarsense.config import CITIES_CSV, DATA_DIR, POWER_PARAMETERS
from solarsense.energy import irradiance_to_kwh
from solarsense.features import HISTORY_DAYS, features_for_prediction

# Latest 60 days per city from the clean NASA data, so a request can be just
# {"city": "Lahore"}. Rebuilt by scripts/make_serving_history.py after training.
HISTORY_FILE = Path(
    os.environ.get("SOLARSENSE_HISTORY_FILE", DATA_DIR / "serving" / "recent_history.csv")
)

# JSON field names in requests -> NASA POWER column names used by the models.
WEATHER_FIELDS = {
    "irradiance": "ALLSKY_SFC_SW_DWN",
    "clear_sky_irradiance": "CLRSKY_SFC_SW_DWN",
    "clearness_index": "ALLSKY_KT",
    "temperature": "T2M",
    "temperature_max": "T2M_MAX",
    "humidity": "RH2M",
    "precipitation": "PRECTOTCORR",
    "wind_speed": "WS10M",
    "pressure": "PS",
    "cloud_amount": "CLOUD_AMT",
}
assert sorted(WEATHER_FIELDS.values()) == sorted(POWER_PARAMETERS)

BILL_COLUMNS = ("kwh", "units", "monthly_kwh", "consumption")
MAX_BILLS = 24

_cities = pd.read_csv(CITIES_CSV)
CITIES: dict[str, dict] = {row["city"].lower(): row for row in _cities.to_dict("records")}


def normalise_city(name: str) -> str:
    """'  lahore ' -> 'Lahore'. ValueError for a city SolarSense does not cover."""
    key = name.strip().lower()
    if key not in CITIES:
        raise ValueError(f"unknown city '{name}'; choose one of: {', '.join(city_names())}")
    return CITIES[key]["city"]


def city_names() -> list[str]:
    return sorted(row["city"] for row in CITIES.values())


def load_recent_history(path: Path | str = HISTORY_FILE) -> pd.DataFrame:
    history = pd.read_csv(path, parse_dates=["date"])
    missing = set(POWER_PARAMETERS) - set(history.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    return history


def history_for(city: str, stored: pd.DataFrame, custom: list | None = None) -> pd.DataFrame:
    """The daily table the features need: the caller's own days, or the stored ones."""
    info = CITIES[city.lower()]
    if custom:
        rows = [
            {WEATHER_FIELDS.get(k, k): v for k, v in day.model_dump().items()} for day in custom
        ]
        frame = pd.DataFrame(rows)
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.sort_values("date").reset_index(drop=True)
        gaps = frame["date"].diff().dropna()
        if (gaps != pd.Timedelta(days=1)).any():
            raise ValueError("history must be consecutive days with no gaps or repeats")
    else:
        frame = stored[stored["city"] == city].sort_values("date").tail(HISTORY_DAYS + 5)
        if len(frame) < HISTORY_DAYS:
            raise ValueError(f"no stored history for {city}")
    frame = frame.assign(
        city=city,
        province=info["province"],
        latitude=float(info["latitude"]),
        longitude=float(info["longitude"]),
    )
    return frame


def feature_row(history: pd.DataFrame) -> pd.DataFrame:
    row = features_for_prediction(history)
    if row.empty:
        raise ValueError(f"need at least {HISTORY_DAYS} consecutive days of history")
    return row


def forecast_irradiance(model, history: pd.DataFrame, kwp: float) -> dict:
    row = feature_row(history)
    irradiance = max(0.0, float(model.predict(row)[0]))  # sunlight cannot be negative
    return {
        "city": str(row["city"].iloc[0]),
        "forecast_date": pd.Timestamp(row["target_date"].iloc[0]).date(),
        "data_until": pd.Timestamp(history["date"].max()).date(),
        "irradiance_kwh_m2": round(irradiance, 3),
        "kwp": kwp,
        "expected_kwh": round(float(irradiance_to_kwh(irradiance, kwp)), 2),
    }


def forecast_low_sun(model, history: pd.DataFrame) -> dict:
    from solarsense.train_classifier import predict_low_sun

    result = predict_low_sun(feature_row(history), model=model)
    result["forecast_date"] = pd.Timestamp(result["target_date"]).date()
    result["data_until"] = pd.Timestamp(history["date"].max()).date()
    return result


def all_zones(zone_model) -> list[dict]:
    from solarsense.train_clustering import get_zone

    cities = sorted(zone_model.city_table["city"])
    return [get_zone(city, model=zone_model) for city in cities]


def read_bills(content: bytes) -> list[float]:
    """Monthly electricity use from an uploaded CSV of bills.

    Accepts a column named kwh / units / monthly_kwh / consumption, or a file
    with a single numeric column. 1-24 rows, every value positive.
    """
    if not content.strip():
        raise ValueError("the uploaded file is empty")
    try:
        table = pd.read_csv(io.BytesIO(content))
    except Exception as exc:  # pandas raises several parser error types
        raise ValueError(f"could not read the file as CSV: {exc}") from None
    columns = {c.strip().lower(): c for c in table.columns}
    column = next((columns[c] for c in BILL_COLUMNS if c in columns), None)
    if column is None:
        numeric = table.select_dtypes("number").columns
        if len(numeric) != 1:
            raise ValueError(f"add a column named one of {list(BILL_COLUMNS)}")
        column = numeric[0]
    values = pd.to_numeric(table[column], errors="coerce").dropna()
    if not 1 <= len(values) <= MAX_BILLS:
        raise ValueError(f"expected 1-{MAX_BILLS} monthly bills, found {len(values)}")
    if (values <= 0).any():
        raise ValueError("every monthly bill must be a positive number of kWh")
    return [float(v) for v in values]
