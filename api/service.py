"""The work behind each endpoint, kept free of FastAPI so it is easy to test.

Members B and C provide the models and helpers; this module only joins them:
history -> B's features_for_prediction -> B's regression / C's classifier,
plus C's zones and sizing.
"""

from __future__ import annotations

import csv
import io
import os
import re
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
# Words that mark a bill-usage column even inside a longer header, such as
# "Units Consumed" (LESCO, K-Electric) or "Units (kWh)". Checked after exact names.
BILL_WORDS = ("units", "unit", "kwh", "consumption", "consumed")
# Money columns on a bill: never read as kWh, even if they are the only numbers.
MONEY_WORDS = ("amount", "rs", "pkr", "rupees", "price", "cost", "payable", "tax")
MAX_BILLS = 24
# One bill value: plain digits or digits with thousands commas ("1,250"),
# an optional decimal part, an optional unit ("kWh", "units"). Sign kept so a
# negative value gets its own error instead of "could not read".
_BILL_VALUE = re.compile(
    r"(?P<num>[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:kwh|units?)?",
    re.IGNORECASE,
)

_cities = pd.read_csv(CITIES_CSV)
CITIES: dict[str, dict] = {row["city"].lower(): row for row in _cities.to_dict("records")}


def load_city_table() -> pd.DataFrame:
    """The 30 cities with province and coordinates (for the live refresh)."""
    return _cities[["city", "province", "latitude", "longitude"]].copy()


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


def live_history_for(city: str, live) -> pd.DataFrame:
    """The live history (NASA + corrected Open-Meteo, ending today) for one city."""
    frame = live.history[live.history["city"] == city].sort_values("date")
    frame = frame[frame["date"] <= live.as_of].tail(HISTORY_DAYS + 5)
    if len(frame) < HISTORY_DAYS:
        raise ValueError(f"no live history for {city}")
    return frame


def feature_row(history: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    row = features_for_prediction(history, columns=columns)
    if row.empty:
        raise ValueError(f"need at least {HISTORY_DAYS} consecutive days of history")
    return row


def forecast_irradiance(
    model, history: pd.DataFrame, kwp: float, columns: list[str] | None = None
) -> dict:
    """`columns`: the features the model reads (LIVE_FEATURE_COLUMNS for a live model)."""
    row = feature_row(history, columns)
    irradiance = max(0.0, float(model.predict(row)[0]))  # sunlight cannot be negative
    return {
        "city": str(row["city"].iloc[0]),
        "forecast_date": pd.Timestamp(row["target_date"].iloc[0]).date(),
        "data_until": pd.Timestamp(history["date"].max()).date(),
        "irradiance_kwh_m2": round(irradiance, 3),
        "kwp": kwp,
        "expected_kwh": round(float(irradiance_to_kwh(irradiance, kwp)), 2),
    }


def forecast_low_sun(model, history: pd.DataFrame, columns: list[str] | None = None) -> dict:
    from solarsense.train_classifier import predict_low_sun

    result = predict_low_sun(feature_row(history, columns), model=model)
    result["forecast_date"] = pd.Timestamp(result["target_date"]).date()
    result["data_until"] = pd.Timestamp(history["date"].max()).date()
    return result


def all_zones(zone_model) -> list[dict]:
    from solarsense.train_clustering import get_zone

    cities = sorted(zone_model.city_table["city"])
    return [get_zone(city, model=zone_model) for city in cities]


def parse_bill_value(text: str) -> float | None:
    """'1,250' -> 1250.0, '180 kWh' -> 180.0, '' -> None. Raises ValueError if unreadable."""
    text = str(text).strip()
    if not text:
        return None
    match = _BILL_VALUE.fullmatch(text)
    if match is None:
        raise ValueError(text)
    return float(match.group("num").replace(",", ""))


def _normalise_header(name: str) -> str:
    """'\ufeffUnits (kWh)' -> 'units kwh'"""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(name).lower()).split())


def _bill_column(table: pd.DataFrame) -> str:
    headers = {_normalise_header(c): c for c in table.columns}
    for name in BILL_COLUMNS:  # exact names first
        if name in headers:
            return headers[name]
    for header, original in headers.items():  # then headers containing a bill word
        if set(header.split()) & set(BILL_WORDS):
            return original
    numeric = []  # last resort: the only column that is entirely numbers
    for column in table.columns:
        if set(_normalise_header(column).split()) & set(MONEY_WORDS):
            continue
        cells = [c for c in table[column] if str(c).strip()]
        try:
            if cells and all(parse_bill_value(c) is not None for c in cells):
                numeric.append(column)
        except ValueError:
            continue
    if len(numeric) == 1:
        return numeric[0]
    raise ValueError(
        f"add a column named one of {list(BILL_COLUMNS)} "
        f"(found columns: {[str(c).strip() for c in table.columns]})"
    )


def read_bills(content: bytes) -> list[float]:
    """Monthly electricity use from an uploaded CSV of bills.

    Accepts a column named kwh / units / monthly_kwh / consumption, a header that
    contains one of those words ("Units Consumed", "Units (kWh)"), or a file with
    a single numeric column. Handles Excel's byte-order mark, ";" separators,
    thousands commas ("1,250") and units written after the number ("180 kWh").
    Blank cells are skipped; any other value that is not a number fails with the
    row it is on, so a month is never dropped silently. 1-24 bills, all positive.
    """
    if not content.strip():
        raise ValueError("the uploaded file is empty")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("latin-1")
    try:
        delimiter = csv.Sniffer().sniff(text[:2048], delimiters=",;\t").delimiter
    except csv.Error:
        delimiter = ","
    try:
        table = pd.read_csv(io.StringIO(text), sep=delimiter, dtype=str, keep_default_na=False)
    except Exception as exc:  # pandas raises several parser error types
        raise ValueError(f"could not read the file as CSV: {exc}") from None

    column = _bill_column(table)
    values, unreadable = [], []
    for row_number, cell in enumerate(table[column], start=2):  # row 1 is the header
        try:
            value = parse_bill_value(cell)
        except ValueError:
            unreadable.append(f"row {row_number}: '{str(cell).strip()}'")
            continue
        if value is not None:
            values.append(value)
    if unreadable:
        shown = ", ".join(unreadable[:3]) + (" ..." if len(unreadable) > 3 else "")
        raise ValueError(f"these bills are not numbers of kWh: {shown}")
    if not 1 <= len(values) <= MAX_BILLS:
        raise ValueError(f"expected 1-{MAX_BILLS} monthly bills, found {len(values)}")
    if any(v <= 0 for v in values):
        raise ValueError("every monthly bill must be a positive number of kWh")
    return values
