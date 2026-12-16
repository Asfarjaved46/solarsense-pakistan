"""Recent weather for a forecast of the real tomorrow (Member B).

NASA POWER is the project's source, but it publishes late: irradiance about
5 days behind today, temperature about 3 days, cloud amount about 11 weeks.
To forecast the real tomorrow, the API fills NASA's missing recent days from
Open-Meteo (free, no key, one request for all 30 cities), then runs the live
models (train_live.py), which use only irradiance, clearness index and
temperature.

Rules:
- a NASA value always wins; Open-Meteo only fills days NASA has not published;
- Open-Meteo is corrected towards NASA for each city on the days both have
  (irradiance by a ratio, temperature by an offset), so the filled days look
  like the data the model was trained on;
- the clearness index of a filled day is derived the same way validate.py
  derives it before 2001 (irradiance / top-of-atmosphere irradiance);
- today's Open-Meteo value is its estimate for the whole of today (observed
  hours plus forecast), so a forecast is always for the real tomorrow in
  Pakistan time.

    python -m solarsense.live          # print where each city's data comes from
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from solarsense.config import FILL_VALUE, POWER_PARAMETERS
from solarsense.features import HISTORY_DAYS
from solarsense.validate import extraterrestrial_radiation

log = logging.getLogger(__name__)

PAKISTAN = timezone(timedelta(hours=5), "PKT")  # no daylight saving since 2009
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_DAILY = {
    # Open-Meteo daily variable -> NASA POWER column (and unit conversion)
    "shortwave_radiation_sum": "ALLSKY_SFC_SW_DWN",  # MJ/m^2 -> kWh/m^2 (/3.6)
    "temperature_2m_mean": "T2M",
    "temperature_2m_max": "T2M_MAX",
}
MJ_PER_KWH = 3.6
LIVE_DAYS = HISTORY_DAYS + 10  # history kept per city; the features need 30
NASA_LOOKBACK_DAYS = 120  # NASA days fetched: enough overlap to calibrate on
MIN_OVERLAP_DAYS = 14  # fewer days in common -> no correction for that city
RATIO_LIMITS = (0.8, 1.25)  # a correction outside this range means bad data
OFFSET_LIMIT = 20.0  # degrees C; NASA grid cells in the mountains sit far higher than the town
REQUEST_TIMEOUT = 60
LIVE_INPUTS = ["ALLSKY_SFC_SW_DWN", "ALLSKY_KT", "T2M"]  # what the live models read


def today_in_pakistan(now: datetime | None = None) -> pd.Timestamp:
    now = now or datetime.now(PAKISTAN)
    return pd.Timestamp(now.astimezone(PAKISTAN).date())


# --- downloads -------------------------------------------------------------------


def fetch_open_meteo(
    cities: pd.DataFrame,
    past_days: int = 92,
    *,
    url: str = OPEN_METEO_URL,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Daily irradiance and temperature for every city, up to and including today.

    One request for all cities. Returns columns date, city, ALLSKY_SFC_SW_DWN
    (kWh/m^2/day), T2M, T2M_MAX.
    """
    params = {
        "latitude": ",".join(f"{v:.4f}" for v in cities["latitude"]),
        "longitude": ",".join(f"{v:.4f}" for v in cities["longitude"]),
        "daily": ",".join(OPEN_METEO_DAILY),
        "past_days": past_days,
        "forecast_days": 1,
        "timezone": "Asia/Karachi",
    }
    http = session or requests
    response = http.get(url, params=params, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict):  # a single location comes back as one object
        payload = [payload]
    if len(payload) != len(cities):
        raise ValueError(f"Open-Meteo returned {len(payload)} locations for {len(cities)} cities")

    frames = []
    for city, item in zip(cities["city"], payload, strict=True):
        daily = item["daily"]
        frame = pd.DataFrame({"date": pd.to_datetime(daily["time"])})
        for name, column in OPEN_METEO_DAILY.items():
            frame[column] = pd.to_numeric(pd.Series(daily[name]), errors="coerce")
        frame["ALLSKY_SFC_SW_DWN"] = frame["ALLSKY_SFC_SW_DWN"] / MJ_PER_KWH
        frame["city"] = city
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def fetch_nasa_recent(
    cities: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    session: requests.Session | None = None,
    workers: int = 8,
) -> pd.DataFrame:
    """NASA POWER for every city between start and end, -999 turned into NaN.

    A city whose download fails is skipped (logged), so one bad request does
    not stop the others.
    """
    from solarsense.ingest import fetch_city

    session = session or requests.Session()

    def one(row) -> pd.DataFrame | None:
        try:
            return fetch_city(
                row.city,
                row.latitude,
                row.longitude,
                row.province,
                start=start.strftime("%Y%m%d"),
                end=end.strftime("%Y%m%d"),
                session=session,
            )
        except (requests.RequestException, ValueError) as exc:
            log.warning("NASA POWER recent data for %s failed: %s", row.city, exc)
            return None

    with ThreadPoolExecutor(workers) as pool:
        frames = [f for f in pool.map(one, cities.itertuples(index=False)) if f is not None]
    if not frames:
        return pd.DataFrame(columns=["date", "city", *POWER_PARAMETERS])
    nasa = pd.concat(frames, ignore_index=True)
    nasa[POWER_PARAMETERS] = nasa[POWER_PARAMETERS].replace(FILL_VALUE, np.nan)
    return nasa


# --- combining -------------------------------------------------------------------


@dataclass
class Calibration:
    """Per-city correction that maps Open-Meteo onto NASA's scale."""

    irradiance_ratio: float = 1.0
    temperature_offset: float = 0.0
    overlap_days: int = 0


def calibrate(nasa: pd.DataFrame, open_meteo: pd.DataFrame) -> dict[str, Calibration]:
    """Fit one Calibration per city on the days both sources have."""
    both = nasa[["city", "date", "ALLSKY_SFC_SW_DWN", "T2M"]].merge(
        open_meteo[["city", "date", "ALLSKY_SFC_SW_DWN", "T2M"]],
        on=["city", "date"],
        suffixes=("_nasa", "_om"),
    )
    out: dict[str, Calibration] = {}
    for city, g in both.groupby("city"):
        sun = g.dropna(subset=["ALLSKY_SFC_SW_DWN_nasa", "ALLSKY_SFC_SW_DWN_om"])
        temp = g.dropna(subset=["T2M_nasa", "T2M_om"])
        cal = Calibration(overlap_days=len(sun))
        if len(sun) >= MIN_OVERLAP_DAYS and sun["ALLSKY_SFC_SW_DWN_om"].sum() > 0:
            ratio = sun["ALLSKY_SFC_SW_DWN_nasa"].sum() / sun["ALLSKY_SFC_SW_DWN_om"].sum()
            cal.irradiance_ratio = float(np.clip(ratio, *RATIO_LIMITS))
        if len(temp) >= MIN_OVERLAP_DAYS:
            offset = (temp["T2M_nasa"] - temp["T2M_om"]).mean()
            cal.temperature_offset = float(np.clip(offset, -OFFSET_LIMIT, OFFSET_LIMIT))
        out[str(city)] = cal
    return out


def _clearness(irradiance: pd.Series, latitude: float, dates: pd.Series) -> pd.Series:
    toa = extraterrestrial_radiation(np.full(len(dates), latitude), dates.dt.dayofyear.to_numpy())
    return (irradiance / toa).clip(0, 1)


def combine(
    cities: pd.DataFrame,
    today: pd.Timestamp,
    *,
    stored: pd.DataFrame | None = None,
    nasa: pd.DataFrame | None = None,
    open_meteo: pd.DataFrame | None = None,
    calibration: dict[str, Calibration] | None = None,
    days: int = LIVE_DAYS,
) -> pd.DataFrame:
    """Daily history per city ending today: NASA first, then corrected Open-Meteo.

    Returns the clean-data columns plus `source` ("nasa" or "open-meteo") for
    the irradiance of each day. Columns the live models do not read (cloud,
    humidity, ...) are NASA's where available, otherwise left empty.
    """
    calibration = calibration or {}
    dates = pd.date_range(today - pd.Timedelta(days=days - 1), today, freq="D")
    frames = []
    for row in cities.itertuples(index=False):
        frame = pd.DataFrame({"date": dates})
        frame[POWER_PARAMETERS] = np.nan
        frame["source"] = pd.Series([None] * len(frame), dtype="object")
        # oldest to newest priority: the bundled clean data, then fresh NASA
        for src in (stored, nasa):
            if src is None or src.empty:
                continue
            part = src[src["city"] == row.city].set_index("date")[POWER_PARAMETERS]
            part = part.reindex(dates)
            have = part["ALLSKY_SFC_SW_DWN"].notna().to_numpy()
            frame.loc[have, "source"] = "nasa"
            for col in POWER_PARAMETERS:
                values = part[col].to_numpy()
                ok = ~np.isnan(values)
                frame.loc[ok, col] = values[ok]
        if open_meteo is not None and not open_meteo.empty:
            cal = calibration.get(row.city, Calibration())
            om = open_meteo[open_meteo["city"] == row.city].set_index("date").reindex(dates)
            gap = (
                frame["ALLSKY_SFC_SW_DWN"].isna().to_numpy()
                & om["ALLSKY_SFC_SW_DWN"].notna().to_numpy()
            )
            frame.loc[gap, "ALLSKY_SFC_SW_DWN"] = (
                om["ALLSKY_SFC_SW_DWN"].to_numpy()[gap] * cal.irradiance_ratio
            )
            frame.loc[gap, "source"] = "open-meteo"
            for col in ("T2M", "T2M_MAX"):
                t_gap = frame[col].isna().to_numpy() & om[col].notna().to_numpy()
                frame.loc[t_gap, col] = om[col].to_numpy()[t_gap] + cal.temperature_offset
        # NASA leaves the clearness index empty on recent days: derive it
        kt_gap = frame["ALLSKY_KT"].isna() & frame["ALLSKY_SFC_SW_DWN"].notna()
        frame.loc[kt_gap, "ALLSKY_KT"] = _clearness(
            frame.loc[kt_gap, "ALLSKY_SFC_SW_DWN"], float(row.latitude), frame.loc[kt_gap, "date"]
        )
        frame["city"] = row.city
        frame["province"] = row.province
        frame["latitude"] = float(row.latitude)
        frame["longitude"] = float(row.longitude)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


@dataclass
class LiveData:
    """What one refresh produced, for the API and /health."""

    history: pd.DataFrame
    as_of: pd.Timestamp  # "today" in Pakistan when the data was built
    nasa_until: pd.Timestamp | None  # last day NASA irradiance exists (any city)
    refreshed_at: datetime
    calibration: dict[str, Calibration] = field(default_factory=dict)

    def complete_cities(self, columns: Iterable[str] = LIVE_INPUTS) -> list[str]:
        """Cities with every live input on each of the last HISTORY_DAYS days, up to today."""
        cols = list(columns)
        h = self.history
        recent = h[
            (h["date"] > self.as_of - pd.Timedelta(days=HISTORY_DAYS)) & (h["date"] <= self.as_of)
        ]
        recent = recent.dropna(subset=cols)
        days = recent.groupby("city")["date"].nunique()
        return sorted(days[days == HISTORY_DAYS].index)

    def summary(self) -> dict:
        h = self.history
        latest = h[h["date"] == self.as_of]
        return {
            "as_of": self.as_of.date().isoformat(),
            "nasa_until": None if self.nasa_until is None else self.nasa_until.date().isoformat(),
            "refreshed_at": self.refreshed_at.isoformat(timespec="seconds"),
            "cities_ready": len(self.complete_cities()),
            "open_meteo_days": int(
                (h["source"] == "open-meteo").sum() / max(h["city"].nunique(), 1)
            ),
            "today_source": latest["source"].mode().iat[0] if len(latest) else None,
        }


def refresh(
    cities: pd.DataFrame,
    stored: pd.DataFrame | None = None,
    *,
    today: pd.Timestamp | None = None,
    session: requests.Session | None = None,
) -> LiveData:
    """Download both sources and build the live history. Raises if Open-Meteo fails.

    A NASA failure is not fatal: Open-Meteo then fills every recent day,
    without the per-city correction.
    """
    today = today if today is not None else today_in_pakistan()
    session = session or requests.Session()
    open_meteo = fetch_open_meteo(cities, past_days=LIVE_DAYS + 50, session=session)
    nasa = fetch_nasa_recent(
        cities, today - pd.Timedelta(days=NASA_LOOKBACK_DAYS), today, session=session
    )
    calibration = calibrate(nasa, open_meteo) if not nasa.empty else {}
    history = combine(
        cities, today, stored=stored, nasa=nasa, open_meteo=open_meteo, calibration=calibration
    )
    have = nasa.dropna(subset=["ALLSKY_SFC_SW_DWN"]) if not nasa.empty else nasa
    nasa_until = pd.Timestamp(have["date"].max()) if len(have) else None
    return LiveData(history, today, nasa_until, datetime.now(PAKISTAN), calibration)


def main(argv: list[str] | None = None) -> int:
    from solarsense.ingest import load_cities

    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    data = refresh(load_cities())
    print(data.summary())
    for city, cal in sorted(data.calibration.items()):
        print(
            f"{city:14s} irradiance x{cal.irradiance_ratio:.3f}  "
            f"temperature {cal.temperature_offset:+.2f} C  ({cal.overlap_days} days in common)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
