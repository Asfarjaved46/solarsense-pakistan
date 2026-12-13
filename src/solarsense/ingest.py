"""Stage 2 (Member A): download daily NASA POWER data for every city.

One request per city to the POWER daily point endpoint. Each city is cached as
data/raw/<slug>.parquet, so a rerun (or a Prefect retry) only downloads the
cities that are still missing.

Raw files keep NASA's -999 "no data" marker on purpose: validate.py is the one
place that decides how missing values are handled, and it reports how many it
found.

Usage:
    python -m solarsense.ingest                 # all cities in data/cities.csv
    python -m solarsense.ingest --cities Lahore,Quetta
    python -m solarsense.ingest --force         # re-download everything
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import requests

from solarsense.config import (
    CITIES_CSV,
    COMMUNITY,
    END_DATE,
    POWER_PARAMETERS,
    POWER_URL,
    RAW_COLUMNS,
    RAW_DIR,
    REQUEST_TIMEOUT,
    START_DATE,
)

log = logging.getLogger(__name__)

CITY_COLUMNS = ["city", "province", "latitude", "longitude"]


def load_cities(path: Path | str = CITIES_CSV) -> pd.DataFrame:
    """Read the city list and check it has what ingestion needs."""
    cities = pd.read_csv(path)
    missing = set(CITY_COLUMNS) - set(cities.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if cities["city"].duplicated().any():
        dupes = cities.loc[cities["city"].duplicated(), "city"].tolist()
        raise ValueError(f"{path} lists these cities twice: {dupes}")
    return cities[CITY_COLUMNS]


def city_slug(name: str) -> str:
    """'Dera Ghazi Khan' -> 'dera_ghazi_khan' (safe file name)."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def fetch_city(
    city: str,
    latitude: float,
    longitude: float,
    province: str = "",
    *,
    start: str = START_DATE,
    end: str = END_DATE,
    url: str = POWER_URL,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Download one city's daily series and return it as a tidy table.

    Returns one row per date with the columns in config.RAW_COLUMNS.
    Raises requests.HTTPError on a bad response and ValueError if NASA's
    reply does not contain every requested parameter.
    """
    params = {
        "parameters": ",".join(POWER_PARAMETERS),
        "community": COMMUNITY,
        "latitude": latitude,
        "longitude": longitude,
        "start": start,
        "end": end,
        "format": "JSON",
    }
    http = session or requests
    response = http.get(url, params=params, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    payload = response.json()

    try:
        series = payload["properties"]["parameter"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unexpected NASA POWER response for {city}") from exc

    missing = set(POWER_PARAMETERS) - set(series)
    if missing:
        raise ValueError(f"NASA POWER did not return {sorted(missing)} for {city}")

    df = pd.DataFrame({p: series[p] for p in POWER_PARAMETERS})
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.rename_axis("date").reset_index()
    df[POWER_PARAMETERS] = df[POWER_PARAMETERS].astype("float64")
    df["city"] = city
    df["province"] = province
    df["latitude"] = float(latitude)
    df["longitude"] = float(longitude)
    return df[RAW_COLUMNS]


def ingest_city(
    row: pd.Series,
    raw_dir: Path = RAW_DIR,
    *,
    force: bool = False,
    url: str = POWER_URL,
    session: requests.Session | None = None,
) -> tuple[Path, bool]:
    """Fetch one city unless it is already cached. Returns (path, downloaded?)."""
    path = Path(raw_dir) / f"{city_slug(row['city'])}.parquet"
    if path.exists() and not force:
        log.info("skip %s (cached at %s)", row["city"], path)
        return path, False

    df = fetch_city(
        row["city"],
        row["latitude"],
        row["longitude"],
        row["province"],
        url=url,
        session=session,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)  # never leave a half-written file behind
    log.info("saved %s: %d days -> %s", row["city"], len(df), path)
    return path, True


def ingest_all(
    cities: pd.DataFrame | None = None,
    raw_dir: Path = RAW_DIR,
    *,
    force: bool = False,
    url: str = POWER_URL,
    pause_seconds: float = 1.0,
) -> list[Path]:
    """Fetch every city. Stops at the first failure so Prefect can retry;
    cities fetched before the failure stay cached, so the retry resumes."""
    cities = load_cities() if cities is None else cities
    paths: list[Path] = []
    with requests.Session() as session:
        for _, row in cities.iterrows():
            path, downloaded = ingest_city(row, raw_dir, force=force, url=url, session=session)
            paths.append(path)
            if downloaded and pause_seconds:
                time.sleep(pause_seconds)  # be polite to NASA's free service
    return paths


def _select(cities: pd.DataFrame, names: Iterable[str] | None) -> pd.DataFrame:
    if not names:
        return cities
    wanted = {n.strip().lower() for n in names}
    picked = cities[cities["city"].str.lower().isin(wanted)]
    unknown = wanted - set(picked["city"].str.lower())
    if unknown:
        raise SystemExit(f"Unknown cities: {sorted(unknown)}")
    return picked


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download NASA POWER data per city.")
    parser.add_argument("--cities", help="comma-separated subset, e.g. Lahore,Quetta")
    parser.add_argument("--force", action="store_true", help="re-download cached cities")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--url", default=POWER_URL, help="override endpoint (to test failures)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cities = _select(load_cities(), args.cities.split(",") if args.cities else None)
    paths = ingest_all(cities, args.raw_dir, force=args.force, url=args.url)
    print(f"{len(paths)} city files ready in {args.raw_dir}")


if __name__ == "__main__":
    main()
