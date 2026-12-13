"""Cut a small, real sample of the raw data for tests (Member A, task 4).

2 cities x 2 years, kept raw (including any -999 values), so CI and the
tests never call NASA. Run once after `python -m solarsense.ingest`:

    python scripts/make_fixtures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from solarsense.config import FIXTURES_DIR, RAW_DIR
from solarsense.ingest import city_slug

DEFAULT_CITIES = ["Lahore", "Quetta"]  # plains vs high plateau: different climates
DEFAULT_YEARS = (2023, 2024)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cities", default=",".join(DEFAULT_CITIES))
    parser.add_argument("--years", default=",".join(map(str, DEFAULT_YEARS)))
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=FIXTURES_DIR)
    args = parser.parse_args(argv)

    years = [int(y) for y in args.years.split(",")]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for city in args.cities.split(","):
        slug = city_slug(city)
        raw = pd.read_parquet(args.raw_dir / f"{slug}.parquet")
        sample = raw[pd.to_datetime(raw["date"]).dt.year.isin(years)]
        out = args.out_dir / f"{slug}.parquet"
        sample.to_parquet(out, index=False)
        print(f"{city}: {len(sample)} rows -> {out}")


if __name__ == "__main__":
    main()
