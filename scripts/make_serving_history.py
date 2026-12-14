"""Write the latest days of clean data per city for the API (Member D).

The API forecasts "tomorrow" from the last 30 days of weather. Bundling the
latest 60 days for every city means a request can be just {"city": "Lahore"}.
Run after validation (CI does this before building the image):

    python scripts/make_serving_history.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from solarsense.config import CLEAN_FILE, DATA_DIR

OUT_FILE = DATA_DIR / "serving" / "recent_history.csv"
DAYS = 60


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, default=CLEAN_FILE)
    parser.add_argument("--out", type=Path, default=OUT_FILE)
    parser.add_argument("--days", type=int, default=DAYS)
    args = parser.parse_args(argv)

    clean = pd.read_parquet(args.clean)
    recent = clean.sort_values(["city", "date"]).groupby("city").tail(args.days)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    recent.to_csv(args.out, index=False, float_format="%.4f")
    print(
        f"{recent['city'].nunique()} cities x {args.days} days "
        f"(to {recent['date'].max():%Y-%m-%d}) -> {args.out}"
    )


if __name__ == "__main__":
    main()
