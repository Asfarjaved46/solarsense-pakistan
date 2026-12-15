"""Stage 8 (Member C): turn household inputs and city climate stats into system sizing.

Rules-based sizing (not a learned model):
  1. Required kWp = (monthly_kwh / 30) / (city_mean_ghi * 0.78), via Member B's
     `solarsense.energy.kwp_for_daily_kwh`.
  2. Cap kWp by available roof area at ~6 m^2 per kWp.
  3. Whole 550 Wp (0.55 kWp) panels: round UP to meet demand, but never more
     than the roof holds. The reported kWp and expected output are those of
     the panels actually recommended, so the numbers always add up.
  4. Recommend a battery if the household requires backup OR lives in a city
     whose low-sun share meets/exceeds LOW_SUN_BATTERY_THRESHOLD, sized to
     cover evening consumption (40% of daily load at 80% usable DoD).

Interface handed to Member D's API:
    size_system(monthly_kwh, city, roof_m2, needs_backup) -> dict
"""

from __future__ import annotations

import math

from solarsense.energy import PERFORMANCE_RATIO, irradiance_to_kwh, kwp_for_daily_kwh
from solarsense.train_clustering import load_city_stats

ROOF_M2_PER_KWP = 6.0
PANEL_KWP = 0.55  # 550 Wp rooftop module
DAYS_PER_MONTH = 30.0
EVENING_LOAD_SHARE = 0.40  # ~40% of residential use occurs after sunset
BATTERY_DOD = 0.80  # usable depth of discharge for LiFePO4 storage

# Calibrated from the 30-city NASA POWER low-sun share distribution (range 2.7% to
# 20.5%, median 6.4%): 10% flags the top third (monsoon foothills & mountains).
LOW_SUN_BATTERY_THRESHOLD = 0.10


def _lookup_city(city: str, city_stats: dict[str, dict] | None = None) -> dict:
    stats = city_stats if city_stats is not None else load_city_stats()
    lookup = {k.lower(): v for k, v in stats.items()}
    key = city.strip().lower()
    if key not in lookup:
        raise ValueError(f"Unknown city '{city}'. Known cities: {sorted(stats)}")
    return lookup[key]


def size_system(
    monthly_kwh: float,
    city: str,
    roof_m2: float,
    needs_backup: bool = False,
    *,
    city_stats: dict[str, dict] | None = None,
    low_sun_threshold: float = LOW_SUN_BATTERY_THRESHOLD,
) -> dict:
    """Recommend PV system size (kWp), panel count, expected generation, and battery advice."""
    if monthly_kwh <= 0:
        raise ValueError("monthly_kwh must be positive")
    if roof_m2 <= 0:
        raise ValueError("roof_m2 must be positive")

    info = _lookup_city(city, city_stats)
    ghi = float(info["mean_ghi"])
    low_sun_share = float(info["low_sun_share"])

    daily_kwh = float(monthly_kwh) / DAYS_PER_MONTH
    uncapped_kwp = float(kwp_for_daily_kwh(daily_kwh, ghi, performance_ratio=PERFORMANCE_RATIO))
    max_roof_kwp = float(roof_m2) / ROOF_M2_PER_KWP

    # Whole panels only. The small epsilon stops float noise (e.g. 5.0000001)
    # from adding or removing a panel.
    panels_needed = math.ceil(uncapped_kwp / PANEL_KWP - 1e-9)
    panels_that_fit = math.floor(max_roof_kwp / PANEL_KWP + 1e-9)
    roof_capped = panels_needed > panels_that_fit
    panels = max(1, min(panels_needed, panels_that_fit))
    kwp = panels * PANEL_KWP

    expected_monthly_kwh = float(
        irradiance_to_kwh(ghi, kwp, performance_ratio=PERFORMANCE_RATIO) * DAYS_PER_MONTH
    )

    high_low_sun = low_sun_share >= low_sun_threshold
    battery_recommended = bool(needs_backup or high_low_sun)
    if needs_backup and high_low_sun:
        battery_reason = "backup requested and high local low-sun share"
    elif needs_backup:
        battery_reason = "backup requested by household"
    elif high_low_sun:
        battery_reason = (
            f"city low-sun share ({low_sun_share:.1%}) >= {low_sun_threshold:.0%} threshold"
        )
    else:
        battery_reason = "low-sun share is moderate; grid/net-metering suffices without backup"

    battery_kwh = (
        round((daily_kwh * EVENING_LOAD_SHARE) / BATTERY_DOD, 1) if battery_recommended else 0.0
    )

    return {
        "city": str(info.get("city", city)),
        "zone": str(info["zone"]),
        "kwp": round(kwp, 2),
        "uncapped_kwp": round(uncapped_kwp, 2),
        "roof_capped": bool(roof_capped),
        "panels": int(panels),
        "panel_wp": int(round(PANEL_KWP * 1000)),
        "expected_monthly_kwh": round(expected_monthly_kwh, 1),
        "battery_recommended": battery_recommended,
        "battery_kwh": battery_kwh,
        "battery_reason": battery_reason,
        "city_mean_ghi": round(ghi, 3),
        "city_low_sun_share": round(low_sun_share, 4),
    }
