"""System sizing tests: kWp maths, roof area capping, battery advice, validation."""

from __future__ import annotations

import math

import pytest

from solarsense.sizing import (
    BATTERY_DOD,
    EVENING_LOAD_SHARE,
    PANEL_KWP,
    ROOF_M2_PER_KWP,
    size_system,
)

MOCK_STATS = {
    "Multan": {
        "city": "Multan",
        "zone": "High sun, hot arid plains",
        "mean_ghi": 5.5,
        "low_sun_share": 0.08,
    },
    "Sialkot": {
        "city": "Sialkot",
        "zone": "Monsoon-influenced, higher variability",
        "mean_ghi": 4.5,
        "low_sun_share": 0.22,
    },
}


def test_sizing_maths_without_roof_cap():
    out = size_system(
        monthly_kwh=450,
        city="Multan",
        roof_m2=100,
        needs_backup=False,
        city_stats=MOCK_STATS,
        low_sun_threshold=0.15,
    )
    needed_kwp = (450 / 30.0) / (5.5 * 0.78)
    assert out["uncapped_kwp"] == pytest.approx(needed_kwp, abs=0.01)
    assert out["roof_capped"] is False
    # whole panels, rounded up, and kWp is exactly what those panels give
    assert out["panels"] == math.ceil(needed_kwp / PANEL_KWP)
    assert out["kwp"] == pytest.approx(out["panels"] * PANEL_KWP, abs=0.005)
    assert out["kwp"] >= needed_kwp
    assert 450 <= out["expected_monthly_kwh"] <= 450 * (1 + PANEL_KWP / needed_kwp)
    assert out["battery_recommended"] is False
    assert out["battery_kwh"] == 0.0
    assert out["zone"] == "High sun, hot arid plains"


def test_sizing_caps_at_roof_area():
    out = size_system(
        monthly_kwh=1200,
        city="Multan",
        roof_m2=18.0,  # max 3.0 kWp at 6 m^2/kWp
        needs_backup=False,
        city_stats=MOCK_STATS,
        low_sun_threshold=0.15,
    )
    assert out["roof_capped"] is True
    assert out["panels"] == math.floor(18.0 / ROOF_M2_PER_KWP / PANEL_KWP)  # 5 panels fit
    assert out["kwp"] == pytest.approx(out["panels"] * PANEL_KWP, abs=0.005)
    assert out["uncapped_kwp"] > out["kwp"]
    assert out["panels"] * PANEL_KWP * ROOF_M2_PER_KWP <= 18.0 + 1e-6


def test_rounding_up_never_overfills_the_roof():
    # demand needs 5.6 panels, the roof holds exactly 5: use 5 and flag the cap
    needed_kwp = 5.6 * PANEL_KWP
    monthly = needed_kwp * 5.5 * 0.78 * 30
    out = size_system(
        monthly_kwh=monthly,
        city="Multan",
        roof_m2=5 * PANEL_KWP * ROOF_M2_PER_KWP,
        city_stats=MOCK_STATS,
    )
    assert out["panels"] == 5
    assert out["roof_capped"] is True


def test_battery_recommended_on_high_low_sun_or_backup():
    # High low-sun city recommends battery even when needs_backup=False
    sialkot = size_system(
        monthly_kwh=360,
        city="sialkot",  # also verifies case-insensitive lookup
        roof_m2=80,
        needs_backup=False,
        city_stats=MOCK_STATS,
        low_sun_threshold=0.15,
    )
    expected_battery = round(((360 / 30.0) * EVENING_LOAD_SHARE) / BATTERY_DOD, 1)
    assert sialkot["battery_recommended"] is True
    assert sialkot["battery_kwh"] == pytest.approx(expected_battery, abs=0.1)

    # Low low-sun city recommends battery if household explicitly needs backup
    multan_backup = size_system(
        monthly_kwh=360,
        city="Multan",
        roof_m2=80,
        needs_backup=True,
        city_stats=MOCK_STATS,
        low_sun_threshold=0.15,
    )
    assert multan_backup["battery_recommended"] is True
    assert multan_backup["battery_kwh"] == pytest.approx(expected_battery, abs=0.1)


@pytest.mark.parametrize(
    ("monthly_kwh", "city", "roof_m2"),
    [
        (0, "Multan", 50),
        (-100, "Multan", 50),
        (300, "Multan", 0),
        (300, "Multan", -10),
        (300, "UnknownCity", 50),
    ],
)
def test_sizing_rejects_invalid_inputs(monthly_kwh, city, roof_m2):
    with pytest.raises(ValueError):
        size_system(monthly_kwh, city, roof_m2, city_stats=MOCK_STATS)
