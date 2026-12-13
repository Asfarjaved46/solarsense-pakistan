"""Irradiance -> electricity (Member B). Used by C's sizing and D's API.

A solar panel rated at 1 kWp makes 1 kW under standard test light
(1 kW/m^2). So 1 kWh/m^2 of sunlight in a day gives about 1 kWh per kWp,
less real-world losses (heat, dust, wiring, inverter). Those losses are folded
into one performance ratio; 0.78 is a typical value for rooftop systems in a
hot, dusty climate.

    kWh/day = irradiance (kWh/m^2/day) x kWp x 0.78
"""

from __future__ import annotations

import numpy as np

PERFORMANCE_RATIO = 0.78


def irradiance_to_kwh(irradiance, kwp, performance_ratio: float = PERFORMANCE_RATIO):
    """Daily generation in kWh for a system of `kwp` under `irradiance` kWh/m^2/day.

    Works on single numbers and on numpy arrays / pandas Series.
    """
    if np.any(np.asarray(kwp) < 0) or np.any(np.asarray(irradiance) < 0):
        raise ValueError("irradiance and kWp must not be negative")
    if not 0 < performance_ratio <= 1:
        raise ValueError("performance_ratio must be in (0, 1]")
    return irradiance * kwp * performance_ratio


def kwp_for_daily_kwh(daily_kwh, irradiance, performance_ratio: float = PERFORMANCE_RATIO):
    """Inverse of irradiance_to_kwh: system size needed to make `daily_kwh` a day."""
    if np.any(np.asarray(irradiance) <= 0):
        raise ValueError("irradiance must be positive")
    return daily_kwh / (irradiance * performance_ratio)
