"""Request and response schemas for every endpoint (Member D).

Value ranges mirror the physical limits in solarsense.config.VALID_RANGES, so a
request with impossible weather is rejected with 422 before it reaches a model.
"""

from __future__ import annotations

import datetime as dt

from pydantic import BaseModel, ConfigDict, Field, field_validator

from api.service import HISTORY_DAYS, normalise_city

CityName = Field(..., description="One of the 30 SolarSense cities, e.g. 'Lahore'")


class _CityRequest(BaseModel):
    city: str = CityName

    @field_validator("city")
    @classmethod
    def known_city(cls, value: str) -> str:
        return normalise_city(value)  # raises ValueError -> 422 for unknown cities


class DailyWeather(BaseModel):
    """One day of weather for a city, in NASA POWER units."""

    model_config = ConfigDict(extra="forbid")

    date: dt.date
    irradiance: float = Field(..., ge=0, le=12, description="ALLSKY_SFC_SW_DWN, kWh/m²/day")
    clear_sky_irradiance: float = Field(..., ge=0, le=12, description="kWh/m²/day")
    clearness_index: float = Field(..., ge=0, le=1)
    temperature: float = Field(..., ge=-50, le=55, description="mean at 2 m, °C")
    temperature_max: float = Field(..., ge=-45, le=60, description="°C")
    humidity: float = Field(..., ge=0, le=100, description="%")
    precipitation: float = Field(..., ge=0, le=1000, description="mm/day")
    wind_speed: float = Field(..., ge=0, le=60, description="m/s at 10 m")
    pressure: float = Field(..., ge=40, le=110, description="kPa")
    cloud_amount: float = Field(..., ge=0, le=100, description="%")


class ForecastRequest(_CityRequest):
    """Forecast tomorrow for a city.

    Leave `history` out to use the latest NASA data bundled with the API, or send
    your own last 30+ consecutive days (oldest first).
    """

    model_config = ConfigDict(json_schema_extra={"examples": [{"city": "Lahore", "kwp": 5}]})

    kwp: float = Field(5.0, gt=0, le=1000, description="installed panel capacity, kWp")
    history: list[DailyWeather] | None = Field(
        None,
        min_length=HISTORY_DAYS,
        max_length=366,
        description=f"at least {HISTORY_DAYS} consecutive days, oldest first",
    )


class IrradianceForecast(BaseModel):
    city: str
    forecast_date: dt.date
    data_until: dt.date
    irradiance_kwh_m2: float = Field(..., ge=0, le=12)
    kwp: float
    expected_kwh: float = Field(..., ge=0)
    model_version: int | None


class LowSunForecast(BaseModel):
    city: str
    forecast_date: dt.date
    data_until: dt.date
    probability: float = Field(..., ge=0, le=1)
    low_sun: bool
    warning: str
    threshold: float
    model_version: int | None


class ZoneSummary(BaseModel):
    city: str
    province: str
    zone_id: int
    zone: str
    mean_ghi: float
    low_sun_share: float


class ZoneDetail(ZoneSummary):
    model_config = ConfigDict(extra="allow")  # monthly profile and other C fields


class SizeRequest(_CityRequest):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"city": "Multan", "monthly_kwh": 450, "roof_m2": 40, "needs_backup": False}
            ]
        }
    )

    monthly_kwh: float = Field(..., gt=0, le=20000, description="average monthly use, kWh (units)")
    roof_m2: float = Field(..., gt=0, le=10000, description="usable roof area, m²")
    needs_backup: bool = Field(False, description="does the household want battery backup?")


class SizeResponse(BaseModel):
    city: str
    zone: str
    kwp: float = Field(..., gt=0)
    uncapped_kwp: float
    roof_capped: bool
    panels: int = Field(..., ge=1)
    panel_wp: int
    expected_monthly_kwh: float
    battery_recommended: bool
    battery_kwh: float = Field(..., ge=0)
    battery_reason: str
    city_mean_ghi: float
    city_low_sun_share: float
    monthly_kwh_used: float | None = None
    bills_read: int | None = None


class Health(BaseModel):
    status: str
    models: dict[str, int | None]
    cities: int
    data_until: dt.date


class ModelInfo(BaseModel):
    models: dict[str, dict]


class SimilarCity(BaseModel):
    city: str
    province: str
    zone: str | None = None
    similarity: float = Field(..., ge=0, le=1, description="1 = same solar climate")
    annual_mean_ghi: float = Field(..., ge=0, description="kWh/m²/day, 1984-2025 average")


class SimilarCities(BaseModel):
    city: str
    similar: list[SimilarCity]
    model_version: int | None


class LowSunRule(BaseModel):
    conditions: list[str] = Field(..., description="items such as cloud_high, rain, winter")
    text: str
    support: float = Field(..., ge=0, le=1, description="share of all city-days")
    confidence: float = Field(
        ..., ge=0, le=1, description="P(low-sun | conditions), training years"
    )
    lift: float = Field(..., ge=0, description="confidence / base rate, training years")
    holdout_confidence: float = Field(..., ge=0, le=1, description="same, on 2019-2025")
    holdout_lift: float = Field(..., ge=0)


class LowSunPatterns(BaseModel):
    base_rate: float = Field(..., ge=0, le=1, description="share of low-sun days, training years")
    rules: list[LowSunRule]
    model_version: int | None
