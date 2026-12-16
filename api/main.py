"""SolarSense Pakistan API (Member D).

Run locally:   uvicorn api.main:app --reload
Website:       http://127.0.0.1:8000/       (customer page, api/static/index.html)
Docs:          http://127.0.0.1:8000/docs   (developers)

All models are loaded once, at startup, through B's registry: requests never
touch the disk, and a missing model stops the server immediately instead of
failing on the first user request.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse

from api import service
from api.schemas import (
    ForecastRequest,
    Health,
    IrradianceForecast,
    LowSunForecast,
    LowSunPatterns,
    ModelInfo,
    SimilarCities,
    SizeRequest,
    SizeResponse,
    ZoneDetail,
    ZoneSummary,
)
from solarsense.registry import current_version, load_latest, model_info
from solarsense.sizing import size_system

log = logging.getLogger("solarsense.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

MODEL_NAMES = ("regression", "classifier", "clustering", "recommender", "association")
HOME_PAGE = Path(__file__).parent / "static" / "index.html"
state: dict = {}


def _versions() -> dict[str, int | None]:
    return {name: (current_version(name) or {}).get("version") for name in MODEL_NAMES}


@asynccontextmanager
async def lifespan(app: FastAPI):
    started = time.perf_counter()
    state["models"] = {name: load_latest(name) for name in MODEL_NAMES}
    state["versions"] = _versions()
    state["history"] = service.load_recent_history(service.HISTORY_FILE)
    # sizing needs per-city statistics; take them from the loaded clustering
    # model once, instead of C's default of re-reading the model per request
    state["city_stats"] = state["models"]["clustering"].export_city_stats()
    log.info(
        "loaded models %s and %d history rows in %.2fs",
        state["versions"],
        len(state["history"]),
        time.perf_counter() - started,
    )
    yield
    state.clear()


app = FastAPI(
    title="SolarSense Pakistan",
    version="1.0.0",
    description=(
        "Rooftop solar for 30 Pakistani cities from NASA POWER data: next-day sunlight and "
        "generation from the latest data, low-sun warnings, solar-climate zones, similar "
        "cities, weather patterns behind low-sun days, and system sizing."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """One JSON log line per request: endpoint, status, time taken, model versions."""
    started = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - started) * 1000
    response.headers["X-Process-Time-Ms"] = f"{ms:.1f}"
    log.info(
        json.dumps(
            {
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round(ms, 1),
                "models": state.get("versions"),
            }
        )
    )
    return response


def _bad_request(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=422, detail=str(exc))


@app.get("/", include_in_schema=False)
def home():
    """Customer web page: forecast, city sunshine profile and system sizing.

    A single static file that calls the JSON endpoints below from the browser,
    so it ships in the same image and needs no separate frontend hosting.
    """
    return FileResponse(HOME_PAGE, media_type="text/html")


@app.get("/health", response_model=Health, tags=["service"])
def health():
    history = state["history"]
    return {
        "status": "ok",
        "models": state["versions"],
        "cities": len(service.CITIES),
        "data_until": history["date"].max().date(),
    }


@app.get("/model-info", response_model=ModelInfo, tags=["service"])
def get_model_info():
    """Current version, training date and validation metrics of every model."""
    return {"models": model_info()}


@app.post("/forecast/irradiance", response_model=IrradianceForecast, tags=["forecast"])
def forecast_irradiance(req: ForecastRequest):
    """Tomorrow's sunlight (kWh/m²) and generation (kWh) for a system of `kwp`."""
    try:
        history = service.history_for(req.city, state["history"], req.history)
        result = service.forecast_irradiance(state["models"]["regression"], history, req.kwp)
    except ValueError as exc:
        raise _bad_request(exc) from None
    return result | {"model_version": state["versions"]["regression"]}


@app.post("/forecast/low-sun", response_model=LowSunForecast, tags=["forecast"])
def forecast_low_sun(req: ForecastRequest):
    """Probability that tomorrow is a low-sun day for this city, and a yes/no warning."""
    try:
        history = service.history_for(req.city, state["history"], req.history)
        result = service.forecast_low_sun(state["models"]["classifier"], history)
    except ValueError as exc:
        raise _bad_request(exc) from None
    return result | {"city": req.city, "model_version": state["versions"]["classifier"]}


@app.get("/zones", response_model=list[ZoneSummary], tags=["zones"])
def list_zones():
    """Every city with its solar-climate zone."""
    return service.all_zones(state["models"]["clustering"])


@app.get("/zones/{city}", response_model=ZoneDetail, tags=["zones"])
def zone_for_city(city: str):
    """A city's zone and its solar profile (monthly sunlight, low-sun share, ...)."""
    from solarsense.train_clustering import get_zone

    try:
        name = service.normalise_city(city)
        return get_zone(name, model=state["models"]["clustering"])
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None


@app.get("/recommend/similar-cities/{city}", response_model=SimilarCities, tags=["recommend"])
def similar_cities(city: str, k: Annotated[int, Query(ge=1, le=10)] = 3):
    """The `k` cities whose solar climate is most like this city's (PCA-space neighbours)."""
    try:
        name = service.normalise_city(city)
        similar = state["models"]["recommender"].similar(name, k)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    zones = state["city_stats"]
    for item in similar:
        item["zone"] = zones.get(item["city"], {}).get("zone")
    return {"city": name, "similar": similar, "model_version": state["versions"]["recommender"]}


@app.get("/insights/low-sun-patterns", response_model=LowSunPatterns, tags=["insights"])
def low_sun_patterns(limit: Annotated[int, Query(ge=1, le=20)] = 5):
    """Weather patterns that come before or with low-sun days (association rules)."""
    rules = state["models"]["association"]
    return {
        "base_rate": round(rules.base_rate, 4),
        "rules": rules.describe(limit),
        "model_version": state["versions"]["association"],
    }


@app.post("/size-system", response_model=SizeResponse, tags=["sizing"])
def size(req: SizeRequest):
    """Recommend kWp, panel count and battery for a household (JSON input)."""
    try:
        return size_system(
            req.monthly_kwh,
            req.city,
            req.roof_m2,
            req.needs_backup,
            city_stats=state["city_stats"],
        )
    except ValueError as exc:
        raise _bad_request(exc) from None


@app.post("/size-system/upload", response_model=SizeResponse, tags=["sizing"])
async def size_from_bills(
    file: Annotated[UploadFile, File(description="CSV of monthly bills with a 'kwh' column")],
    city: Annotated[str, Form()],
    roof_m2: Annotated[float, Form(gt=0, le=10000)],
    needs_backup: Annotated[bool, Form()] = False,
):
    """Same as /size-system, but reads monthly use from an uploaded CSV of electricity bills."""
    try:
        name = service.normalise_city(city)
        bills = service.read_bills(await file.read())
        monthly = sum(bills) / len(bills)
        result = size_system(monthly, name, roof_m2, needs_backup, city_stats=state["city_stats"])
    except ValueError as exc:
        raise _bad_request(exc) from None
    return result | {"monthly_kwh_used": round(monthly, 1), "bills_read": len(bills)}
