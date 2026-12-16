"""SolarSense Pakistan API (Member D).

Run locally:   uvicorn api.main:app --reload
Website:       http://127.0.0.1:8000/       (customer page, api/static/index.html)
Docs:          http://127.0.0.1:8000/docs   (developers)

All models are loaded once, at startup, through B's registry: requests never
touch the disk, and a missing model stops the server immediately instead of
failing on the first user request.

Forecasts are for the real tomorrow (Pakistan time). NASA POWER publishes
about 5 days late, so a background task refreshes the recent days every few
hours from NASA plus Open-Meteo (solarsense.live) and the live models answer
from that. Until the first refresh finishes, or if both sources are down, the
evaluated models answer from the bundled history ("mode": "archive").
Set SOLARSENSE_LIVE=0 to switch the refresh off (tests, offline runs).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from api import service
from api.schemas import (
    ForecastRequest,
    Health,
    IrradianceForecast,
    LowSunForecast,
    ModelInfo,
    SizeRequest,
    SizeResponse,
    ZoneDetail,
    ZoneSummary,
)
from solarsense import live as live_data
from solarsense.features import LIVE_FEATURE_COLUMNS
from solarsense.registry import current_version, load_latest, model_info
from solarsense.sizing import size_system

log = logging.getLogger("solarsense.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

MODEL_NAMES = ("regression", "classifier", "clustering")
LIVE_MODEL_NAMES = ("regression_live", "classifier_live")
HOME_PAGE = Path(__file__).parent / "static" / "index.html"
REFRESH_EVERY = timedelta(hours=3)  # NASA and Open-Meteo update a few times a day
CHECK_EVERY_S = 600  # how often the background task looks at the clock
WAIT_FOR_REFRESH_S = 25  # a request waits this long for a refresh already running
state: dict = {}


def _live_enabled() -> bool:
    return os.environ.get("SOLARSENSE_LIVE", "1") != "0"


def _versions() -> dict[str, int | None]:
    names = MODEL_NAMES + tuple(state.get("live_models", {}))
    return {name: (current_version(name) or {}).get("version") for name in names}


def _load_live_models() -> dict:
    """The live models, if this registry has both (an older one may not)."""
    if any(current_version(name) is None for name in LIVE_MODEL_NAMES):
        log.warning("live models not in the registry: forecasts use the bundled history")
        return {}
    return {name: load_latest(name) for name in LIVE_MODEL_NAMES}


# --- live data: refreshed in the background ----------------------------------------


def _live_is_stale() -> bool:
    live = state.get("live")
    if live is None:
        return True
    if live.as_of < live_data.today_in_pakistan():
        return True
    return datetime.now(live_data.PAKISTAN) - live.refreshed_at > REFRESH_EVERY


async def _refresh_live() -> None:
    started = time.perf_counter()
    try:
        data = await asyncio.to_thread(
            live_data.refresh, service.load_city_table(), state["history"]
        )
    except Exception as exc:  # network or parsing: keep the last good data
        state["live_error"] = f"{type(exc).__name__}: {exc}"
        log.warning("live refresh failed: %s", state["live_error"])
        return
    state["live"] = data
    state.pop("live_error", None)
    log.info("live data %s in %.1fs", json.dumps(data.summary()), time.perf_counter() - started)


def _kick_refresh() -> asyncio.Task | None:
    """Start a refresh if the data is stale and none is running; return the running one."""
    task = state.get("refresh_task")
    if task is not None and not task.done():
        return task
    if not (_live_enabled() and state.get("live_models") and _live_is_stale()):
        return None
    state["refresh_task"] = asyncio.create_task(_refresh_live())
    return state["refresh_task"]


async def _live_loop() -> None:
    while True:
        _kick_refresh()
        await asyncio.sleep(CHECK_EVERY_S)


async def _current_live():
    """Live data for today, waiting briefly for a refresh in progress; else the latest."""
    if not state.get("live_models"):
        return None
    task = _kick_refresh()
    if task is not None:
        try:
            await asyncio.wait_for(asyncio.shield(task), WAIT_FOR_REFRESH_S)
        except TimeoutError:
            pass
    return state.get("live")


@asynccontextmanager
async def lifespan(app: FastAPI):
    started = time.perf_counter()
    state["models"] = {name: load_latest(name) for name in MODEL_NAMES}
    state["live_models"] = _load_live_models()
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
    loop = asyncio.create_task(_live_loop()) if _live_enabled() else None
    yield
    for task in (loop, state.get("refresh_task")):
        if task is not None:
            task.cancel()
    state.clear()


app = FastAPI(
    title="SolarSense Pakistan",
    version="1.0.0",
    description=(
        "Rooftop solar forecasts for 30 Pakistani cities from NASA POWER data: tomorrow's "
        "sunlight and generation, low-sun warnings, solar-climate zones and system sizing."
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
    live = state.get("live")
    return {
        "status": "ok",
        "models": state["versions"],
        "cities": len(service.CITIES),
        "data_until": history["date"].max().date(),
        "live": live.summary() if live is not None else None,
        "live_error": state.get("live_error"),
    }


@app.get("/model-info", response_model=ModelInfo, tags=["service"])
def get_model_info():
    """Current version, training date and validation metrics of every model."""
    return {"models": model_info()}


async def _forecast(req: ForecastRequest, task: str):
    """Pick the data and model for a forecast: live for tomorrow, else archive.

    `task` is "regression" or "classifier". With the caller's own history the
    evaluated model answers from it ("custom").
    """
    run = service.forecast_irradiance if task == "regression" else service.forecast_low_sun
    extra = (req.kwp,) if task == "regression" else ()
    if not req.history:
        live = await _current_live()
        if live is not None and req.city in live.complete_cities():
            name = f"{task}_live"
            history = service.live_history_for(req.city, live)
            result = run(state["live_models"][name], history, *extra, LIVE_FEATURE_COLUMNS)
            return result | {
                "mode": "live",
                "nasa_until": live.nasa_until.date() if live.nasa_until is not None else None,
                "model_version": state["versions"].get(name),
            }
    history = service.history_for(req.city, state["history"], req.history)
    result = run(state["models"][task], history, *extra)
    return result | {
        "mode": "custom" if req.history else "archive",
        "nasa_until": None,
        "model_version": state["versions"][task],
    }


@app.post("/forecast/irradiance", response_model=IrradianceForecast, tags=["forecast"])
async def forecast_irradiance(req: ForecastRequest):
    """Tomorrow's sunlight (kWh/m²) and generation (kWh) for a system of `kwp`.

    `mode` says where the inputs came from: "live" (NASA + Open-Meteo up to today,
    so the forecast is for the real tomorrow), "archive" (bundled NASA history)
    or "custom" (the weather days sent in the request).
    """
    try:
        return await _forecast(req, "regression")
    except ValueError as exc:
        raise _bad_request(exc) from None


@app.post("/forecast/low-sun", response_model=LowSunForecast, tags=["forecast"])
async def forecast_low_sun(req: ForecastRequest):
    """Probability that tomorrow is a low-sun day for this city, and a yes/no warning."""
    try:
        return (await _forecast(req, "classifier")) | {"city": req.city}
    except ValueError as exc:
        raise _bad_request(exc) from None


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
