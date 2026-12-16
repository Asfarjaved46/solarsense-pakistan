# SolarSense Pakistan

Machine-learning system that forecasts rooftop solar generation across Pakistan
using NASA's satellite-based solar and weather data (NASA POWER).
CS351 Artificial Intelligence semester project, Group 9, GIK Institute.
Domain: **Earth & Environmental Intelligence**.

Pakistan's rooftop solar boom means millions of households need to know how
much power their panels will make, whether to add a battery, and what size
system suits their city. SolarSense forecasts tomorrow's sunlight per city,
warns about low-sun days, groups districts into solar-climate zones and sizes
a home system, served through a FastAPI service, retrained by a Prefect flow
and shipped through GitHub Actions and Docker.

**Live API:** https://solarsense-pakistan-production.up.railway.app/docs

See [docs/methodology.md](docs/methodology.md) for the full pipeline diagram.

## Team (Group 9)

| Member | Name | Registration no. | Role |
|---|---|---|---|
| A | Muhammad Asfar Javed | 2024356 | Data & orchestration |
| B | Shiham Raza Hussami | 2024590 | Features, regression & model versioning |
| C | Muhammad Zaid | 2024491 | Classification, clustering & sizing |
| D | Yousaf Rehman | 2024490 | API, Docker, CI/CD & deployment |

**Responsibilities and contributions**

- **A: Muhammad Asfar Javed (2024356).** Chose the 30 cities; NASA POWER
  ingestion with caching and retries (`ingest.py`); validation and cleaning,
  including the FAO-56 clearness index for 1984–2000 (`validate.py`); DeepChecks
  integrity gate and drift report (`quality.py`); the Prefect flow with retries,
  Discord alerts and a monthly schedule (`flows/retrain.py`); test fixtures.
- **B: Shiham Raza Hussami (2024590).** Shared feature table and time split
  (`features.py`); regression experiments and error analysis
  (`train_regression.py`, `regression_analysis.py`); model registry
  (`registry.py`); generation helper (`energy.py`); live forecast for the real
  tomorrow with NASA + Open-Meteo data and live models (`live.py`,
  `train_live.py`); bill CSV parsing fix in the API.
- **C: Muhammad Zaid (2024491).** Low-sun label and classifiers with a tuned
  threshold (`train_classifier.py`, `classification_analysis.py`); solar-climate
  zones (`train_clustering.py`, `clustering_analysis.py`); household system
  sizing with roof cap and battery advice (`sizing.py`).
- **D: Yousaf Rehman (2024490).** FastAPI service and the English/Urdu customer
  page (`api/`); multi-stage Dockerfile and docker-compose; the GitHub Actions
  pipeline (`.github/workflows/ci.yml`); deployment on Railway; architecture docs.

Each member's report section is in `docs/report_member_a.md` to
`docs/report_member_d.md`; every member wrote tests for their own code.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt       # use Python 3.11 (the version CI uses)
pip install -e .                      # makes `solarsense` importable everywhere

python -m solarsense.ingest           # ~30 requests to NASA, a few minutes; cached
python -m solarsense.validate         # -> data/clean/clean.parquet + reports/data_quality.json
python -m solarsense.quality          # DeepChecks HTML reports -> reports/deepchecks/
python -m solarsense.features        # -> data/features/features.parquet
python -m solarsense.train_regression --save   # experiments, plots, best model -> models/
python -m solarsense.train_classifier --save   # low-sun classifier, plots, best -> models/
python -m solarsense.train_clustering --save   # solar zones + city_stats.json -> models/
python -m solarsense.train_live --save         # live models for the real-tomorrow forecast
pytest -q
```

Run the whole pipeline with Prefect:

```bash
prefect server start                  # in a second terminal; UI at http://127.0.0.1:4200
export DISCORD_WEBHOOK_URL=...        # optional: Discord alerts (Windows: set DISCORD_WEBHOOK_URL=...)
python flows/retrain.py               # one run
python flows/retrain.py --serve       # monthly schedule (1st of the month, 08:00 PKT)
python flows/retrain.py --break-url   # demo: wrong NASA URL -> 3 retries -> failure alert
```

## Data

Source: [NASA POWER](https://power.larc.nasa.gov/) daily point API, community
`RE`, 1984-01-01 to 2025-12-31, 30 cities covering every province,
Islamabad, Gilgit-Baltistan and AJK (`data/cities.csv`). Free, no API key.

Every raw and clean table has these columns (defined once in
`src/solarsense/config.py`):

| Column | Meaning | Unit |
|---|---|---|
| `date` | day | datetime |
| `city`, `province` | location name | text |
| `latitude`, `longitude` | NASA grid point queried | degrees |
| `ALLSKY_SFC_SW_DWN` | sunlight reaching the ground (**the target**) | kWh/m²/day |
| `CLRSKY_SFC_SW_DWN` | sunlight on a cloud-free day | kWh/m²/day |
| `ALLSKY_KT` | clearness index | 0–1 |
| `T2M`, `T2M_MAX` | mean / max air temperature at 2 m | °C |
| `RH2M` | relative humidity at 2 m | % |
| `PRECTOTCORR` | precipitation | mm/day |
| `WS10M` | wind speed at 10 m | m/s |
| `PS` | surface pressure | kPa |
| `CLOUD_AMT` | cloud amount | % |

Raw files (`data/raw/`) keep NASA's `-999` "no data" marker. `validate.py`
turns it into a missing value, derives `ALLSKY_KT` for 1984–2000 (NASA only
publishes it from 2001; we compute ground irradiance ÷ top-of-atmosphere
irradiance with the FAO-56 formula, which matches NASA's own values on
2001–2025 with correlation 0.999 and mean error 0.005), interpolates gaps of up to 3 days, drops
longer gaps, and fails if any parameter is missing on more than 5% of days or
any value is out of range. Raw and clean data are not committed (see
`.gitignore`); `tests/fixtures/` holds a small real sample (2 cities × 2 years)
so tests and CI never call NASA.

## Interfaces (agreed contract between members)

The Prefect flow calls teammates' code through these signatures. A stage whose
module is not merged yet is skipped and reported in the Discord alert.

```python
# Member B
solarsense.features.build_features(clean: pd.DataFrame) -> pd.DataFrame
solarsense.train_regression.train(features=..., clean=...) -> tuple[model, dict]   # metrics
solarsense.registry.save_if_better(model, name: str, metrics: dict) -> bool
solarsense.registry.load_latest(name: str) -> model

# Member C
solarsense.train_classifier.train(features=..., clean=...) -> tuple[model, dict]
solarsense.train_clustering.train(features=..., clean=...) -> tuple[model, dict]
solarsense.train_classifier.predict_low_sun(features, model=None) -> dict | list[dict]
solarsense.train_clustering.get_zone(city, model=None) -> dict
solarsense.sizing.size_system(monthly_kwh, city, roof_m2, needs_backup=False) -> dict
```

Each `train` receives both the features table and the clean daily table and
uses whichever it needs. Model names in the registry: `regression`,
`classifier`, `clustering`.

### What Member B provides to C and D

**Feature table** (`solarsense.features`, file `data/features/features.parquet`).
One row per city per day; the row for `date` uses only data up to `date`, and
`target` is irradiance on `target_date` (= `date` + 1 day).

| Name | What it is |
|---|---|
| `ID_COLUMNS` | `date`, `target_date`, `city`, `province` |
| `FEATURE_COLUMNS` | 30 model inputs: lags 1/2/3/7 of irradiance, clearness index, cloud, humidity, temperature (`lag1` = the value on `date`, i.e. 1 day before the target); 7- and 30-day rolling means of irradiance (`ghi_roll*`) and cloud (`cloud_roll*`); `month`, `doy_sin`, `doy_cos` and `toa_irradiance` of the target day; `latitude`, `longitude` |
| `TARGET` | `"target"`: next-day `ALLSKY_SFC_SW_DWN`, kWh/m²/day |
| `split_by_time(df)` | `{"train": 1984–2018, "validation": 2019–2022, "test": 2023–2025}` by `target_date`. **C must use this, so all models see the same years.** |
| `features_for_prediction(history)` | feature row for tomorrow from ≥ 30 consecutive days of clean daily data per city (for the API) |

**Registry** (`solarsense.registry`, files `models/<name>_v<N>.joblib` +
`models/metadata.json`; override the folder with `SOLARSENSE_MODELS_DIR`).
`save_if_better` decides on one validation metric per model, so the
`metrics` dict must contain it:

| Model name | Metric key | Better is |
|---|---|---|
| `regression` | `val_rmse` | lower |
| `classifier` | `val_f1` | higher |
| `clustering` | `silhouette` | higher |

Also: `load_latest(name)`, `model_info()` (for `/model-info`),
`current_version(name)`. A saved regression model is a scikit-learn Pipeline:
pass it any DataFrame containing `FEATURE_COLUMNS`; extra columns are ignored.

**Generation helper** (`solarsense.energy`): `irradiance_to_kwh(irradiance, kwp)`
= irradiance × kWp × 0.78, and its inverse `kwp_for_daily_kwh(daily_kwh, irradiance)`.

**For D: model files are not in git.** `models/*.joblib` is git-ignored, and
only `models/metadata.json` is committed. Before the API can start, the
Docker build or deploy step must create the models with:

```bash
python -m solarsense.train_regression --save
python -m solarsense.train_classifier --save
python -m solarsense.train_clustering --save
```

That needs the clean data (`python -m solarsense.ingest` then
`python -m solarsense.validate`) and takes a few minutes. Otherwise, mount a
`models/` folder from a training run and point `SOLARSENSE_MODELS_DIR` at it.
`load_latest` raises a clear `FileNotFoundError` if the model file is missing.

### What Member C provides to D

- **`predict_low_sun(features, model=None)`** (`solarsense.train_classifier`):
  pass the 1-row DataFrame from `features_for_prediction(history)` (or multiple
  rows for batch); loads `load_latest("classifier")` if `model` is omitted.
  Returns `{"probability": float, "low_sun": bool, "warning": "yes"|"no", "threshold": float, "city": str, "target_date": str}` (or a list of dicts for multi-row input).
- **`get_zone(city, model=None)`** (`solarsense.train_clustering`): loads
  `load_latest("clustering")` (falling back to committed `city_stats.json` if
  no `.joblib` is built yet) and returns `{"city", "province", "zone_id", "zone", "mean_ghi", "low_sun_share", "monsoon_dip", "summer_mean_t2m", "monthly_ghi", ...}`. Raises `ValueError` for unknown cities.
- **`size_system(monthly_kwh, city, roof_m2, needs_backup=False)`** (`solarsense.sizing`):
  returns `{"city", "zone", "kwp", "uncapped_kwp", "roof_capped", "panels", "panel_wp", "expected_monthly_kwh", "battery_recommended", "battery_kwh", "battery_reason", "city_mean_ghi", "city_low_sun_share"}`. Works even without `.joblib` files via `city_stats.json`.

## API (Member D)

```bash
python flows/retrain.py               # train the models first (or the API refuses to start)
python scripts/make_serving_history.py
uvicorn api.main:app --reload         # http://127.0.0.1:8000/docs
```

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | none | status, model versions, data date |
| `GET /model-info` | none | versions, training date, metrics |
| `POST /forecast/irradiance` | `{"city": "Lahore", "kwp": 5}` (+ optional `history`: 30+ days) | tomorrow's irradiance (kWh/m²) and generation (kWh) |
| `POST /forecast/low-sun` | same | low-sun probability and yes/no warning |
| `GET /zones`, `GET /zones/{city}` | city | solar-climate zone and profile |
| `POST /size-system` | `{"city", "monthly_kwh", "roof_m2", "needs_backup"}` | kWp, panels, battery advice |
| `POST /size-system/upload` | CSV of monthly bills (`kwh` column) + form fields | same, from the bills |

**Forecasts are for the real tomorrow.** NASA POWER publishes about 5 days
late (irradiance), 3 days (temperature) and 11 weeks (cloud amount). Every
3 hours the API downloads NASA's recent days plus Open-Meteo's (free, no key),
corrects Open-Meteo onto NASA's scale per city, fills the days NASA has not
published up to today (Pakistan time), and answers with B's live models
(`regression_live`, `classifier_live`: the chosen settings, without the cloud
and humidity inputs). Responses say `"mode": "live"` and give `nasa_until`.
Until the first refresh is done, or if both sources are down, the evaluated
models answer from the bundled history (`"mode": "archive"`). Details and
accuracy: `docs/report_member_b.md`, "Forecasting the real tomorrow".

```bash
python -m solarsense.live              # print today's data sources and corrections
python -m solarsense.train_live --save # retrain the live models (the flow does this too)
SOLARSENSE_LIVE=0 uvicorn api.main:app # offline: no downloads, archive mode only
```

**Docker**

```bash
docker build -t solarsense-api .            # needs trained models in models/
docker run -p 8000:8000 solarsense-api
docker compose up --build                   # API + Prefect UI (4200) + Postgres
```

**CI/CD** (`.github/workflows/ci.yml`): every pull request runs lint, data
validation, all tests and smoke training. Every merge to `main` also retrains
on the real data, builds and tests the image, pushes it to
`ghcr.io/asfarjaved46/solarsense-pakistan`. That image runs live on Railway at
https://solarsense-pakistan-production.up.railway.app (docs at `/docs`).
Optional deploy steps for Hugging Face (`HF_TOKEN`, `HF_SPACE`) and Render
(`RENDER_DEPLOY_HOOK_URL`) run only when those secrets are set.
Architecture: `docs/architecture.md`.

## Repository layout

```
data/cities.csv            city list (A)
src/solarsense/            the Python package
  config.py                paths, parameters, column contract, validation rules
  ingest.py                NASA POWER download (A)
  validate.py              cleaning + checks (A)
  quality.py               DeepChecks integrity + drift suites (A)
  notify.py                Discord alerts, optional imports (A)
  features.py              shared features + time split (B)
  train_regression.py      irradiance forecast: baselines, Ridge, LightGBM (B)
  regression_analysis.py   plots and error tables for the report (B)
  registry.py              model versioning, save-if-better (B)
  energy.py                irradiance -> kWh helper (B)
  train_classifier.py      low-sun day warning: LogReg vs Random Forest (C)
  classification_analysis.py  confusion matrices, importance, threshold plots (C)
  train_clustering.py      solar-climate zones: K-Means + Agglomerative (C)
  clustering_analysis.py   k-selection, zone map and monthly profiles (C)
  model_wrappers.py        picklable ThresholdClassifier and SolarZoneModel (C)
  sizing.py                household kWp, panels and battery sizing (C)
  city_stats.json          30-city solar-climate summary for offline sizing (C)
flows/retrain.py           Prefect flow (A)
api/                       FastAPI app: main.py, schemas.py, service.py (D)
data/serving/              latest 60 days per city, bundled with the API (D)
Dockerfile, .dockerignore  multi-stage API image (D); Dockerfile.naive = size baseline
docker-compose.yml         API + Prefect server + Postgres (D)
.github/workflows/ci.yml   CI/CD (D)
deploy/huggingface/        Hugging Face Space that runs the released image (D)
requirements-api.txt       runtime packages for the container (D)
models/metadata.json       registry: versions and metrics (B; .joblib files not committed)
scripts/make_fixtures.py   cuts the test sample from raw data (A)
tests/                     pytest suites
docs/methodology.md        pipeline diagram
reports/                   data-quality JSON, DeepChecks HTML, metrics
```

## Workflow

Work on a branch, open a pull request into `main`, and get one review before
merging. CI (Member D) runs ruff, pytest, `validate.py` on the fixtures, the
DeepChecks suites and a smoke training run on every pull request. The smoke
runs (`python -m solarsense.train_regression --smoke`,
`python -m solarsense.train_classifier --smoke`, and
`python -m solarsense.train_clustering --smoke`) train on the fixtures in
seconds, write nothing, and exit non-zero on failure.
