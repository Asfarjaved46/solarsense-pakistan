# SolarSense Pakistan

Machine-learning system that forecasts rooftop solar generation across Pakistan
using NASA's satellite-based solar and weather data (NASA POWER).
CS351 Artificial Intelligence semester project, GIK Institute.
Domain: **Earth & Environmental Intelligence**.

Pakistan's rooftop solar boom means millions of households need to know how
much power their panels will make, whether to add a battery, and what size
system suits their city. SolarSense forecasts tomorrow's sunlight per city,
warns about low-sun days, groups districts into solar-climate zones and sizes
a home system, served through a FastAPI service, retrained by a Prefect flow
and shipped through GitHub Actions and Docker.

See [docs/methodology.md](docs/methodology.md) for the full pipeline diagram.

## Team

| Member | Role | Owns |
|---|---|---|
| A | Data & orchestration | cities, ingestion, validation, DeepChecks suites, Prefect flow |
| B | Features & regression | features, irradiance forecast, model registry |
| C | Classification, clustering & sizing | low-sun warning, solar zones, system sizing |
| D | API & DevOps | FastAPI, Docker, CI/CD |

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt       # use Python 3.11 (the version CI uses)
pip install -e .                      # makes `solarsense` importable everywhere

python -m solarsense.ingest           # ~30 requests to NASA, a few minutes; cached
python -m solarsense.validate         # -> data/clean/clean.parquet + reports/data_quality.json
python -m solarsense.quality          # DeepChecks HTML reports -> reports/deepchecks/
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
solarsense.sizing.size_system(monthly_kwh, city, roof_m2, needs_backup) -> dict
```

Each `train` receives both the features table and the clean daily table and
uses whichever it needs. Model names in the registry: `regression`,
`classifier`, `clustering`.

## Repository layout

```
data/cities.csv            city list (A)
src/solarsense/            the Python package
  config.py                paths, parameters, column contract, validation rules
  ingest.py                NASA POWER download (A)
  validate.py              cleaning + checks (A)
  quality.py               DeepChecks integrity + drift suites (A)
  notify.py                Discord alerts, optional imports (A)
flows/retrain.py           Prefect flow (A)
scripts/make_fixtures.py   cuts the test sample from raw data (A)
tests/                     pytest suites
docs/methodology.md        pipeline diagram
reports/                   data-quality JSON, DeepChecks HTML, metrics
```

## Workflow

Work on a branch, open a pull request into `main`, and get one review before
merging. CI (Member D) runs ruff, pytest, `validate.py` on the fixtures and the
DeepChecks suites on every pull request.
