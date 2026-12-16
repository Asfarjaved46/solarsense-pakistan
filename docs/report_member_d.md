# Report sections: Member D (API and DevOps)

Draft text for the team report. Diagrams are in `docs/architecture.md`.
Numbers marked **[from CI]** come from the summary table of the first `release`
run on GitHub Actions (Actions tab → latest run on `main` → Summary).

## System architecture

SolarSense has two halves that share the `solarsense` package:

- **Training pipeline**: one Prefect flow (Member A) that downloads NASA POWER
  data, validates it, runs the DeepChecks gate, builds features and trains three
  models (Members B and C). Models are saved through B's registry only if they
  beat the current version.
- **Serving**: a FastAPI service in a Docker image. At startup it loads the
  three models and the latest 60 days of data per city; requests never touch
  the disk or the network.

GitHub Actions connects the two: every merge to `main` retrains the models on
the real data, bakes them into a new image, tests that image, publishes it to
GitHub Container Registry. That public image runs live on Railway:
**https://solarsense-pakistan-production.up.railway.app** (interactive docs at
`/docs`).

**Endpoints** (JSON, numeric and file inputs, as the brief requires):

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | none | status, loaded model versions, data date |
| `GET /model-info` | none | version, training date and metrics of every model |
| `POST /forecast/irradiance` | JSON: city, kWp, optional 30+ days of weather | tomorrow's irradiance and kWh |
| `POST /forecast/low-sun` | same | low-sun probability and yes/no warning |
| `GET /zones`, `GET /zones/{city}` | city name | solar-climate zone and profile |
| `POST /size-system` | JSON: city, monthly kWh, roof m², backup? | kWp, panels, battery advice |
| `POST /size-system/upload` | CSV file of monthly bills + form fields | same, from the bills |

**Design decisions:**

- **Models load once at startup** (FastAPI lifespan). A request then costs only
  the prediction (measured 2–110 ms per request on a laptop), and a missing or
  broken model stops the server at boot instead of failing a user's request.
  Startup with the real models took 2.2 s.
- **Strict schemas.** Every request field has a type and a physical range
  (e.g. humidity 0–100%, irradiance 0–12 kWh/m²/day). Bad input gets a 422 with
  a readable message before any model runs.
- **History bundled with the image.** B's features need 30 days of history.
  Shipping the latest 60 days per city (221 KB) means a client only sends
  `{"city": "Lahore"}`; clients with their own measurements can send them.
- **Request logging.** One JSON line per request with endpoint, status, time
  taken and model versions, plus an `X-Process-Time-Ms` header.
- **Sizing statistics read once.** C's sizing reads city statistics from the
  clustering model; the API takes them from the model already in memory instead
  of re-reading the model file on every request.

## Containerisation workflow

`Dockerfile` is a **multi-stage build**:

1. **builder** (`python:3.11-slim`): creates a virtual environment and installs
   only `requirements-api.txt` (FastAPI, pandas, scikit-learn, LightGBM). Test
   folders and caches inside the installed packages are deleted.
2. **runtime** (`python:3.11-slim`): copies just that environment, the `api/`
   and `src/` code, the trained `models/` and two small data files. The only
   system package added is `libgomp1`, which LightGBM needs. It runs as a
   non-root user and has a health check on `/health`.

`.dockerignore` keeps raw data, reports, tests, notebooks and the git history
out of the build context.

**Why multi-stage shrinks the image:** pip, build tools and download caches
stay in the builder stage, which is thrown away; the final image contains only
what is needed to answer requests. Splitting `requirements-api.txt` from
`requirements.txt` removes Prefect, DeepChecks, matplotlib, pyarrow and pytest,
which the API never imports.

| Image | Size |
|---|---|
| `Dockerfile.naive` (single stage, full `python:3.11`, all requirements) | **1,062 MB** |
| `Dockerfile` (multi-stage, slim, API requirements only) | **178 MB** |

Same code and models (`sha-40bce7d`, CI run #7): the optimised image is
**83% smaller (6× smaller)**. Most of the saving is the slim base image and
leaving training-only packages (Prefect, DeepChecks, matplotlib, pyarrow,
Jupyter dependencies) out of the runtime.

`docker-compose.yml` (bonus) runs the full system locally: the API, a Prefect
server with its UI, and Postgres as Prefect's database.

## CI/CD pipeline

`.github/workflows/ci.yml` has two jobs.

**`test`: on every pull request and every push to `main`**

| Step | What it catches |
|---|---|
| `ruff check` | style errors, unused imports, likely bugs |
| `validate.py` on the fixtures | broken data rules (ranges, gaps, duplicates) |
| `pytest`: unit, ML, DeepChecks and API tests | wrong cleaning, models that do not beat their baselines, an F1 below C's floor, integrity failures, endpoints that return the wrong status or out-of-range predictions |
| smoke training on the fixtures | training code that crashes before it reaches the real data |

**`release`: after `test` passes on `main`**

| Step | What it does |
|---|---|
| NASA data cache | reuses `data/raw` between runs, so the download is skipped most of the time |
| Prefect flow (`--strict`) | validate → DeepChecks integrity gate → features → train → save if better; sends the Discord alert |
| DeepChecks drift gate | stops the release if the data drifts severely |
| `docker build` | builds the image with the newly trained models |
| run container + call API | starts the real image and calls `/health`, both forecasts, a zone and sizing |
| push to GHCR | tags `latest` and `sha-<commit>` |
| Hugging Face Spaces | points a Space at that exact `sha-` image, if `HF_TOKEN` and `HF_SPACE` are set (needs a paid plan, so unused) |
| Render deploy hook | the same for Render, if `RENDER_DEPLOY_HOOK_URL` is set |

**How a failed DeepChecks run stops deployment:** every step runs in order and a
failing step ends the job. The integrity gate is a Prefect task that raises on
failure, so the flow (and the job) fails before any image is built; the drift
gate exits with code 1. Nothing after them (build, push, deploy) runs, so a
model trained on bad data can never reach users.

**Branch protection:** `main` only accepts changes through pull requests that
pass the `test` job and have one review.

## Deployment speed observations

| Path | Time |
|---|---|
| Manual: clone, set up Python, install, download data, train, build, run | **[measure once by hand]** |
| CI release job, first run on `main` (NASA download + training + build + test + push) | **658 s (11 min)** |
| of which Prefect flow (NASA data + validation + DeepChecks + training) | 587 s |
| of which Docker build | 43 s |
| CI release job, later run (NASA data from cache) | 717 s, incl. ~3 min building the naive image for comparison |
| of which Prefect flow | **514 s** (73 s faster: the NASA download was skipped thanks to the cache) |
| of which Docker build | 40 s |

What CI/CD improves: the manual path needs a prepared machine and about a
dozen commands in the right order; CI runs the same steps identically for every
merge, with nobody watching, and refuses to ship if any check fails. Caching the
NASA download and the pip packages makes repeat runs faster than the first.

## Deployment target

**Live service:** https://solarsense-pakistan-production.up.railway.app
(Swagger UI at [`/docs`](https://solarsense-pakistan-production.up.railway.app/docs)).

It runs the public image `ghcr.io/asfarjaved46/solarsense-pakistan:latest`,
the same image CI built, tested and pushed, on Railway's free plan (no card,
1 replica, up to 2 vCPU and 1 GB RAM, US East). Railway sets `PORT=8080` and the
image's start command reads `$PORT`, so no change to the image was needed.

Checked from outside after the first deploy (15 Dec 2026):

| Request | Status | Time | Result |
|---|---|---|---|
| `GET /health` | 200 | 0.37 s | regression, classifier and clustering v2 loaded, 30 cities, data to 2025-12-31 |
| `GET /model-info` | 200 | 0.38 s | LightGBM regression, val RMSE 0.866 |
| `GET /zones/Lahore` | 200 | 0.37 s | zone 2, "Moderate sun, seasonal climate" |
| `POST /forecast/irradiance` (Lahore, 5 kWp) | 200 | 1.77 s | 2.335 kWh/m² for 1 Jan 2026, 9.11 kWh, same as the local test |

Container start-up, from the Railway logs: models and 1,800 history rows load
in 7.2 s, then Uvicorn serves on port 8080. The free plan puts the service to
sleep when idle, so the first request after a pause is slower.

How the host was chosen:

| Host | Outcome |
|---|---|
| Render free web service | asked for a payment card even on the free plan; cancelled, nothing created |
| Hugging Face Docker Space | Docker Spaces now need the paid PRO plan; not used |
| **Railway** | runs a published Docker image directly, no card; **used** |

The CI steps for Hugging Face (`HF_TOKEN`, `HF_SPACE`) and Render
(`RENDER_DEPLOY_HOOK_URL`) remain in the workflow and are skipped while those
secrets are unset. After a release, the Railway service picks up the new
`latest` image when it is redeployed (Railway → service → Deployments →
Redeploy).

Vercel was considered and rejected: it runs Python as serverless functions,
not Docker containers, so the image built and tested by CI would not be what
runs in production, and the bundle limit leaves little room for scikit-learn,
LightGBM and a 58 MB model.

## Customer web page and usability

The API serves a web page at `/` for homeowners; Swagger at `/docs` stays as
the developer view. The page is one static file (`api/static/index.html`)
that calls the same JSON endpoints, so it ships in the same image and needs
no separate hosting.

**Two user journeys, chosen on the first screen:**

| "I already have solar" | "I'm planning to get solar" |
|---|---|
| city + system size (2 questions) | city, roof space, electricity use (summer and winter bills, or a bills file), how often power goes out (4 questions) |
| next-day units from *their* system, compared with a normal day for that month | recommended kW and panel count, share of the bill covered, roof used |
| plain-language low-sun warning and what to do (when to run heavy appliances) | battery advice with the reason, and next steps (AEDB-certified installers, DISCO rules) |
| units per day for each month of the year | the same chart, with their own daily use as a dashed line |

**Design principles applied** (Nielsen's 10 usability heuristics and WCAG 2.2 AA):

| Principle | How the page applies it |
|---|---|
| Match the real world | asks for "units" as printed on the bill, roof in sq ft, "load-shedding"; Urdu version with right-to-left layout and Urdu city names |
| Recognition rather than recall | city picked from a list grouped by province; hints say where to find each number (bill, inverter, invoice) |
| Minimalist design, progressive disclosure | only 2 or 4 questions; technical details (kWh/m², probabilities, model versions) are folded away |
| Clear choices | electricity use is one explicit choice: type a summer and a winter bill (quickest), or upload a bills file (most accurate, up to 24 months), with a sample file to download. An earlier version folded the upload under a link, and a test user read it as a required spreadsheet |
| Visibility of system status | busy button, "waking up the service" note on a cold start, the forecast date always shown |
| Error prevention and recovery | sensible defaults, number keyboards on phones, inline messages under the field in plain words, focus moved to the first problem |
| Meaningful numbers | "about 22% less than a normal January day", "covers 100% of your bill" instead of raw model outputs |
| Consistency and user control | same layout in both journeys; each journey has its own link (`/#have`, `/#plan`), the browser back button works, choices are remembered |
| Accessibility (WCAG 2.2 AA) | text contrast at least 4.5:1 (checked), touch targets at least 44 px, visible focus ring, labels on every field, skip link, results announced to screen readers, charts with text alternatives, reduced-motion respected |
| Mobile first | single-column layout under 760 px; checked at 375 px width |

**Honest limits shown to the user:** the forecast is for the day after the
latest NASA data, and the page says so; all results are labelled as estimates,
not a quote.

**Sizing fix found while building the page:** panel counts were rounded to the
nearest panel while kW and expected units used the unrounded size, so the page
could say "3 kW" next to 5 × 550 W (2.75 kW). Panels are now rounded up to meet
demand (never more than the roof holds), and kW and units come from the panels
actually recommended.

## Problems found during integration (for the observations section)

| Problem | Effect if missed | Fix |
|---|---|---|
| `metadata.json` committed but `.joblib` files git-ignored | on any fresh machine the registry refused to save new models; the API could not start | a current version whose file is missing counts as no model (PR #4) |
| `ruff check` failed on `main` | every CI run would fail | one import block sorted |
| tests could not import `api/` on GitHub's runners | 21 API tests errored in CI only | repo root added to pytest's `pythonpath` |
| repository Actions token was read-only | image layers uploaded, then the registry denied the push | workflow permissions set to read and write |
| B's features need 30 days of history, not 7 | forecasts impossible from a 7-day request | the image bundles the latest 60 days per city |
| sizing re-read the clustering model on each request | slower requests | statistics read once at startup |
| panel count rounded, but kW and units not | page showed "3 kW" next to 5 × 550 W panels | whole panels rounded up; kW and units from those panels |

A CI helper (`.github/scripts/step.sh`) posts the last 40 lines of any failing
step as an annotation on the pull request, which is how the import problem was
diagnosed without opening the raw logs.
