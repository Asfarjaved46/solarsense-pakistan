# Report sections: Member A (data and orchestration)

Draft text for the team report. Numbers come from the real pipeline runs
(`reports/data_quality.json`, `python -m solarsense.quality`, Prefect logs).

## Dataset and its justification

SolarSense uses **NASA POWER** (Prediction Of Worldwide Energy Resources), NASA
Langley's free service that turns satellite observations and the MERRA-2
reanalysis into analysis-ready daily weather and solar data for any point on
Earth. We query the daily point endpoint with the renewable-energy community
(`RE`), so irradiance arrives in kWh/m²/day, the unit solar installers use.

**Why NASA POWER and not another source:**

- **Coverage.** Pakistan has very few ground stations with long, public solar
  records. A satellite-based source gives every city the same 42-year daily
  history (1984–2025), including remote places like Nokkundi, Skardu and Turbat.
- **Consistency.** One method for every location, so differences between cities
  reflect climate, not differences between instruments.
- **Openness.** No API key, no cost and a documented REST API, so the pipeline can
  re-download automatically on a schedule.
- **Relevance.** NASA POWER was built for the renewable-energy community, and the
  same kind of data drives commercial solar-sizing tools.

**Locations.** 30 cities chosen to cover every province plus Islamabad,
Gilgit-Baltistan and AJK, and every climate Pakistan has: the coast (Karachi,
Gwadar), the hot plains (Jacobabad, Sibi, Multan), the desert west
(Nokkundi, Turbat), the monsoon-heavy north-east (Sialkot, Mirpur), and the
mountains (Gilgit, Skardu, Chitral).

**Variables (10 per day).** Ground irradiance under real skies
(`ALLSKY_SFC_SW_DWN`, the prediction target) and under clear skies, the
clearness index, mean and maximum temperature, humidity, precipitation, wind
speed, surface pressure and cloud amount.

**Size.** 30 cities × 15,341 days = **460,230 rows**, 1 January 1984 to
31 December 2025.

## Data quality issues found

Validation (`validate.py`) found and handled the following:

| Issue | What we found | How it was handled |
|---|---|---|
| `-999` "no data" markers | 186,328 values | Converted to real missing values before any check |
| Clearness index missing before 2001 | `ALLSKY_KT` absent for 100% of 1984–2000 (40.5% of all days) | Derived (see below) |
| Missing irradiance days | 56 values (0.01%) | Short gaps (≤ 3 days) filled by linear interpolation |
| Longer gaps | none | Rule in place: gaps > 3 days are dropped, never invented |
| Out-of-range values | none | Checked against physical limits (e.g. irradiance 0–12 kWh/m²/day) |
| Two cities in one grid cell | Islamabad and Rawalpindi returned identical data on 100% of days (NASA's grid cells are ~50 km; the cities are ~10 km apart). Caught by the DeepChecks duplicate check | Rawalpindi replaced with Jacobabad; validate.py now fails if any two cities share a cell |
| Shared sunlight values | Three nearby pairs (Larkana–Sukkur, Abbottabad–Muzaffarabad, Islamabad–Mirpur) have identical irradiance but different weather: NASA's solar data is on a coarser ~1° grid than its weather data (~0.5°) | Kept (their weather differs); noted as a limitation, since such pairs look alike to the irradiance models |
| Extreme rainfall | One day of 517.6 mm | Real monsoon extreme (Pakistan's record is ~620 mm), so the precipitation limit is 0–1000 mm |
| Duplicate or future dates | none | Checked; any occurrence stops the pipeline |

**The clearness-index gap.** NASA only publishes `ALLSKY_KT` from 2001
onward. Dropping it would have lost a key cloudiness feature, and starting the
data in 2001 would have lost 17 years. The clearness index is defined as ground
irradiance divided by irradiance at the top of the atmosphere, and the
top-of-atmosphere value depends only on latitude and date, so we computed it
with the FAO-56 formula (Allen et al., 1998, eq. 21). On 2001–2025, where both
exist (273,930 days), our value matches NASA's with **correlation 0.9989 and
mean absolute error 0.005**, so the derived values are a faithful substitute.

**Automated gate.** If any rule fails, `validate.py` exits with an error, which
stops both the Prefect flow and CI. A JSON summary of every run is saved to
`reports/data_quality.json`.

## Automated ML testing with DeepChecks

Two DeepChecks suites run on the data (`src/solarsense/quality.py`):

1. **Integrity gate (blocking).** Duplicate rows, mixed null types, constant
   columns and share of nulls (≤ 5%). A failure stops the pipeline.
   Result on the full data: **passed** (after the Islamabad/Rawalpindi duplicate below was removed; before that, the gate correctly failed on *Data Duplicates*).
2. **Drift report.** Compares the training years (1984–2018) with the test years
   (2023–2025) parameter by parameter. Scores ≥ 0.2 are reported as noticeable
   drift; ≥ 0.5 would block.

| Parameter | Drift score | Verdict |
|---|---|---|
| Relative humidity (`RH2M`) | 0.174 | ok (highest) |
| Cloud amount (`CLOUD_AMT`) | 0.094 | ok |
| Clearness index (`ALLSKY_KT`) | 0.087 | ok |
| Precipitation (`PRECTOTCORR`) | 0.075 | ok |
| Ground irradiance (`ALLSKY_SFC_SW_DWN`, target) | 0.063 | ok |
| Wind speed (`WS10M`) | 0.061 | ok |
| Max temperature (`T2M_MAX`) | 0.050 | ok |
| Clear-sky irradiance (`CLRSKY_SFC_SW_DWN`) | 0.045 | ok |
| Mean temperature (`T2M`) | 0.036 | ok |
| Surface pressure (`PS`) | 0.009 | ok |

**Findings.** No parameter crosses the 0.2 "noticeable" threshold, so a model
trained on 1984–2018 can be tested fairly on 2023–2025. Humidity has shifted
the most (0.174), followed by cloud amount; these are the inputs most tied to
the monsoon, so the monsoon months are where we expect the models to struggle.
The target itself (ground irradiance) is stable (0.063). Surface pressure
barely moves (0.009), as expected for a quantity tied to elevation.

## Prefect orchestration flow

The whole pipeline is one Prefect flow, `solarsense-retrain`
(`flows/retrain.py`):

```
ingest (3 retries, 30 s apart) -> validate -> DeepChecks integrity gate
  -> build features (B) -> train regression (B), classifier (C), clustering (C)
  -> evaluate -> save only if better (B's registry) -> Discord alert
```

- **Caching.** Each city is saved once (`data/raw/<city>.parquet`). Reruns and
  retries only download what is missing, so a retry resumes rather than restarts.
- **Retries.** The NASA download is the only step that depends on an outside
  service, so it is the step that retries: 3 attempts, 30 seconds apart.
- **Alerts.** On success, a Discord message with data size and model metrics; on
  failure, a message with the error. Alerts never crash the pipeline themselves.
- **Schedule.** `python flows/retrain.py --serve` registers a monthly run
  (1st of each month, 08:00 PKT), since NASA adds new days with a short lag.
- **Interfaces.** Teammates' stages plug in through agreed function signatures
  (README, "Interfaces"). A stage not yet merged is skipped and named in the alert.

## Reliability observations

Measured on the real data (Windows 11, home internet):

| Run | What happened | Time |
|---|---|---|
| First download | 30 cities × 42 years fetched from NASA | ~3 min |
| Rerun with cache | All 30 cities skipped, nothing downloaded | ~2 s for ingestion |
| Normal flow run | ingest → validate → DeepChecks gate → (B/C stages skipped, not merged yet) → evaluate → alert | 0.3 min |
| Broken run (`--break-url`) | NASA returned 404; Prefect retried 3 times, 31 s apart (00:21:54, 00:22:25, 00:22:56, 00:23:27), then marked the run Failed and sent the failure alert | 1.6 min |

- **Retries turn short outages into non-events.** A 404 or timeout at NASA no
  longer kills a run; it is retried, and only a persistent failure is reported.
- **Caching makes retries cheap.** Cities saved before a failure are not fetched
  again, so the retry resumes instead of restarting the 3-minute download.
- **Failures are loud.** Every failed run produces an alert with the exact error
  (here: `HTTPError: 404 ... /dailyy/point`) instead of failing silently.
- **Quality gates stop bad data early.** Validation and the DeepChecks gate run
  before any model is trained; during development they caught the missing
  clearness index, two cities sharing one grid cell and an over-strict
  rainfall limit, each of which would otherwise have reached the models.
- **Reproducibility.** Running the pipeline on a clean Python 3.11 install found
  three library incompatibilities (pyarrow 26 with numpy 1.26, scikit-learn 1.9
  and plotly 6 with DeepChecks 0.19). They are now pinned in `requirements.txt`,
  so every teammate and CI get the same working versions.

## Methodology diagram

See `docs/methodology.md` (rendered on GitHub; export as PNG for the report).
