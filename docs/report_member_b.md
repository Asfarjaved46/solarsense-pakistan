# Report sections: Member B (features, regression and model versioning)

Draft text for the team report. Every number comes from
`python -m solarsense.train_regression --save` on the full data
(`reports/results.csv`, `reports/regression_grid.csv`,
`reports/figures/regression/`). Figures referenced below are in that folder.

## Feature engineering

All three models train on one shared feature table (`src/solarsense/features.py`),
built from A's clean data: **459,330 rows × 30 features** (30 cities, one row per
city per day, 1984–2025).

**The forecasting set-up.** Each row describes one city at the end of one day
(`date`), and the target is the next day's ground irradiance
(`ALLSKY_SFC_SW_DWN` on `target_date` = `date` + 1). A row only contains values
known by the end of `date`, so the model never sees the day it is forecasting.

| Group | Features | Why |
|---|---|---|
| Recent history (lags) | irradiance, clearness index, cloud amount, humidity, temperature at lags 1, 2, 3 and 7 (20 features) | Weather is persistent: today's sky is the best single clue to tomorrow's |
| Rolling means | 7- and 30-day mean of irradiance and of cloud amount | Smooths day-to-day noise; captures the current weather regime |
| Season | month, sin/cos of day of year (of the target day) | Sun angle and monsoon timing; sin/cos so 31 Dec and 1 Jan are neighbours |
| Astronomy | top-of-atmosphere irradiance on the target day (FAO-56) | The physical ceiling for that place and date, known in advance |
| Location | latitude, longitude | Lets one model serve all 30 cities |

**"Lag 1" means 1 day before the target**, i.e. the value on `date` itself;
lag 7 is a week before the target day.

**Leakage safeguards** (each one has a unit test in `tests/test_features.py`):
- Features are computed **inside each city**, so Lahore's history never feeds
  Quetta's row.
- Each city is put on a **complete daily calendar** before lagging. If a day were
  missing, a plain `shift(1)` would silently use the day before as "yesterday";
  instead the rows whose history covers the gap are dropped.
- Changing tomorrow's value changes only the target, never a feature (tested).
- The first 30 days of each city (no full 30-day history) and its last day (no
  target) are dropped: 30 × 30 = 900 rows.

**Time split, shared with C** (`split_by_time`, by `target_date`):

| Split | Years | Rows | Used for |
|---|---|---|---|
| Train | 1984–2018 | 382,620 | fitting |
| Validation | 2019–2022 | 43,830 | choosing hyper-parameters and promoting models |
| Test | 2023–2025 | 32,880 | reported once, at the end |

The split is **by time, not random**. With a random split, the model would
train on 14 March and be tested on 15 March of the same year. Neighbouring days
are highly correlated, so that would inflate the scores. Forecasting means
predicting a future the model has never seen, and a time split measures
exactly that. It also tests whether the model still works after years of
climate drift (A's DeepChecks drift report).

## Regression experiments

**Task:** forecast tomorrow's daily irradiance (kWh/m²/day) for any of the 30
cities. **Metrics:** RMSE (main; penalises big misses, which are the costly ones
for a household), MAE and R².

**Models compared:**
1. **Persistence** (baseline 1): tomorrow = today.
2. **Climatology** (baseline 2): tomorrow = the city's training-years average for
   that calendar day (smoothed over ±7 days).
3. **Ridge regression** with standard scaling fitted on training years only;
   alpha ∈ {0.1, 1, 10, 100}.
4. **LightGBM** gradient-boosted trees; grid over learning rate {0.05, 0.1},
   leaves {31, 127}, trees {300, 1000} (8 models).

**Results** (`reports/results.csv`):

| Model | Train RMSE | Val RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|---|
| Persistence | 0.992 | 1.046 | 1.038 | 0.663 | 0.608 |
| Climatology | 0.910 | 1.046 | 1.088 | 0.757 | 0.569 |
| Ridge (α = 0.1) | 0.828 | 0.887 | 0.893 | 0.622 | 0.710 |
| **LightGBM** (lr 0.05, 31 leaves, 1000 trees) | 0.738 | **0.866** | **0.880** | **0.593** | **0.718** |

**Chosen model: LightGBM.** It cuts validation RMSE by **17.2%** compared with
persistence (15.2% on the test years) and beats Ridge by 2.4%. Mean daily
irradiance in the test years is 5.1 kWh/m²/day, so a test RMSE of 0.88 is an
error of roughly 17%.

**Why persistence is a hard baseline to beat.** Weather comes in spells: a clear
day is usually followed by another clear day. Simply repeating today already
explains about 60% of the variance (R² 0.60). Climatology does slightly *worse*
on the test years, because it only knows the long-term average and not today's
weather. The models win by combining both: the lags carry the current spell,
and the season and top-of-atmosphere features carry the long-term average.

**Why LightGBM beat Ridge, but only by 2%.** LightGBM's top features by gain
are today's irradiance (62%), the 7-day mean (24%), the 30-day mean (4.5%) and
top-of-atmosphere irradiance (3%). These relationships are close to linear, so
Ridge already captures most of the signal. Trees add the non-linear parts:
irradiance is capped by the clear-sky ceiling, and cloud matters differently by
season and place. Neither model can foresee a front that arrives tomorrow with
no trace in today's data, and that unforeseeable part is where the remaining
error sits.

## Overfitting and underfitting

Figure: `train_vs_validation.png`, table `overfitting.csv`, grid
`reports/regression_grid.csv`.

| LightGBM setting | Train RMSE | Val RMSE | Gap |
|---|---|---|---|
| lr 0.05, 31 leaves, 300 trees | 0.783 | 0.868 | 0.085 |
| lr 0.05, 31 leaves, 1000 trees (chosen) | 0.738 | 0.866 | 0.128 |
| lr 0.05, 127 leaves, 1000 trees | 0.610 | 0.870 | 0.260 |
| lr 0.1, 127 leaves, 1000 trees | 0.512 | 0.880 | 0.369 |

- **Bigger trees overfit.** Going from 31 to 127 leaves and from 300 to 1000
  trees pushes training error from 0.78 down to 0.51, but validation error gets
  *worse* (0.868 → 0.880). The extra capacity memorises 1984–2018 weather noise
  that does not repeat.
- **Ridge slightly underfits.** Its train and validation errors are close
  (0.828 vs 0.887), and alpha has no effect: with 382k rows and 30 features
  there is nothing to regularise. Its limit is the linear form, not variance.
- **Validation to test is stable** (0.866 → 0.880 for LightGBM), so the
  validation years were not over-tuned.
- Climatology's test error (1.088) is worse than its validation error (1.046).
  That baseline is fixed to 1984–2018 averages, and the most recent years have
  drifted furthest from them. This matches A's drift findings.

## Error analysis

**By month** (figure `error_by_month.png`, table `error_by_month.csv`, test
years):

| | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RMSE | 0.68 | 0.96 | 1.10 | 1.15 | 1.10 | 0.92 | 1.02 | 1.03 | 0.64 | 0.58 | 0.46 | 0.51 |
| RMSE ÷ mean sun | 20% | 23% | 21% | 19% | 16% | 14% | 18% | 19% | 11% | 12% | 12% | 16% |

We expected the monsoon to be hardest. The data says otherwise:
- In **absolute** terms, **spring (Mar–May)** has the largest errors. Western
  disturbances bring sudden cloudy days to the north, and in spring the sun is
  strong, so each cloudy day causes a big drop.
- In **relative** terms, **winter (Jan–Feb)** is hardest (20–23% of the mean),
  because fog and western disturbances arrive with little warning in the
  previous days' data.
- The **monsoon (Jul–Aug)** is in the middle (18–19%): cloudy, but cloudy for
  weeks at a time, which the lags and rolling means capture.
- **Post-monsoon (Sep–Nov)** is easiest (11–12%): long settled spells of clear
  sky.

LightGBM beats both baselines in **every month**.

**By city** (figure `error_by_city.png`, table `error_by_city.csv`):
- Easiest: the dry south. Nawabshah, Larkana, Sukkur and Jacobabad have an RMSE
  of about 0.61, and the coast and desert west are similar (Nokkundi, Hyderabad,
  Turbat, Gwadar, Karachi).
- Hardest: the mountains and the monsoon-heavy north-east, with an RMSE of
  1.08–1.20 (Skardu, Gilgit, Abbottabad, Muzaffarabad, Chitral, Islamabad,
  Mirpur, Mingora, Sialkot). Mountain weather changes fast, and NASA POWER's ~50 km grid
  averages valleys and peaks together.
- LightGBM beats persistence in **all 30 cities**, by 8.5% (Skardu) to 19.5%
  (Sialkot). The gain is largest where weather comes in long spells the lags
  can see (the monsoon north-east: Sialkot, Mingora, Muzaffarabad). It is
  smallest in high mountains (Skardu), where weather changes within hours, and in the
  south-west and Thar (Karachi, Gwadar, Mithi), where days are uniform and persistence is
  already close to its best.

**Predicted vs actual, Lahore 2024** (`predicted_vs_actual.png`): the forecast
follows the seasonal curve and multi-day spells closely. Its misses are the
sharp one-day dips, such as a single stormy or foggy day. It sees them a day
late, which is expected, since nothing in today's data announces them.

## Model versioning

`src/solarsense/registry.py` keeps every model the pipeline promotes:

- `models/<name>_v<N>.joblib`: the model, a scikit-learn Pipeline that picks its
  own feature columns, so the API can pass the feature row straight in.
- `models/metadata.json`: for every version, its metrics, when it was saved, and
  which version is current. Rejected candidates are logged with the reason
  (e.g. "val_rmse 0.8678 did not beat v1 (0.8658)").
- `save_if_better(model, name, metrics)` promotes a new model **only if it
  beats the current one on validation**: lower `val_rmse` for regression,
  higher `val_f1` for C's classifier, higher `silhouette` for clustering. The
  monthly Prefect retrain can therefore never replace a good model with a
  worse one.
- `load_latest(name)` is what D's API calls at start-up.

**Generation helper** (`src/solarsense/energy.py`): converts a forecast into
electricity, kWh/day = irradiance × kWp × 0.78. The 0.78 performance ratio
covers heat, dust, wiring and inverter losses. C's sizing and D's API both use
this one function, so the numbers agree everywhere.

## Forecasting the real tomorrow (live models)

The API forecasts the real tomorrow in Pakistan time, every day. NASA POWER
alone cannot do that, because it publishes late (checked for Lahore on
16 Dec 2026):

| NASA input | Latest day available | Days behind |
|---|---|---|
| Irradiance (the target) | 11 Dec | 5 |
| Temperature, humidity | 13 Dec | 3 |
| Clear-sky irradiance | 30 Nov | 16 |
| Cloud amount, clearness index | 29 Sep | 78 |

**Options tested.** A direct 6-day-ahead model on NASA data alone (the gap from
NASA's newest day to tomorrow) has a test RMSE of 1.067, against 1.099 for the
long-term average: almost no skill. So the missing recent days are filled from
**Open-Meteo** (free, no key, one request for all 30 cities). Over the last
3 months in Lahore its daily irradiance follows NASA closely (correlation 0.965,
typical difference 0.31 kWh/m²) and so does temperature (0.975). Humidity does
not (+16 points), and NASA's cloud amount is too late to use.

**How it works** (`src/solarsense/live.py`, refreshed by the API every 3 hours):

1. Download NASA's last 120 days and Open-Meteo's last 100 days up to today.
2. Per city, fit a correction on the days both have: irradiance ratio
   (0.82 Skardu to 1.12 Sialkot) and temperature offset (up to −15 °C in the
   mountains, where NASA's grid cell sits far higher than the town).
3. NASA values always win; corrected Open-Meteo fills only the days NASA has
   not published; the clearness index of a filled day is derived like A's
   pre-2001 values (irradiance ÷ top-of-atmosphere irradiance).
4. The **live models** forecast tomorrow from those 30 days.

**Live models** (`src/solarsense/train_live.py`): the chosen settings of the
evaluated models, same split, on 20 of the 30 features (cloud and humidity
lags and rolling means removed). The evaluated models and their results above
are unchanged.

| Model | Inputs | Validation | Test |
|---|---|---|---|
| Regression, evaluated (LightGBM) | 30 | RMSE 0.866 | RMSE 0.880 |
| Regression, live (LightGBM) | 20 | RMSE 0.892 | RMSE 0.909 |
| Low-sun, evaluated (Random Forest) | 30 | F1 0.450 | F1 0.425 |
| Low-sun, live (Random Forest, threshold 0.61) | 20 | F1 0.425 | F1 0.398 |

The live regression is still 14.7% better than persistence on validation.
Losing cloud costs the low-sun warning about 0.03 F1; its test PR-AUC (0.359)
is still 3.5× the no-skill rate (0.104).

**Replay of the live setup.** For each day from 30 Oct to 10 Dec 2026, the model
saw NASA only up to 5 days earlier plus corrected Open-Meteo after that, and
forecast the next day (857 city-days where NASA's own inputs also existed):

| Inputs | RMSE (kWh/m²/day) |
|---|---|
| Live model, all-NASA inputs (not possible in real time) | 0.689 |
| Live model, NASA + Open-Meteo (what the API does) | 0.708 |
| Persistence on NASA's "today" | 0.801 |
| Persistence on Open-Meteo's "today" | 0.721 |

Filling the last days costs about 3% accuracy. The live forecast beats
persistence on NASA data by 12%, but beats persistence on the same filled
inputs by only 2% in this short window. Late autumn is the easiest season, so
42 days are not enough to judge; the test-year numbers above remain the main
evaluation.

**Fallbacks.** If NASA fails, Open-Meteo fills every recent day without the
correction. If Open-Meteo fails, the last good data is kept. With no live data,
the evaluated models answer from the bundled history (`"mode": "archive"`).
A city is used live only if all 30 recent days have every input.

## Testing (Member B)

- `tests/test_features.py`: lag and target alignment, no future information,
  no cross-city leakage, missing days, the shared split, prediction rows for the
  API.
- `tests/test_registry.py`: versioning, promote-only-if-better for both metric
  directions, rejected-attempt logging, clear errors.
- `tests/test_regression.py`: baselines, the generation helper, and on A's
  real fixtures: **the trained model must beat persistence**, predictions must
  be physically sensible, and the `train()` interface the Prefect flow calls.
- CI smoke run: `python -m solarsense.train_regression --smoke` trains every
  model family on the fixtures in a few seconds.
- `tests/test_live.py`: live features drop cloud and humidity; the correction
  recovers a known ratio and offset and stays in bounds; NASA values win and
  Open-Meteo fills only the gap up to today; a city missing a day is not used;
  "today" is Pakistan time; Open-Meteo units; a NASA outage; live models train
  and load through the registry. No network: downloads are faked.
- `tests/test_api.py`: live forecasts are dated the real tomorrow; a city
  without full live data falls back to the archive; custom history uses the
  evaluated model.

## Limitations and future work

- The target is NASA's satellite estimate for a ~50 km cell, not what a rooftop
  meter reads. Panel output also depends on tilt, shading and temperature.
- The model only sees the city's own past. Adding numerical weather forecasts
  (e.g. tomorrow's predicted cloud cover) is the obvious next step to catch the
  sudden fronts it now misses.
- The model is trained once on 1984–2018. Refitting on train + validation
  before the final test, or a sliding window, would follow climate drift.
- Hourly data would allow intra-day forecasts for battery scheduling.

## Viva points

- **Why split by time?** Forecasting is about the future. A random split leaks
  neighbouring days and overstates accuracy.
- **Why is persistence hard to beat?** Weather comes in spells, and repeating
  today already explains about 60% of the variance.
- **What does lag 1 mean?** The value on the day the forecast is made, one day
  before the target day.
- **Why did LightGBM beat Ridge, and why only by 2%?** The main signal (today
  plus the recent average plus the solar ceiling) is nearly linear. Trees add
  the non-linear caps and the season-by-place interactions.
- **How is the forecast for the real tomorrow?** NASA is 5 days late, so the
  API fills the gap with Open-Meteo, corrected per city onto NASA's scale, and
  uses live models without cloud and humidity (cloud is 11 weeks late).
- **How does the registry stop a bad model shipping?** A new version is promoted
  only if it beats the current one on validation; otherwise it is logged as
  rejected and the API keeps serving the old one.
