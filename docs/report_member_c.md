# Report sections: Member C (classification, clustering and sizing)

Draft text for the team report. Every number comes from running Member C's
stages on the full 30-city NASA POWER dataset (`reports/results.csv`,
`reports/classification_grid.csv`, `reports/clustering_k_selection.csv`,
`reports/figures/classification/`, `reports/figures/clustering/`).

## Low-sun warning classification

**Task:** predict whether tomorrow will be a **low-sun day** for a city so a
household can charge its battery from the grid ahead of time or defer heavy
appliances.

**Relative label definition (no leakage).** Using the training years only
(`1984–2018`, 382,620 rows), we compute each city and calendar month's mean
next-day irradiance. A day is labelled `1` (low-sun) if tomorrow's irradiance
falls below **70%** of that city-month normal, and `0` otherwise. Validation
(`2019–2022`) and test (`2023–2025`) labels are scored against those fixed
training norms.

- **Class imbalance.** Across all 30 cities, only **7.6%** of training days
  (and **10.4%** of test days) are low-sun, ranging from **2.7%** in Nawabshah
  and **3.1%** in Gwadar to **17.4%** in Gilgit and **19.4%** in Skardu
  (`low_sun_by_city.png`). Because normal days dominate (~90%), **accuracy** is
  misleading: predicting "normal" every day already scores ~90% while missing
  every storm. We therefore evaluate with **F1** (harmonic mean of precision
  and recall) and **PR-AUC** (`average_precision_score`).

**Models compared** (on Member B's 30 features and shared time split):
1. **Logistic Regression** (baseline): `StandardScaler` +
   `LogisticRegression(class_weight="balanced")`.
2. **Random Forest** (improved): `RandomForestClassifier(class_weight="balanced")`
   across an 8-point grid (`n_estimators` ∈ {50, 100}, `max_depth` ∈ {12, 20},
   `min_samples_leaf` ∈ {10, 30}).

For every candidate, the probability decision threshold is tuned on the
validation years (`0.10–0.90`) to maximise validation F1 (`threshold_tuning.png`),
then held fixed on the test years (`2023–2025`).

**Results** (`reports/results.csv`):

| Model | Threshold | Val Precision | Val Recall | Val F1 | Val PR-AUC | Test Precision | Test Recall | Test F1 | Test PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.68 | 0.352 | 0.586 | 0.440 | 0.386 | 0.326 | 0.526 | 0.402 | 0.341 |
| **Random Forest** (100 trees, depth 20, min leaf 30) | **0.59** | **0.375** | 0.563 | **0.450** | **0.408** | **0.362** | 0.515 | **0.425** | **0.379** |

**Chosen model: Random Forest.** It beats Logistic Regression on validation F1
(**0.450** vs 0.440) and test F1 (**0.425** vs 0.402), achieves **PR-AUC 0.379**
on test (3.6× the 0.104 no-skill base rate; `pr_curve.png`), and reduces false
alarms on test from 3,729 to 3,116 (`confusion_matrices.png`). Smaller leaf
minimums (`min_samples_leaf=10`) pushed training F1 to 0.679 while slightly
hurting validation F1 (0.445–0.448), so `min_samples_leaf=30` was chosen for
better generalisation (`reports/classification_grid.csv`).

### Weather patterns behind bad solar days

Permutation importance on test F1 (`importance.png`, `feature_importance.csv`)
and mean feature comparisons (`weather_findings.csv`) reveal four clear patterns
behind low-sun warnings:

1. **Heavy cloud cover today is the strongest signal.** `CLOUD_AMT_lag1` causes
   the largest F1 drop when permuted (**0.126**), ahead of `ALLSKY_KT_lag1`
   (**0.068**) and `ALLSKY_SFC_SW_DWN_lag1` (**0.053**). Before a low-sun day,
   cloud cover averages **69.6%** versus **35.5%** before a normal day (+34.1 pp),
   and the 7-day cloud mean sits at **53.7%** versus **37.3%**.
2. **Rising cloud and humidity over 3 days signal incoming fronts.** Over the
   3 days leading into a low-sun day (`lag1 - lag3`), cloud cover rises by
   **+16.4 percentage points** (vs **−1.9 pp** on normal days) while relative
   humidity climbs **+4.0 pp** (vs **−0.5 pp**), reaching **57.2%** vs **46.2%**.
3. **Lower atmospheric clearness and dimmed sunlight persist into tomorrow.**
   Today's clearness index (`ALLSKY_KT_lag1`) averages **0.451** before a
   low-sun day vs **0.606** on normal days, and today's irradiance averages
   **3.86** vs **5.28 kWh/m²/day**.
4. **Northern mountains and monsoon foothills face 5–7× more low-sun days than
   the arid south.** Skardu (19.4%), Gilgit (17.4%), Chitral (15.2%), and
   Abbottabad/Muzaffarabad (15.0%) experience frequent weather fronts and winter
   cloud, whereas Nawabshah (2.7%), Gwadar (3.1%), and Hyderabad (3.2%) rarely
   dip below 70% of normal.

## Solar-climate zones (clustering)

**City feature table** (`src/solarsense/train_clustering.py`): each of the 30
cities is summarised across 1984–2025 into 17 standardised features: 12 monthly
mean irradiance values, annual mean irradiance, year-to-year standard deviation,
low-sun day share, monsoon dip (`Jul–Aug mean - annual mean`), and summer
(`Jun–Aug`) mean 2 m temperature.

**Choosing k.** K-Means (`n_init=10`) was evaluated for `k = 2..7` using
silhouette score and inertia (`k_selection.png`,
`reports/clustering_k_selection.csv`), with Ward Agglomerative clustering as a
comparison:

| k | K-Means Silhouette | K-Means Inertia | Agglomerative Silhouette | ARI (K-Means vs Agglom.) |
|---|---|---|---|---|
| 2 | 0.399 | 269.5 | 0.404 | 0.867 |
| **3** | **0.405** | **179.5** | 0.357 | 0.764 |
| 4 | 0.393 | 125.7 | 0.376 | 0.717 |
| 5 | 0.382 | 98.4 | 0.389 | 0.959 |
| 6 | 0.403 | 75.6 | 0.413 | 0.835 |
| 7 | 0.405 | 63.0 | 0.424 | 0.901 |

We select **k = 3** (`silhouette = 0.405`): it achieves the joint-highest
K-Means silhouette score right at the clear elbow bend in inertia (269.5 →
179.5 → 125.7) and yields three physically distinct, contiguous solar-climate
regions (`zone_map.png`, `zone_profiles.png`, `zone_summary.csv`):

| Zone | Cities (n) | Mean GHI (kWh/m²/day) | Low-sun share | Summer T2M (°C) | Profile |
|---|---|---|---|---|---|
| **0 · Cool north, seasonal mountains** | 3 (Chitral, Gilgit, Skardu) | **4.55** | **18.0%** | **11.3** | Steepest winter–summer swing (1.9–2.6 in Jan to 6.5–7.0 in Jun/Jul), highest inter-annual variance (0.183), frequent cloud fronts |
| **1 · High sun, hot arid plains** | 14 (Gwadar, Hyderabad, Jacobabad, Karachi, Khuzdar, Larkana, Mithi, Nawabshah, Nokkundi, Quetta, Sibi, Sukkur, Turbat, Zhob) | **5.71** | **4.0%** | **32.6** | Highest year-round sunlight (3.8–4.5 even in winter), minimal low-sun risk; coastal Karachi/Mithi show a mild Jul–Aug sea-breeze cloud dip |
| **2 · Moderate sun, seasonal climate** | 13 (Abbottabad, Bahawalpur, D.G. Khan, D.I. Khan, Faisalabad, Islamabad, Lahore, Mingora, Mirpur, Multan, Muzaffarabad, Peshawar, Sialkot) | **5.01** | **10.1%** | **32.3** | Strong May–Jun peak followed by a clear Jul–Aug monsoon step-down and winter fog in the plains/foothills |

## Household system sizing

`src/solarsense/sizing.py` (`size_system(monthly_kwh, city, roof_m2, needs_backup)`)
combines household electricity usage and roof constraints with each city's
42-year climate statistics (`city_stats.json` / clustering model) and Member B's
generation helper (`solarsense.energy`, performance ratio = **0.78**):

1. **System size (kWp):**
   `uncapped_kwp = (monthly_kwh / 30) / (city_mean_ghi × 0.78)`.
2. **Roof area cap:** capped at `roof_m2 / 6.0` (6 m² per kWp for tilt spacing
   and walkways).
3. **Panel count:** using standard **550 Wp (0.55 kWp)** residential panels
   (`floor(kwp / 0.55)` when roof-capped so modules fit physically; `round`
   otherwise).
4. **Battery recommendation:** recommended when the household needs outage
   backup **or** lives in a city whose low-sun day share is **≥ 10%**
   (`LOW_SUN_BATTERY_THRESHOLD = 0.10`, calibrated from the real 30-city
   distribution of 2.7%–20.5% to flag the top third of variable monsoon-foothill
   and mountain cities: Peshawar, Sialkot, Islamabad, Mirpur, Mingora,
   Abbottabad, Muzaffarabad, Chitral, Gilgit, Skardu). Storage is sized for
   evening use (40% of daily demand at 80% usable depth of discharge):
   `battery_kwh = (daily_kwh × 0.40) / 0.80`.

**Why net billing favours sizing for self-use (not oversizing).** Under
Pakistan's shift from 1-for-1 net metering toward lower net-billing export
tariffs, kWh exported to the grid are credited well below the retail import rate.
Oversizing a rooftop array just to export surplus midday energy therefore has a
much longer payback than sizing to match the household's actual monthly
consumption (and pairing moderate arrays with battery storage in cloudy/outage-prone
cities to shift daytime sun into evening peak hours).

## Testing (Member C)

- `tests/test_classifier.py`: no-leakage training-only city-month thresholds,
  threshold tuning maximising F1, class imbalance (< 35%) and F1 floor
  (`≥ 0.40`) on real fixtures, `predict_low_sun()` API interface, and Prefect
  `train()` contract.
- `tests/test_clustering.py`: 17-column city feature table, recovery of
  distinct synthetic solar regimes, `get_zone()` lookup and error handling, and
  smoke run on real fixtures.
- `tests/test_sizing.py`: kWp and panel-count maths, 6 m²/kWp roof cap,
  battery trigger (backup flag and low-sun threshold), evening storage sizing,
  and input validation.

## Viva points

- **Why F1 and not accuracy?** Low-sun days are only 7.6% of training days
  (10.4% of test days). A trivial "always normal" model gets ~90% accuracy with
  zero utility; F1 balances catching actual low-sun days (recall) against
  avoiding false battery-charging alarms (precision).
- **Why is the 70% threshold relative to each city and month?** A winter day of
  2.8 kWh/m²/day in Skardu is normal for January, whereas 2.8 in Karachi or in
  June is a severe anomaly. Scaling to 70% of each `(city, month)` training mean
  detects unexpected cloudy drops relative to local expectations.
- **How was k chosen?** K-Means over `k = 2..7` peaked in silhouette score at
  `k = 3` (0.405) right at the elbow of the inertia curve (269.5 → 179.5 →
  125.7), separating Pakistan cleanly into arid plains, seasonal monsoon plains,
  and cool northern mountains.
- **Why is sizing rules-based, not a learned model?** System capacity, roof
  geometry, and battery storage follow deterministic physics and engineering
  constraints (irradiance × kWp × 0.78, 6 m²/kWp, evening load ÷ DoD); rules are
  transparent, auditable, and guarantee physical bounds.
