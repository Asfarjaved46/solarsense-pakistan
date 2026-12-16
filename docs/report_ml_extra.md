# Report sections: dimensionality reduction, recommendation and association rules

The brief asks for seven ML tasks in one workflow. Regression, classification,
time series and clustering are covered in the reports of Members B and C. This
section covers the other three. All three run as stages of the same Prefect flow
(`flows/retrain.py`), are versioned in the same registry, and are served by
the API. Numbers below are from the full data: 30 cities, 460,230 clean
city-days, 1984–2025.

## Dimensionality reduction (PCA)

**Problem.** Each city is described by C's 17 solar-climate features: 12
monthly mean irradiance values, the annual mean, year-to-year variability,
the low-sun share, the monsoon dip and the summer temperature. The 12 monthly
values move together, so the table is highly redundant. Distances measured on
17 correlated features over-weight "sunniness", which is counted 13 times.

**Method.** `solarsense.dimensionality`: StandardScaler, then PCA, keeping the
fewest components that explain at least 90% of the variance.

**Result.** 17 features → **3 components, 94.6% of the variance**.

| Component | Variance | Strongest features | Meaning |
|---|---|---|---|
| PC1 | 64% | April, January and annual mean irradiance (all +) | overall sunshine |
| PC2 | 23% | June, July and August irradiance (all +) | how sunny the monsoon season stays |
| PC3 | 7% | year-to-year variability (+), summer temperature (−) | how reliable the sun is from year to year |

Figure: `reports/pca_city_map.png` (cities on PC1 vs PC2, coloured by C's
zones). The three zones separate along PC1, from the cool north (Skardu,
Gilgit, Chitral) to the high-sun south-west. PC2 splits Balochistan (Quetta,
Nokkundi: a sunny monsoon season) from Punjab and Sindh, where the monsoon
cuts the summer sun. Tables: `pca_explained_variance.csv`, `pca_loadings.csv`,
`pca_city_map.csv`.

## Recommendation system: "cities like yours"

**Problem.** A household or installer wants to learn from places with the same
sun: how systems perform there and which designs work. A user whose town is
not one of the 30 cities also needs to know whether the nearest listed city is
a good stand-in.

**Method.** `solarsense.train_recommender`: a content-based recommender. Each
city is a point in the 3-D PCA space above, and the recommendations for a city
are its K = 3 nearest neighbours (Euclidean distance). Similarity is reported as
1 − d / d_max, so 1 means the same climate and 0 the least alike pair in
Pakistan. The served model is the `recommender` entry in the registry, at
`GET /recommend/similar-cities/{city}`, and on the customer page ("Cities with
a similar solar climate").

**Evaluation (on years the model never saw).** The recommender was fitted on
1984–2018 only. For 2019–2025, the error is the RMSE between a city's monthly
sunlight profile and each recommended city's profile:

| | Monthly-profile RMSE, 2019–2025 (kWh/m²/day) |
|---|---|
| Recommended cities (top 3) | **0.253** |
| Random other city (baseline) | 0.703 |
| **Improvement over random** | **64%** (`skill_vs_random` = 0.641) |

`neighbour_stability` = 0.744: refitting on 2019–2025 alone keeps, on average,
74% of each city's top-3. The recommendations reflect lasting climate, not a
few unusual years.

Examples: Lahore → Faisalabad, Dera Ismail Khan, Dera Ghazi Khan. Karachi →
Mithi, Hyderabad, Gwadar. Quetta → Nokkundi, Sibi, Khuzdar. Every city:
`reports/recommendations.csv`.

**Limitation.** It recommends cities, not products. There is no user-feedback
data (ratings, installs) for collaborative filtering. That would be the next
step once real households use the app.

## Association rules: weather patterns behind low-sun days

**Problem.** C's classifier says *whether* tomorrow is likely to be a low-sun
day. Association rules say *which weather situations* go with low-sun days,
in a form people can read and check.

**Method.** `solarsense.train_association`, Apriori written from scratch (about
60 lines, tested):

- Every city-day is a "basket" of yes/no items:
  - season: winter, spring, monsoon or autumn
  - cloud, humidity or wind above that city-month's 75th percentile
  - cooler than that city-month's 25th percentile
  - rain ≥ 1 mm, heavy rain ≥ 10 mm
  - yesterday was a low-sun day
- The consequent is `low_sun`: sunlight below 70% of the city-month normal,
  the same definition as C's classifier.
- Thresholds are "relative to the same city and month", so rules describe
  weather situations, not geography. They come from the training years only.
- Kept rules: support ≥ 0.5% of city-days, confidence ≥ 30%, lift ≥ 1.5.
  A rule is dropped when a simpler rule (fewer conditions) is at least as
  confident.
- Mined on 1984–2018, then **re-measured on 2019–2025**.

**Result.** 56 rules. Base rate of low-sun days: 7.6% (1984–2018). Mean
confidence on the holdout years 56%, mean holdout lift 5.4.

| If … | Confidence (1984–2018) | Lift | Confidence (2019–2025) |
|---|---|---|---|
| heavier clouds + rain + winter | 74% | 9.7 | 86% |
| heavier clouds + yesterday low-sun + winter | 70% | 9.1 | 78% |
| heavier clouds + yesterday low-sun + rain | 66% | 8.7 | 74% |
| yesterday low-sun + rain + winter | 64% | 8.5 | 70% |
| heavier clouds + heavy rain + higher humidity | 64% | 8.5 | 70% |

All rules: `reports/association_rules.csv`. Plain-language version:
`GET /insights/low-sun-patterns`.

**Observations.**
- **Low-sun days persist**: "yesterday was a low-sun day" appears in most of
  the strongest rules. This is the same weather-spell effect that makes
  persistence a hard baseline for B's regression, found here by a completely
  different method.
- **Winter cloud and rain is the strongest situation**, not the monsoon. A
  likely reason: winter skies in most of Pakistan are usually clear, so an
  unusually cloudy, rainy winter day falls furthest below that month's normal
  (not tested here).
- **Low-sun days are becoming more common**: 7.6% of city-days in 1984–2018,
  10.5% in 2019–2025. That is why holdout confidence is *higher* than training
  confidence. It is worth watching in the monthly retrains; haze and smog are
  a plausible cause, not tested here.

**Limitation.** Rules show association, not cause. The items are relative to
each city's own climate, so a rule says "unusually cloudy for this place and
month", not an absolute cloud level.

## How the three fit in the system

```
clean data ─► PCA (3 components) ─► recommender (neighbours in PCA space) ─► registry ─► API + customer page
          └─► baskets of weather items ─► Apriori rules ─► holdout check ─► registry ─► API
```

| Registry name | Promoted when | Why that metric |
|---|---|---|
| `recommender` | `holdout_profile_rmse` is lower | recommendations should match reality on unseen years |
| `association` | `holdout_mean_lift` is higher | rules should stay strong on unseen years |

Tests: `tests/test_ml_extra.py` covers:
- PCA keeps the fewest components and collapses perfectly correlated features
- the recommender pairs same-climate cities, never recommends a city to itself, and beats random
- Apriori support and pruning are correct
- confidence, lift and the redundancy filter are correct
- basket thresholds come from training years only

API tests in `tests/test_api.py` cover the two new endpoints.
