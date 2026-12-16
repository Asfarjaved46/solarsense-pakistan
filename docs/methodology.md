# Methodology flow

GitHub renders this diagram automatically. For the report, open this file on
GitHub and screenshot it, or paste the code into https://mermaid.live and
export a PNG.

```mermaid
flowchart TD
    subgraph A["Member A · data and orchestration"]
        C[cities.csv<br/>30 cities, all provinces + GB + AJK]
        I[ingest.py<br/>NASA POWER daily API, 1984–2025<br/>3 retries, cached per city]
        V[validate.py<br/>-999 → missing · fill gaps ≤ 3 days<br/>range, duplicate, date, missing-share checks]
        Q[DeepChecks<br/>integrity gate · drift report]
    end

    subgraph B["Member B · features and regression"]
        F[features.py<br/>lags, rolling means, season, location<br/>time split 1984–2018 / 2019–22 / 2023–25]
        R[Regression<br/>persistence & climatology baselines<br/>Ridge vs LightGBM]
        G[registry.py<br/>save only if better]
    end

    subgraph Cm["Member C · classification, clustering, sizing"]
        K[Low-sun classifier<br/>LogReg vs Random Forest]
        Z[Solar zones<br/>K-Means on yearly sunlight profiles]
        S[sizing.py<br/>kWp + battery advice]
    end

    subgraph X["Dimensionality reduction, recommendation, association"]
        PCA[PCA<br/>17 city features → 3 components, 95% of variance]
        REC[Recommender<br/>cities like yours: neighbours in PCA space]
        AR[Association rules<br/>Apriori: weather patterns → low-sun day]
    end

    subgraph D["Member D · API and DevOps"]
        API[FastAPI service]
        DK[Docker image]
        CI[GitHub Actions CI/CD]
    end

    C --> I --> V --> Q --> F
    F --> R & K
    V --> Z
    V --> PCA --> REC
    V --> AR
    R & K & Z & REC & AR --> G
    G --> API
    R & K & Z --> S --> API
    API --> DK --> CI
    P{{Prefect flow · monthly schedule<br/>Discord alert on success / failure}} -.orchestrates.-> I & V & Q & F & R & K & Z & PCA & REC & AR & G
```

## Stage by stage

| # | Stage | Owner | Output |
|---|-------|-------|--------|
| 1 | Choose locations | A | `data/cities.csv` |
| 2 | Ingest NASA POWER | A | `data/raw/<city>.parquet` |
| 3 | Validate and clean | A | `data/clean/clean.parquet`, `reports/data_quality.json` |
| 4 | Engineer features | B | `data/features/features.parquet` |
| 5 | Regression (tomorrow's irradiance) | B | regression model |
| 6 | Classification (low-sun day) | C | classifier |
| 7 | Clustering (solar zones) | C | zone per city |
| 8 | System sizing | C | `sizing.py` |
| 8a | Dimensionality reduction (PCA of city climates) | — | `reports/pca_*.csv`, `pca_city_map.png` |
| 8b | Recommendation (cities like yours) | — | `recommender` model, `reports/recommendations.csv` |
| 8c | Association rules (low-sun patterns) | — | `association` model, `reports/association_rules.csv` |
| 9 | Versioning | B | `models/`, `metadata.json` |
| 10 | Prefect orchestration | A | `flows/retrain.py` |
| 11 | DeepChecks (A writes, D runs in CI) | A, D | `reports/deepchecks/*.html` |
| 12–14 | API, Docker, CI/CD | D | image on GHCR |
