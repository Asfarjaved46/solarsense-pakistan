# System architecture

GitHub renders the diagrams. For the report, screenshot them on GitHub or paste
the code into https://mermaid.live and export a PNG.

## Components

```mermaid
flowchart LR
    NASA[(NASA POWER<br/>daily API)]

    subgraph Pipeline["Training pipeline · Prefect flow (monthly + on every merge)"]
        I[ingest] --> V[validate] --> Q[DeepChecks<br/>integrity gate] --> F[features]
        F --> R[regression<br/>LightGBM]
        F --> K[low-sun classifier<br/>Random Forest]
        V --> Z[solar zones<br/>K-Means]
        R & K & Z --> REG[(model registry<br/>models/*.joblib)]
    end

    subgraph Image["Docker image · ghcr.io/asfarjaved46/solarsense-pakistan"]
        API[FastAPI service<br/>models loaded at startup]
        H[(latest 60 days<br/>per city)]
    end

    U([Household / app]) -- JSON or CSV --> API
    API -- forecast, warning, zone, system size --> U

    NASA --> I
    REG --> API
    V --> H --> API
    Pipeline -. Discord alert .-> D([Team Discord])
```

## CI/CD

```mermaid
flowchart TD
    PR[Pull request] --> T["test job<br/>ruff · validate fixtures · pytest<br/>(unit, ML, DeepChecks, API) · smoke training"]
    T -->|any failure| X[[merge blocked]]
    T -->|all pass + 1 review| M[merge to main]
    M --> T2[test job again]
    T2 --> RL["release job<br/>NASA data (cached) → Prefect flow → drift gate<br/>→ docker build → run container + call API"]
    RL -->|any failure| X2[[nothing is pushed or deployed]]
    RL --> P[push image to GHCR<br/>:latest and :sha-xxxxxxx]
    P --> DEP[Render deploy hook<br/>runs that exact image]
```

## One request, end to end

`POST /forecast/irradiance {"city": "Lahore", "kwp": 5}`

1. **Validation** (`api/schemas.py`): Pydantic checks the city is one of the 30
   and `kwp` is positive; otherwise 422 before any model runs.
2. **History** (`api/service.py`): the latest 30+ days for Lahore come from the
   bundled `data/serving/recent_history.csv` (or the caller's own `history`).
3. **Features** (B's `features_for_prediction`): lags, rolling means, season and
   location for the next day.
4. **Model** (B's LightGBM, already in memory): tomorrow's irradiance in kWh/m².
5. **Energy** (B's `irradiance_to_kwh`): × 5 kWp × 0.78 performance ratio = kWh.
6. **Response** with the forecast date, the data date it is based on and the model
   version; the middleware logs endpoint, status, time taken and model versions.
