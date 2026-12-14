# SolarSense Pakistan API image (Member D)
#
# Multi-stage build:
#   1. builder - installs the runtime packages into a virtual environment
#   2. runtime - a clean python:3.11-slim with only that environment, the code
#                and the trained models; no compilers, pip cache or build files
#
# The models are not in git: CI trains them (python flows/retrain.py) before
# `docker build`, so models/*.joblib exist in the build context. Locally, run
# the training first, or the API refuses to start (see api/main.py).
#
#   docker build -t solarsense-api .
#   docker run -p 8000:8000 solarsense-api      ->  http://localhost:8000/docs

# ---------- stage 1: build the Python environment ----------
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements-api.txt /tmp/requirements-api.txt
RUN pip install -r /tmp/requirements-api.txt \
    # drop test suites and caches that ship inside some wheels
    && find /opt/venv -type d \( -name tests -o -name __pycache__ \) -prune -exec rm -rf {} +

# ---------- stage 2: the runtime image ----------
FROM python:3.11-slim AS runtime

# LightGBM needs the OpenMP runtime; nothing else is installed
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    SOLARSENSE_DATA_DIR=/app/data \
    SOLARSENSE_MODELS_DIR=/app/models \
    PORT=8000

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
# Only what the API needs: its code, the solarsense package, the models and
# two small data files (city list, latest 60 days for forecasts).
COPY api ./api
COPY src ./src
COPY models ./models
COPY data/cities.csv ./data/cities.csv
COPY data/serving ./data/serving

# run as a normal user, not root
RUN useradd --create-home --uid 10001 solarsense && chown -R solarsense /app
USER solarsense

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/health', timeout=4)"

# Render (and similar hosts) set $PORT; default 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
