# syntax=docker/dockerfile:1
# FloodSense API - CPU-only, slim, non-root. NOT verified by a build in the authoring environment.

# ---- builder: install dependencies into a venv ------------------------------
FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /build
# CPU-only torch first (avoids the multi-GB CUDA wheel), then PyG (pure python) and runtime deps.
RUN pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install torch-geometric==2.5.3 && pip install -r requirements.txt

# ---- runtime ----------------------------------------------------------------
FROM python:3.11-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" PORT=8000
RUN useradd --create-home --uid 10001 floodsense
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY app ./app
COPY scripts/fetch_artifacts.py ./scripts/fetch_artifacts.py
# data/ is a volume mount point; model + graph are NOT baked in (see scripts/fetch_artifacts.py).
RUN mkdir -p data/raw data/processed data/graph data/logs && chown -R floodsense:floodsense /app
USER floodsense
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/v1/health' % os.environ.get('PORT','8000'), timeout=4)"]
# Fetch artifacts if ARTIFACT_URL is set (no-op otherwise), then serve.
# Starts without artifacts; /readyz then reports not-ready.
CMD ["sh", "-c", "python scripts/fetch_artifacts.py && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
