# syntax=docker/dockerfile:1
# FloodSense API - CPU-only, slim, non-root.
# Build check runs in CI (docker build, no push).

# ---- builder: install dependencies into a venv ------------------------------
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /build
# CPU-only torch first (avoids the multi-GB CUDA wheel). torch>=2.6 (CVE-2025-32434).
RUN pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements-serve.txt ./
RUN pip install -r requirements-serve.txt -r requirements.txt

# ---- runtime ----------------------------------------------------------------
FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1     PATH="/opt/venv/bin:$PATH" PORT=8000     OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_THREADS=2
RUN useradd --create-home --uid 10001 floodsense
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY app ./app
COPY scripts/fetch_artifacts.py ./scripts/fetch_artifacts.py
# data/ is a volume mount point; model + graph are NOT baked in (see scripts/fetch_artifacts.py).
RUN mkdir -p data/raw data/graph data/logs && chown -R floodsense:floodsense /app
USER floodsense
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3     CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/v1/health' % os.environ.get('PORT','8000'), timeout=4)"]
# Fetch artifacts if ARTIFACT_URL is set (skipped when already present for the same sha256).
# A fetch failure is NON-fatal unless ARTIFACT_REQUIRED=1: the API still starts and /readyz
# reports not-ready. Behind a proxy set FORWARDED_ALLOW_IPS to the proxy address(es).
CMD ["sh", "-c", "python scripts/fetch_artifacts.py; exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips=\"${FORWARDED_ALLOW_IPS:-127.0.0.1}\" --timeout-graceful-shutdown 20"]
