"""
FloodSense - FastAPI application entry point.

Startup (no external HTTP calls, nothing blocks the event loop)
    1. Load the model via app.models.gnn.load_model (weights_only checkpoint)
    2. Load every city graph through app.data.graph_io (npz+json, no pickle)
    3. Optional Supabase client construction
Readiness is exposed separately at /api/v1/readyz (503 without model + graph).

Rate limiting : slowapi (limits from config / env)
CORS          : explicit origins from CORS_ORIGINS, no credentials
Errors        : generic 500 body + request id; details only in server logs
"""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

import app.config as config
from app.api.limiter import limiter
from app.api.routes import cities, health, predict, scenarios
from app.utils.logger import logger

PREFIX = "/api/v1"


def _load_model_sync():
    from app.models.gnn import load_model
    return load_model(str(config.MODEL_PATH))


def _supabase_sync():
    from app.db.supabase_client import get_client
    return get_client()


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.time()
    logger.info("FloodSense API starting")

    app.state.model = None
    if config.MODEL_PATH.exists():
        try:
            app.state.model = await asyncio.to_thread(_load_model_sync)
            logger.success(f"Model loaded from {config.MODEL_PATH}")
        except Exception as exc:  # noqa: BLE001
            logger.error(f"Model load failed: {type(exc).__name__}: {exc}")
    else:
        logger.warning(f"Model checkpoint not found at {config.MODEL_PATH}")

    from app.api.graph_store import load_all_graphs
    app.state.graphs = await asyncio.to_thread(load_all_graphs, config.GRAPH_DIR)
    app.state.city_models = {}
    for ck in sorted(config.GRAPH_DIR.glob("*.model.pt")):      # per-city checkpoints: <city>.model.pt
        try:
            from app.models.gnn import load_model
            app.state.city_models[ck.name[:-len(".model.pt")].lower()] = await asyncio.to_thread(load_model, str(ck))
            logger.success(f"City model loaded: {ck.name}")
        except Exception as exc:  # noqa: BLE001
            logger.error(f"City model {ck.name} failed to load: {type(exc).__name__}: {exc}")
    if not app.state.graphs:
        logger.warning("No city graphs loaded; /readyz will report not ready.")

    app.state.supabase = None
    if config.SUPABASE_URL:
        try:
            app.state.supabase = await asyncio.to_thread(_supabase_sync)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Supabase unavailable: {type(exc).__name__}")

    try:
        from app.api.deps import warm_up_app
        await asyncio.to_thread(warm_up_app, app)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Warm-up skipped: {type(exc).__name__}")

    logger.success(f"FloodSense API started in {time.time() - t0:.2f}s")
    yield
    logger.info("FloodSense API shutting down.")


def _error_response(request: Request, exc: Exception) -> JSONResponse:
    rid = getattr(request.state, "request_id", None) or uuid.uuid4().hex[:12]
    # Full detail stays server-side only.
    logger.opt(exception=exc).error(f"Unhandled error rid={rid} {request.method} {request.url.path}")
    resp = JSONResponse(
        status_code=500,
        content={"error": "internal_error", "detail": "Internal server error.", "request_id": rid},
    )
    resp.headers["X-Request-ID"] = rid
    return resp


def _rate_limited(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """429 in the same envelope as other errors, with Retry-After and request id."""
    rid = getattr(request.state, "request_id", None) or uuid.uuid4().hex[:12]
    retry = 60
    try:
        retry = max(1, int(exc.limit.limit.get_expiry()))
    except Exception:  # noqa: BLE001
        pass
    resp = JSONResponse(
        status_code=429,
        content={"error": "rate_limited", "detail": f"Rate limit exceeded: {exc.detail}. "
                 f"Retry in {retry}s.", "request_id": rid, "retry_after_s": retry},
    )
    resp.headers["Retry-After"] = str(retry)
    resp.headers["X-Request-ID"] = rid
    resp.headers["X-Disclaimer"] = "Research prototype; not for emergency decisions"
    return resp


def create_app(*, load_resources: bool = True) -> FastAPI:
    app = FastAPI(
        title="FloodSense API",
        description=(
            "Research prototype: graph-neural-network surrogate for drainage-network "
            "flood response. " + config.DISCLAIMER
        ),
        version=config.API_VERSION,
        lifespan=lifespan if load_resources else None,
        docs_url="/docs" if config.ENABLE_DOCS else None,
        redoc_url="/redoc" if config.ENABLE_DOCS else None,
        openapi_url="/openapi.json" if config.ENABLE_DOCS else None,
    )
    app.state.model = None
    app.state.city_models = {}
    app.state.graphs = {}
    app.state.supabase = None
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limited)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        # Drop `input`/`ctx` (may hold NaN or echo user data and is not JSON-safe).
        errs = [{"loc": list(e.get("loc", ())), "msg": str(e.get("msg", "")), "type": e.get("type", "")}
                for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errs})

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        return _error_response(request, exc)

    # Innermost: request id, disclaimer header, guaranteed generic 500.
    @app.middleware("http")
    async def _common(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex[:12]
        try:
            response = await call_next(request)
        except Exception as exc:  # noqa: BLE001
            response = _error_response(request, exc)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Disclaimer"] = "Research prototype; not for emergency decisions"
        return response

    app.add_middleware(SlowAPIMiddleware)
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
        expose_headers=["X-Request-ID", "X-Cache-Hit", "X-Cache-Age", "X-Disclaimer", "Retry-After"],
    )

    app.include_router(predict.router,   prefix=PREFIX, tags=["Prediction"])
    app.include_router(scenarios.router, prefix=PREFIX, tags=["Scenarios"])
    app.include_router(cities.router,    prefix=PREFIX, tags=["Cities"])
    app.include_router(health.router,    prefix=PREFIX, tags=["System"])

    @app.get("/", include_in_schema=False)
    def root():
        return {
            "service": "FloodSense API",
            "version": config.API_VERSION,
            "docs": "/docs" if config.ENABLE_DOCS else None,
            "health": f"{PREFIX}/health",
            "readyz": f"{PREFIX}/readyz",
            "disclaimer": config.DISCLAIMER,
        }

    return app


app = create_app()
