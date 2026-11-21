"""
GET /api/v1/health   informative, never blocks, never performs network I/O
GET /api/v1/readyz   200 only when a model and at least one graph are loaded
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.api.inference import model_status
from app.api.schemas import HealthResponse
from app.config import API_VERSION, SUPABASE_URL
from app.data.rainfall import rainfall_status

router = APIRouter()
_start_time = time.time()


@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    state = request.app.state
    model = getattr(state, "model", None)
    graphs = getattr(state, "graphs", None) or {}
    rs = rainfall_status()
    status = "healthy" if (model is not None and graphs and rs in ("ok", "unknown")) else "degraded"
    return HealthResponse(
        status=status,
        model_loaded=model is not None,
        model_status=model_status(model),
        graphs_loaded=len(graphs),
        rainfall_status=rs,
        rainfall_api_ok=None if rs == "unknown" else rs in ("ok", "degraded"),
        db_ok=bool(SUPABASE_URL) and getattr(state, "supabase", None) is not None,
        uptime_seconds=round(time.time() - _start_time, 1),
        version=API_VERSION,
    )


@router.get("/readyz")
def readyz(request: Request):
    state = request.app.state
    model = getattr(state, "model", None)
    graphs = getattr(state, "graphs", None) or {}
    ready = model is not None and len(graphs) > 0
    body = {
        "ready": ready,
        "model_loaded": model is not None,
        "graphs_loaded": len(graphs),
    }
    return JSONResponse(status_code=200 if ready else 503, content=body)
