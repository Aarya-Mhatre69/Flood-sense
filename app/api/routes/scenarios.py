"""
POST /api/v1/scenarios

Rainfall sweep. Aggregates are computed straight from the model's output
tensors in batched forward passes (no per-node response objects are built
unless include_nodes is requested, which is capped).
"""


import threading
import time
from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

import app.config as config
from app.api.deps import get_bundle, get_model
from app.api.inference import aggregates, model_status, run_model
from app.api.limiter import limiter, scenarios_limit
from app.api.schemas import (
    ScenarioNodeResult,
    ScenarioPrediction,
    ScenarioRequest,
    ScenarioResponse,
)
from app.config import (
    MAX_NODE_RESULT_SCENARIOS,
    MODEL_SEQ_LEN,
    PREDICT_CACHE_TTL_SECONDS,
    SCENARIO_BUDGET_S,
    SCENARIO_CACHE_MAXSIZE,
    SCENARIO_FLOODED_FRACTION,
)
from app.utils.cache import TTLCache

router = APIRouter()

scenario_cache = TTLCache(maxsize=SCENARIO_CACHE_MAXSIZE, ttl_seconds=PREDICT_CACHE_TTL_SECONDS)

# Admission control: at most one sweep computes at a time. A second concurrent sweep is
# refused immediately (503 + Retry-After) instead of queueing on the inference lock, so
# sweeps can never monopolise the model or pin the whole threadpool.
_SWEEP_SLOT = threading.Semaphore(1)


def _busy(retry_after: int, error: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=503, headers={"Retry-After": str(retry_after)},
                        content={"error": error, "detail": detail})


@router.post("/scenarios", response_model=ScenarioResponse)
@limiter.limit(scenarios_limit)
def scenarios(request: Request, req: ScenarioRequest):
    """
    Constant-intensity rainfall sweep (each value applied for the whole input window).

    Values are de-duplicated and sorted. At most MAX_SCENARIOS values, one sweep at a time,
    and a wall-clock budget (SCENARIO_BUDGET_S): beyond it the call is aborted with 503.

    optimal_threshold_mm = lowest simulated intensity at which more than 10% of
    nodes have flood depth above the flooded threshold (null if none).
    """
    city = req.city_name.lower().strip()
    bundle = get_bundle(request, city)
    model = get_model(request, city)

    rain = sorted({float(r) for r in req.rainfall_scenarios})
    if req.include_nodes and len(rain) > MAX_NODE_RESULT_SCENARIOS:
        raise HTTPException(
            status_code=422,
            detail=f"include_nodes supports at most {MAX_NODE_RESULT_SCENARIOS} scenarios.",
        )

    key = (city, id(model), tuple(rain), req.include_nodes)
    cached = scenario_cache.get(key)
    if cached is not None:
        return cached

    if not _SWEEP_SLOT.acquire(blocking=False):
        return _busy(5, "scenarios_busy", "Another scenario sweep is running; retry shortly.")
    try:
        deadline = time.monotonic() + SCENARIO_BUDGET_S
        depth_all, risk_all = [], []
        step = max(1, config.SCENARIO_BATCH_SIZE)
        for i in range(0, len(rain), step):
            if time.monotonic() > deadline:
                return _busy(15, "scenarios_budget_exceeded",
                             f"Sweep exceeded its {SCENARIO_BUDGET_S:g}s budget; send fewer values.")
            chunk = np.asarray(rain[i:i + step], dtype=np.float32)
            seqs = np.repeat(chunk[:, None], MODEL_SEQ_LEN, axis=1)
            res = run_model(model, bundle, seqs)     # takes/releases the inference lock per chunk
            depth_all.append(res["depth_m"])
            risk_all.append(res["risk"])
    finally:
        _SWEEP_SLOT.release()
    depth = np.concatenate(depth_all)
    risk = np.concatenate(risk_all)
    agg = aggregates(depth, risk)

    n = bundle.n_nodes
    results = []
    optimal = None
    for j, r in enumerate(rain):
        flooded = int(agg["flooded"][j])
        node_res = None
        if req.include_nodes:
            node_res = ScenarioNodeResult(
                flood_depth_m=tuple(np.round(depth[j], 3).tolist()),
                flood_risk=tuple(np.round(risk[j], 4).tolist()),
            )
        results.append(ScenarioPrediction(
            rainfall_mm_hr=r, flooded_nodes=flooded,
            critical_nodes=int(agg["critical"][j]),
            max_risk=float(agg["max_risk"][j]), max_flood_depth_m=float(agg["max_depth"][j]),
            nodes=node_res,
        ))
        if optimal is None and n > 0 and flooded / n > SCENARIO_FLOODED_FRACTION:
            optimal = r

    out = ScenarioResponse(
        city=city,
        timestamp=datetime.now(timezone.utc).isoformat(),
        model_status=model_status(model),
        scenarios_run=len(results), total_nodes=n,
        results=tuple(results), optimal_threshold_mm=optimal,
        node_ids=tuple(bundle.node_ids.tolist()) if req.include_nodes else None,
    )
    scenario_cache.set(key, out)
    return out
