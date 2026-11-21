"""
POST /api/v1/scenarios

Rainfall sweep. Aggregates are computed straight from the model's output
tensors in batched forward passes (no per-node response objects are built
unless include_nodes is requested, which is capped).
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter, HTTPException, Request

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
    SCENARIO_CACHE_MAXSIZE,
    SCENARIO_FLOODED_FRACTION,
)
from app.utils.cache import TTLCache

router = APIRouter()

scenario_cache = TTLCache(maxsize=SCENARIO_CACHE_MAXSIZE, ttl_seconds=PREDICT_CACHE_TTL_SECONDS)


@router.post("/scenarios", response_model=ScenarioResponse)
@limiter.limit(scenarios_limit)
def scenarios(request: Request, req: ScenarioRequest):
    """
    Constant-intensity rainfall sweep (each value applied for the whole input window).

    optimal_threshold_mm = lowest simulated intensity at which more than 10% of
    nodes have flood depth above the flooded threshold (null if none).
    """
    city = req.city_name.lower().strip()
    bundle = get_bundle(request, city)
    model = get_model(request)

    if req.include_nodes and len(req.rainfall_scenarios) > MAX_NODE_RESULT_SCENARIOS:
        raise HTTPException(
            status_code=422,
            detail=f"include_nodes supports at most {MAX_NODE_RESULT_SCENARIOS} scenarios.",
        )

    rain = sorted(float(r) for r in req.rainfall_scenarios)
    key = (city, id(model), tuple(rain), req.include_nodes)
    cached = scenario_cache.get(key)
    if cached is not None:
        return cached

    depth_all, risk_all = [], []
    step = max(1, config.SCENARIO_BATCH_SIZE)
    for i in range(0, len(rain), step):
        chunk = np.asarray(rain[i:i + step], dtype=np.float32)
        seqs = np.repeat(chunk[:, None], MODEL_SEQ_LEN, axis=1)
        res = run_model(model, bundle, seqs)
        depth_all.append(res["depth_m"])
        risk_all.append(res["risk"])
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
            rainfall_mm_hr=round(r, 1), flooded_nodes=flooded,
            critical_nodes=int(agg["critical"][j]),
            max_risk=float(agg["max_risk"][j]), max_flood_depth_m=float(agg["max_depth"][j]),
            nodes=node_res,
        ))
        if optimal is None and n > 0 and flooded / n > SCENARIO_FLOODED_FRACTION:
            optimal = round(r, 1)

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
