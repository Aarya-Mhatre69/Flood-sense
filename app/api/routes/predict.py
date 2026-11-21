"""
POST /api/v1/predict

One flood prediction for a city from manual or live rainfall. Hydraulic head,
flood depth, risk and flow all come from the model (flow = edge_flow scattered
to nodes); nothing is derived from a made-up proxy.

Blocking work (torch) runs in the threadpool; the live rainfall fetch is async.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from app.api import history
from app.api.deps import get_bundle, get_model
from app.api.inference import build_predict_response, model_status, timed_run
from app.api.limiter import limiter, predict_limit
from app.api.schemas import PredictRequest, PredictResponse
from app.config import MODEL_SEQ_LEN, PREDICT_CACHE_MAXSIZE, PREDICT_CACHE_TTL_SECONDS
from app.data.rainfall import RainfallUnavailable, get_live_rain_sequence
from app.utils.cache import TTLCache, array_digest

router = APIRouter()

# Bounded TTL-LRU of immutable (frozen) responses.
predict_cache = TTLCache(maxsize=PREDICT_CACHE_MAXSIZE, ttl_seconds=PREDICT_CACHE_TTL_SECONDS)


@router.post("/predict", response_model=PredictResponse)
@limiter.limit(predict_limit)
async def predict(request: Request, response: Response, req: PredictRequest):
    """
    Run a flood prediction.

    A manual `rainfall_mm_per_hour` ALWAYS wins (even if use_live_data is true).
    Otherwise the real past 12 hours nearest to now come from Open-Meteo; if that
    is unavailable the request fails with 503 (data_source "unavailable").
    """
    city = req.city_name.lower().strip()
    bundle = get_bundle(request, city)
    model = get_model(request)

    lat = lon = None
    valid_time = None
    if req.rainfall_mm_per_hour is not None:
        seq = np.full(MODEL_SEQ_LEN, req.rainfall_mm_per_hour, dtype=np.float32)
        data_source = "manual_input"
    else:
        if not req.use_live_data:
            raise HTTPException(
                status_code=422,
                detail="Provide rainfall_mm_per_hour or set use_live_data=true.",
            )
        if (req.lat is None) != (req.lon is None):
            raise HTTPException(status_code=422, detail="Provide both lat and lon, or neither.")
        lat = req.lat if req.lat is not None else bundle.center_lat
        lon = req.lon if req.lon is not None else bundle.center_lon
        try:
            seq, ts = await get_live_rain_sequence(lat, lon, MODEL_SEQ_LEN)
        except RainfallUnavailable:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "rainfall_unavailable",
                    "data_source": "unavailable",
                    "message": "Live rainfall is unavailable. Supply rainfall_mm_per_hour "
                               "to run a manual scenario.",
                },
            )
        data_source = "open_meteo_live"
        valid_time = ts.isoformat()

    key = (
        city, id(model), data_source,
        None if lat is None else round(float(lat), 3),
        None if lon is None else round(float(lon), 3),
        array_digest(seq),
    )
    cached = predict_cache.get(key)
    if cached is not None:
        result, hit = cached, True
    else:
        status = model_status(model)

        def _compute():
            res, ms = timed_run(model, bundle, seq)
            return build_predict_response(
                city=city, bundle=bundle, seq=seq, data_source=data_source,
                valid_time=valid_time, status=status, res=res, inference_ms=ms,
            )

        result, hit = await run_in_threadpool(_compute), False
        predict_cache.set(key, result)

    history.record(
        city, requested_at=datetime.now(timezone.utc).isoformat(),
        rainfall_mm_hr=result.current_rainfall_mm_hr,
        flooded_nodes=result.summary.flooded_nodes,
        critical_nodes=result.summary.critical_nodes,
        max_flood_risk=result.summary.max_flood_risk, data_source=data_source,
    )
    response.headers["X-Cache-Hit"] = str(hit).lower()
    return result
