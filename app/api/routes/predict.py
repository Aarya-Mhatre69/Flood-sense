"""
POST /api/v1/predict

One flood prediction for a city from manual or live rainfall. Hydraulic head,
flood depth, risk and flow all come from the model (flow = edge_flow scattered
to nodes); nothing is derived from a made-up proxy.

Blocking work (torch) runs in the threadpool; the live rainfall fetch is async.
"""


import asyncio
import time
from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from app.api import history
from app.api.city_meta import get_city_meta
from app.api.deps import get_bundle, get_model
from app.api.floodresult import FloodResult, from_predict
from app.api.inference import build_predict_response, model_status, timed_run
from app.api.limiter import limiter, predict_limit
from app.api.schemas import PredictRequest, PredictResponse
from app.config import (
    MAX_LIVE_OFFSET_KM,
    MODEL_SEQ_LEN,
    PREDICT_CACHE_MAXSIZE,
    PREDICT_CACHE_TTL_SECONDS,
)
from app.data.rainfall import (
    RainfallThrottled,
    RainfallUnavailable,
    distance_km,
    get_live_rain_sequence,
    snap_coord,
)
from app.utils.cache import TTLCache, array_digest

router = APIRouter()

# Bounded TTL-LRU of immutable (frozen) responses.
predict_cache = TTLCache(maxsize=PREDICT_CACHE_MAXSIZE, ttl_seconds=PREDICT_CACHE_TTL_SECONDS)
# Same keys/TTL: when each cached response was computed (for X-Cache-Age).
_stamps = TTLCache(maxsize=PREDICT_CACHE_MAXSIZE, ttl_seconds=PREDICT_CACHE_TTL_SECONDS)
_flight_locks: dict = {}     # single-flight per cache key


@router.post("/predict", response_model=PredictResponse)
@limiter.limit(predict_limit)
async def predict(request: Request, response: Response, req: PredictRequest):
    """Run a flood prediction (see ``compute_prediction`` for the rules)."""
    result, hit, stamp, _bundle, _model = await compute_prediction(request, req)
    response.headers["X-Cache-Hit"] = str(hit).lower()
    response.headers["X-Cache-Age"] = str(int(max(0.0, time.monotonic() - stamp)))
    return result


@router.post("/flood-result", response_model=FloodResult, response_model_by_alias=True)
@limiter.limit(predict_limit)
async def flood_result(request: Request, response: Response, req: PredictRequest):
    """The same prediction as /predict, in the FloodResult v1 contract (docs/FLOOD_RESULT_CONTRACT.md)."""
    result, hit, _stamp, bundle, model = await compute_prediction(request, req)
    meta = get_city_meta(bundle)
    response.headers["X-Cache-Hit"] = str(hit).lower()
    return from_predict(result, synthetic=meta.synthetic, coords_are_local=meta.coords_are_local, model=model)


async def compute_prediction(request: Request, req: PredictRequest):
    """
    Run a flood prediction.

    A manual `rainfall_mm_per_hour` ALWAYS wins (even if use_live_data is true); any
    lat/lon is then ignored. Otherwise the real past 12 hours nearest to now come from
    Open-Meteo for the city's rainfall location; if that is unavailable the request fails
    with 503 (data_source "unavailable"). Cities whose coordinates are a local/synthetic
    frame have no rainfall location, so live requests get 422 live_rainfall_not_applicable
    and must supply rainfall_mm_per_hour. A caller lat/lon must lie within
    MAX_LIVE_OFFSET_KM of the city's rainfall location (else 422) and is snapped to a grid.
    """
    city = req.city_name.lower().strip()
    bundle = get_bundle(request, city)
    model = get_model(request, city)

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
        base = get_city_meta(bundle).rainfall_location
        if base is None:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "live_rainfall_not_applicable",
                    "message": f"'{city}' is a synthetic/local-frame network with no real-world "
                               "rainfall location. Supply rainfall_mm_per_hour.",
                },
            )
        lat, lon = (req.lat, req.lon) if req.lat is not None else base
        if distance_km(lat, lon, base[0], base[1]) > MAX_LIVE_OFFSET_KM:
            raise HTTPException(
                status_code=422,
                detail=f"lat/lon must be within {MAX_LIVE_OFFSET_KM:g} km of the city's rainfall location.",
            )
        lat, lon = snap_coord(lat), snap_coord(lon)
        try:
            seq, ts = await get_live_rain_sequence(lat, lon, MODEL_SEQ_LEN)
        except RainfallThrottled:
            raise HTTPException(
                status_code=503, headers={"Retry-After": "10"},
                detail={
                    "error": "rainfall_throttled",
                    "data_source": "unavailable",
                    "message": "Too many live-rainfall lookups right now; retry shortly or supply "
                               "rainfall_mm_per_hour.",
                },
            )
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

    result = predict_cache.get(key)
    hit = result is not None
    if result is None:
        lock = _flight_locks.setdefault(key, asyncio.Lock())
        try:
            async with lock:
                result = predict_cache.get(key)   # a concurrent identical request may have filled it
                hit = result is not None
                if result is None:
                    status = model_status(model)

                    def _compute():
                        res, ms = timed_run(model, bundle, seq)
                        return build_predict_response(
                            city=city, bundle=bundle, seq=seq, data_source=data_source,
                            valid_time=valid_time, status=status, res=res, inference_ms=ms,
                        )

                    result = await run_in_threadpool(_compute)
                    predict_cache.set(key, result)
                    _stamps.set(key, time.monotonic())
                    # History: one row per computation, not per poll of a cached answer.
                    history.record(
                        city, requested_at=datetime.now(timezone.utc).isoformat(),
                        rainfall_mm_hr=result.current_rainfall_mm_hr,
                        flooded_nodes=result.summary.flooded_nodes,
                        critical_nodes=result.summary.critical_nodes,
                        max_flood_risk=result.summary.max_flood_risk, data_source=data_source,
                    )
        finally:
            if not lock.locked():
                _flight_locks.pop(key, None)
    stamp = _stamps.get(key, time.monotonic())
    return result, hit, stamp, bundle, model
