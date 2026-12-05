"""Request helpers shared by routes."""

from __future__ import annotations

import threading

from fastapi import HTTPException, Request

from app.api.graph_store import GraphBundle


def get_bundle(request: Request, city: str) -> GraphBundle:
    graphs = getattr(request.app.state, "graphs", {}) or {}
    bundle = graphs.get(city)
    if bundle is None:
        raise HTTPException(status_code=404, detail=f"City '{city}' not registered.")
    return bundle


_WARM_LOCK = threading.Lock()


def model_for(state, city: str):
    """The model that may answer for `city`: its own checkpoint (data/graph/<city>.model.pt) if there is one,
    else the default model, but only if that was trained on this city's network (checkpoint metrics.network;
    a model without that field is not restricted). A model trained on another network is never used."""
    own = (getattr(state, "city_models", None) or {}).get(city)
    if own is not None:
        return own
    model = getattr(state, "model", None)
    if model is None:
        return None
    net = (getattr(model, "metrics", None) or {}).get("network") if isinstance(getattr(model, "metrics", None), dict) else None
    return model if net in (None, city) else None


def get_model(request: Request, city: str | None = None):
    model = model_for(request.app.state, city) if city is not None else getattr(request.app.state, "model", None)
    if model is None:
        if city is not None and getattr(request.app.state, "model", None) is not None:
            raise HTTPException(status_code=503, detail=f"No model has been trained for '{city}' yet.")
        raise HTTPException(status_code=503, detail="Model not loaded.")
    # Safety net: if the lifespan did not call warm_up_app (it should, at startup), do it once
    # on first use so the compatibility check, static cache and sanity gate still apply.
    # Only for real checkpoints (test doubles have no precompute_static).
    if hasattr(model, "precompute_static") and not getattr(request.app.state, "warmed", False):
        with _WARM_LOCK:
            if not getattr(request.app.state, "warmed", False):
                warm_up_app(request.app)
    return model


def warm_up_app(app) -> dict:
    """Startup hook (blocking; call via asyncio.to_thread from the lifespan, after the model and
    graphs are loaded): per city, validates checkpoint/graph compatibility, builds the cached
    static encodings, warms every batch size the API uses and runs the rain-response sanity
    gate that feeds ``model_status``.  Cities that fail are removed from ``app.state.graphs``
    so /readyz and the routes never serve a graph the model cannot consume.
    Returns {city: info-or-error-string}."""
    from app.api.inference import configure_threads, warmup
    from app.config import SCENARIO_BATCH_SIZE
    from app.utils.logger import logger

    configure_threads()
    app.state.warmed = True
    report: dict = {}
    for city, bundle in list((getattr(app.state, "graphs", {}) or {}).items()):
        model = model_for(app.state, city)
        if model is None:
            report[city] = "no model for this city"
            continue
        try:
            report[city] = warmup(model, bundle, batch_sizes=(1, max(1, int(SCENARIO_BATCH_SIZE))))
            logger.info(f"Warm-up '{city}': {report[city]['warmup_ms']} ms, "
                        f"sanity={report[city].get('sanity', {}).get('reason')}")
        except Exception as exc:  # noqa: BLE001 - one bad city must not stop the API
            report[city] = f"{type(exc).__name__}: {exc}"
            logger.error(f"Warm-up failed for '{city}': {report[city]}; city disabled")
            app.state.graphs.pop(city, None)
    return report
