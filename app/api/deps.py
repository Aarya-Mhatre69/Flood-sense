"""Request helpers shared by routes."""

from __future__ import annotations

from fastapi import HTTPException, Request

from app.api.graph_store import GraphBundle


def get_bundle(request: Request, city: str) -> GraphBundle:
    graphs = getattr(request.app.state, "graphs", {}) or {}
    bundle = graphs.get(city)
    if bundle is None:
        raise HTTPException(status_code=404, detail=f"City '{city}' not registered.")
    return bundle


def get_model(request: Request):
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return model
