"""
Shared, synchronous inference core for /predict and /scenarios.

Everything here is blocking (torch + numpy) and must be called from plain `def`
endpoints or via run_in_threadpool, never directly on the event loop.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import torch

from app.api.graph_store import GraphBundle
from app.api.schemas import FloodSummary, NodePrediction, PredictResponse
from app.config import CRITICAL_RISK, FLOODED_DEPTH_M
from app.utils.tensors import to_numpy, to_tensor

_RISK_NAMES = np.array(["low", "medium", "high", "critical"])
_RISK_EDGES = np.array([0.3, 0.6, 0.9])

# Bound CPU use and keep results deterministic: one forward pass at a time.
_INFER_LOCK = threading.Lock()


# ── Model status ──────────────────────────────────────────────────────────────

def model_status(model: Optional[Any]) -> str:
    """
    "unavailable"  - no model loaded
    "validated"    - checkpoint carries held-out evaluation metrics
    "unvalidated"  - weights loaded but no metrics metadata: outputs are NOT evidence
                     of accuracy (possibly untrained heads)
    """
    if model is None:
        return "unavailable"
    metrics = getattr(model, "metrics", None)
    if not metrics:
        return "unvalidated"
    if isinstance(metrics, dict) and metrics.get("beats_baselines") is False:
        return "underperforms_baseline"   # evaluated, but loses to simple baselines
    return "validated" if (isinstance(metrics, dict) and metrics.get("beats_baselines") is True) else "unvalidated"


# ── Flow helper (contract: app.models.gnn.node_flow_ls) ───────────────────────

def _node_flow_ls(edge_flow: torch.Tensor, edge_index: torch.Tensor, n: int) -> torch.Tensor:
    try:
        from app.models.gnn import node_flow_ls
    except ImportError:  # model module not yet on the contract
        out = torch.zeros(n, 1, dtype=edge_flow.dtype)
        out.index_add_(0, edge_index[0], edge_flow * 1000.0)  # m3/s -> L/s, outflow per node
        return out
    return node_flow_ls(edge_flow, edge_index, n)


# ── Forward pass ──────────────────────────────────────────────────────────────

def _batched_data(bundle: GraphBundle, b: int):
    from torch_geometric.data import Data
    d, n = bundle.data, bundle.n_nodes
    offsets = (torch.arange(b, dtype=torch.long) * n).repeat_interleave(d.edge_index.shape[1])
    ei = d.edge_index.repeat(1, b) + offsets.unsqueeze(0)
    return Data(x=d.x.repeat(b, 1), edge_index=ei, edge_attr=d.edge_attr.repeat(b, 1))


def run_model(model, bundle: GraphBundle, rain_seqs: np.ndarray) -> dict[str, np.ndarray]:
    """
    rain_seqs (B, T) mm/hr, each applied uniformly over nodes.
    Returns arrays of shape (B, N): head_m, depth_m, risk, flow_ls.
    """
    rain_seqs = np.asarray(rain_seqs, dtype=np.float32)
    b, t = rain_seqs.shape
    n = bundle.n_nodes
    data = bundle.data if b == 1 else _batched_data(bundle, b)
    # (T, B*N, 1): scenario-major node blocks
    rain = to_tensor(np.repeat(rain_seqs.T[:, :, None], n, axis=1).reshape(t, b * n, 1))

    with _INFER_LOCK:
        model.eval()
        with torch.inference_mode():
            out = model(data, rain)
            if "edge_flow" not in out:
                raise RuntimeError("Model output lacks 'edge_flow'; checkpoint/model contract mismatch.")
            flow = _node_flow_ls(out["edge_flow"], data.edge_index, b * n)

    def arr(x: torch.Tensor) -> np.ndarray:
        return to_numpy(x).reshape(b, n)

    return {
        "head_m":  arr(out["hydraulic_head"]),
        "depth_m": np.clip(arr(out["flood_depth"]), 0.0, None),
        "risk":    np.clip(arr(out["flood_risk"]), 0.0, 1.0),
        "flow_ls": arr(flow),
    }


def aggregates(depth: np.ndarray, risk: np.ndarray) -> dict[str, np.ndarray]:
    """Per-scenario aggregates from (B, N) arrays. Single definition used everywhere."""
    return {
        "flooded":   (depth > FLOODED_DEPTH_M).sum(axis=1).astype(int),
        "critical":  (risk > CRITICAL_RISK).sum(axis=1).astype(int),
        "max_risk":  np.round(risk.max(axis=1), 4),
        "max_depth": np.round(depth.max(axis=1), 3),
    }


# ── Response assembly ─────────────────────────────────────────────────────────

def build_predict_response(
    *,
    city: str,
    bundle: GraphBundle,
    seq: np.ndarray,
    data_source: str,
    valid_time: Optional[str],
    status: str,
    res: dict[str, np.ndarray],
    inference_ms: float,
) -> PredictResponse:
    head, depth, risk, flow = (res[k][0] for k in ("head_m", "depth_m", "risk", "flow_ls"))
    agg = aggregates(depth[None, :], risk[None, :])
    levels = _RISK_NAMES[np.digitize(risk, _RISK_EDGES)]
    top = int(np.argmax(risk)) if len(risk) else 0

    nodes = tuple(
        NodePrediction.model_construct(
            node_id=nid, lat=la, lon=lo, hydraulic_head_m=h, flood_depth_m=d,
            flowrate_ls=f, flood_risk=r, risk_level=lv, elevation_m=e,
        )
        for nid, la, lo, h, d, f, r, lv, e in zip(
            bundle.node_ids.tolist(), bundle.lat.tolist(), bundle.lon.tolist(),
            np.round(head, 3).tolist(), np.round(depth, 3).tolist(),
            np.round(flow, 2).tolist(), np.round(risk, 4).tolist(),
            levels.tolist(), np.round(bundle.elevation_m, 2).tolist(),
        )
    )
    summary = FloodSummary(
        total_nodes=bundle.n_nodes,
        flooded_nodes=int(agg["flooded"][0]),
        critical_nodes=int(agg["critical"][0]),
        max_flood_risk=float(agg["max_risk"][0]),
        max_flood_depth_m=float(agg["max_depth"][0]),
        highest_risk_area=str(bundle.node_ids[top]) if bundle.n_nodes else "N/A",
        inference_time_ms=round(inference_ms, 2),
    )
    return PredictResponse(
        city=city,
        timestamp=datetime.now(timezone.utc).isoformat(),
        data_source=data_source,
        model_status=status,
        current_rainfall_mm_hr=round(float(seq[-1]), 2),
        rainfall_valid_time=valid_time,
        rainfall_sequence_mm_hr=tuple(round(float(v), 2) for v in seq),
        nodes=nodes,
        summary=summary,
    )


def timed_run(model, bundle: GraphBundle, seq: np.ndarray) -> tuple[dict[str, np.ndarray], float]:
    t0 = time.perf_counter()
    res = run_model(model, bundle, seq[None, :])
    return res, (time.perf_counter() - t0) * 1000.0
