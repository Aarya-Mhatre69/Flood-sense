"""
Shared, synchronous inference core for /predict and /scenarios.

Everything here is blocking (torch + numpy) and must be called from plain `def`
endpoints or via run_in_threadpool, never directly on the event loop.
"""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import torch

from app.api.graph_store import GraphBundle
from app.api.schemas import FloodSummary, NodePrediction, PredictResponse
from app.config import CRITICAL_RISK, FLOODED_DEPTH_M
from app.models.gnn import DEFAULT_SERVING, node_flow_ls
from app.models.tensor_compat import to_numpy, to_tensor

_RISK_NAMES = np.array(["low", "medium", "high", "critical"])
_RISK_EDGES = np.array([0.3, 0.6, CRITICAL_RISK])

# Bound CPU use and keep results deterministic: one forward pass at a time.
_INFER_LOCK = threading.Lock()
_TLS = threading.local()          # last forward-pass duration measured INSIDE the lock

RAIN_SWEEP_MM_HR = (0.0, 10.0, 25.0, 50.0, 100.0, 200.0)


# -- Threads -------------------------------------------------------------------

_THREADS_CONFIGURED = False


def configure_threads(n: Optional[int] = None) -> int:
    """Cap torch intra-op threads. Default min(2, cores); override with TORCH_THREADS.
    Torch defaults to every core, which oversubscribes next to the web server's thread pool and
    made one 257-node forward several times slower.  Idempotent; returns the active setting."""
    global _THREADS_CONFIGURED
    if n is None:
        n = int(os.getenv("TORCH_THREADS", "0") or 0) or min(2, os.cpu_count() or 1)
    torch.set_num_threads(max(1, int(n)))
    if not _THREADS_CONFIGURED:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:      # parallel work already started in this process
            pass
        _THREADS_CONFIGURED = True
    return torch.get_num_threads()


configure_threads()


# -- Model status --------------------------------------------------------------

def model_status(model: Optional[Any]) -> str:
    """
    "unavailable"             - no model loaded
    "failed_sanity"           - startup rain-response check failed (e.g. floods at 0 mm/hr)
    "validated"               - checkpoint carries held-out metrics and beats_baselines is True
    "underperforms_baseline"  - evaluated, but loses to simple baselines
    "unvalidated"             - weights loaded but no metrics metadata: outputs are NOT evidence
                                of accuracy (possibly untrained heads)
    """
    if model is None:
        return "unavailable"
    san = getattr(model, "sanity", None)
    if isinstance(san, dict) and san.get("ok") is False:
        return "failed_sanity"
    metrics = getattr(model, "metrics", None)
    if not metrics:
        return "unvalidated"
    if isinstance(metrics, dict) and metrics.get("beats_baselines") is False:
        return "underperforms_baseline"   # evaluated, but loses to simple baselines
    return "validated" if (isinstance(metrics, dict) and metrics.get("beats_baselines") is True) else "unvalidated"


def serving_cfg(model) -> dict:
    return {**DEFAULT_SERVING, **(getattr(model, "serving", None) or {})}


# -- Time axis: hourly forecast -> training time step --------------------------

def to_model_steps(hourly: np.ndarray, dt_minutes: int = 20, seq_len: int = 24) -> np.ndarray:
    """
    Resample hourly rainfall intensities (mm/hr, oldest first, shape (B,H) or (H,)) to the time
    step the model was trained on (default 20 min, T=24 steps = 8 h).

    Each hourly value is the mean intensity of that hour, so it is held constant over the
    60/dt sub-steps of the hour (volume preserving; in training, rain is the block mean of
    5-minute SWMM intensities).  The most recent ``seq_len`` steps are kept; a window shorter
    than ``seq_len`` is left-padded with 0 (dry antecedent, as training events start dry).
    """
    h = np.asarray(hourly, dtype=np.float32)
    squeeze = h.ndim == 1
    h = np.atleast_2d(h)
    if dt_minutes <= 0 or dt_minutes > 60:
        raise ValueError("dt_minutes must be in (0, 60]")
    n = int(round(h.shape[1] * 60 / dt_minutes))
    centre_min = (np.arange(n) + 0.5) * dt_minutes
    idx = np.minimum((centre_min // 60).astype(int), h.shape[1] - 1)
    steps = h[:, idx]
    if steps.shape[1] >= seq_len:
        steps = steps[:, -seq_len:]
    else:
        steps = np.pad(steps, ((0, 0), (seq_len - steps.shape[1], 0)))
    return steps[0] if squeeze else steps


# -- Forward pass --------------------------------------------------------------

def _batched_data(bundle: GraphBundle, b: int):
    from torch_geometric.data import Data
    d, n = bundle.data, bundle.n_nodes
    offsets = (torch.arange(b, dtype=torch.long) * n).repeat_interleave(d.edge_index.shape[1])
    ei = d.edge_index.repeat(1, b) + offsets.unsqueeze(0)
    return Data(x=d.x.repeat(b, 1), edge_index=ei, edge_attr=d.edge_attr.repeat(b, 1))


def _graph_for(bundle: GraphBundle, b: int):
    """Batched graph, built once per batch size and cached on the (immutable) bundle."""
    if b == 1:
        return bundle.data
    key = ("batched", b)
    if key not in bundle.cache:
        bundle.cache[key] = _batched_data(bundle, b)
    return bundle.cache[key]


def _static_for(model, bundle: GraphBundle, data, b: int):
    """Graph-only encodings, cached per (model, batch size). Call under the lock and inside
    inference_mode (the cached tensors are inference tensors)."""
    fn = getattr(model, "precompute_static", None)
    if fn is None:
        return None
    key = ("static", id(model), b)
    if key not in bundle.cache:
        bundle.cache[key] = fn(data)
    return bundle.cache[key]


def run_model_native(model, bundle: GraphBundle, rain_steps: np.ndarray) -> dict[str, np.ndarray]:
    """
    rain_steps (B, T): rainfall (mm/hr) ALREADY at the model's time step, applied uniformly over
    nodes.  Returns arrays of shape (B, N): head_m, depth_m, risk, flow_ls.
    """
    rain_steps = np.asarray(rain_steps, dtype=np.float32)
    b, t = rain_steps.shape
    n = bundle.n_nodes
    # (T, B*N, 1): scenario-major node blocks
    rain = to_tensor(np.repeat(rain_steps.T[:, :, None], n, axis=1).reshape(t, b * n, 1), torch.float32)

    with _INFER_LOCK:
        t0 = time.perf_counter()
        model.eval()
        with torch.inference_mode():
            data = _graph_for(bundle, b)
            static = _static_for(model, bundle, data, b)
            out = model(data, rain, static=static) if static is not None else model(data, rain)
            if "edge_flow" not in out:
                raise RuntimeError("Model output lacks 'edge_flow'; checkpoint/model contract mismatch.")
            flow = node_flow_ls(out["edge_flow"], data.edge_index, b * n)
        _TLS.ms = (time.perf_counter() - t0) * 1000.0

    def arr(x: torch.Tensor) -> np.ndarray:
        return to_numpy(x).astype(np.float64).reshape(b, n)

    return {
        "head_m":  arr(out["hydraulic_head"]),
        "depth_m": np.clip(arr(out["flood_depth"]), 0.0, None),
        "risk":    np.clip(arr(out["flood_risk"]), 0.0, 1.0),
        "flow_ls": arr(flow),
    }


def run_model(model, bundle: GraphBundle, rain_seqs: np.ndarray) -> dict[str, np.ndarray]:
    """
    rain_seqs (B, H): HOURLY rainfall (mm/hr), oldest first, each applied uniformly over nodes.
    Resampled to the checkpoint's training time step (``model.serving``: 20 min, 24 steps)
    by ``to_model_steps`` before the forward pass.
    Returns arrays of shape (B, N): head_m, depth_m, risk, flow_ls.
    """
    cfg = serving_cfg(model)
    steps = to_model_steps(rain_seqs, int(cfg["dt_minutes"]), int(cfg["seq_len"]))
    return run_model_native(model, bundle, steps)


def last_forward_ms() -> float:
    """Duration of this thread's last forward pass, measured inside the lock (no queue wait)."""
    return float(getattr(_TLS, "ms", 0.0))


# -- Startup checks ------------------------------------------------------------

def rain_response(model, bundle: GraphBundle, levels=RAIN_SWEEP_MM_HR, hours: int = 12) -> dict:
    """Constant-rain scenarios summarised per level (startup gate + tests)."""
    seqs = np.stack([np.full(hours, lv, dtype=np.float32) for lv in levels])
    res = run_model(model, bundle, seqs)
    return {
        "levels_mm_hr": [float(v) for v in levels],
        "flooded_nodes": [int(v) for v in (res["depth_m"] > FLOODED_DEPTH_M).sum(axis=1)],
        "mean_risk": [round(float(v), 4) for v in res["risk"].mean(axis=1)],
        "max_risk": [round(float(v), 4) for v in res["risk"].max(axis=1)],
        "n_nodes": bundle.n_nodes,
    }


def rain_response_ok(r: dict, min_gain: float = 0.05) -> tuple[bool, str]:
    """Sanity gate: dry weather must not flood, and risk must not fall as rain increases."""
    n = max(r["n_nodes"], 1)
    mr, fl = r["mean_risk"], r["flooded_nodes"]
    if fl[0] > 0.01 * n:
        return False, f"{fl[0]}/{n} nodes flooded at 0 mm/hr"
    if any(b < a - 1e-3 for a, b in zip(mr, mr[1:])):
        return False, f"mean risk not monotone in rainfall: {mr}"
    if mr[-1] - mr[0] < min_gain:
        return False, f"risk barely reacts to rain (mean risk {mr[0]} -> {mr[-1]})"
    return True, "ok"


def check_compat(model, bundle: GraphBundle) -> None:
    """Raise ValueError if the checkpoint cannot consume this graph (feature widths, finite output)."""
    cfg = getattr(model, "cfg", None)
    if cfg is not None:
        if bundle.data.x.shape[1] != cfg.node_dim or bundle.data.edge_attr.shape[1] != cfg.edge_dim:
            raise ValueError(
                f"graph '{bundle.city}' has node/edge feature widths "
                f"({bundle.data.x.shape[1]}, {bundle.data.edge_attr.shape[1]}); checkpoint expects "
                f"({cfg.node_dim}, {cfg.edge_dim})")
    res = run_model(model, bundle, np.zeros((1, 12), np.float32))
    if not all(np.all(np.isfinite(v)) for v in res.values()):
        raise ValueError(f"model produced non-finite output on graph '{bundle.city}'")


def warmup(model, bundle: GraphBundle, batch_sizes: tuple[int, ...] = (1, 8), sanity: bool = True) -> dict:
    """
    Call once per city at startup: validates compatibility, builds the cached static encodings
    and batched graphs (so no request pays lazy init) and runs the rain-response sanity gate.
    The gate result is stored on ``model.sanity``; ``model_status`` reads it.
    """
    t0 = time.perf_counter()
    check_compat(model, bundle)
    for b in batch_sizes:
        run_model(model, bundle, np.zeros((b, 12), np.float32))
    info: dict = {"warmup_ms": round((time.perf_counter() - t0) * 1000, 1)}
    if sanity:
        r = rain_response(model, bundle)
        ok, why = rain_response_ok(r)
        model.sanity = {"ok": ok, "reason": why, **r}
        info["sanity"] = model.sanity
    return info


# -- Aggregates ----------------------------------------------------------------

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
    """seq: hourly rainfall (H,). Returns arrays + forward-pass milliseconds (lock wait excluded)."""
    res = run_model(model, bundle, seq[None, :])
    return res, last_forward_ms()
