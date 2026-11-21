"""
SWMM event dataset (real solver ground truth only; the synthetic-label path is gone).

Reads data/swmm/<net>/graph.npz and events.npz (np.load with allow_pickle=False):

  graph.npz : node_features (N,F) raw SI, edge_index (2,E), edge_attr (E,A),
              elevation_m (N) [invert], max_depth_m (N), (node_ids, lat, lon ...)
  events.npz: rain (S,T) mm/hr, head (S,T,N) m, flow (S,T,E) m3/s,
              flood_depth (S,T,N) m, split (S,) 0/1/2, swmm_wall_s (S,),
              optional extrap (S,) bool.

Splits are per whole event, taken from the `split` array.

    python -m training.dataset --net example1 --sanity
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from app.models.tensor_compat import to_tensor

ROOT = Path(__file__).resolve().parent.parent
SWMM_DIR = ROOT / "data" / "swmm"
FLOOD_THRESHOLD_M = 0.01   # flood_depth above this (m) counts as flooded


def _hash_files(*paths: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


@dataclass
class SwmmNet:
    name: str
    x: np.ndarray            # (N,F) raw
    edge_index: np.ndarray   # (2,E)
    edge_attr: np.ndarray    # (E,A) raw
    elev: np.ndarray         # (N,)
    max_depth: np.ndarray    # (N,)
    rain: np.ndarray         # (S,T)
    head: np.ndarray         # (S,T,N)
    flow: np.ndarray         # (S,T,E)
    fdepth: np.ndarray       # (S,T,N)
    split: np.ndarray        # (S,)
    extrap: np.ndarray       # (S,) bool
    wall_s: np.ndarray       # (S,)
    data_hash: str
    flood_thr: float = FLOOD_THRESHOLD_M
    elev_col: int = 0
    maxdepth_col: int = 1

    @property
    def N(self) -> int: return self.x.shape[0]
    @property
    def E(self) -> int: return self.edge_index.shape[1]
    @property
    def S(self) -> int: return self.rain.shape[0]
    @property
    def T(self) -> int: return self.rain.shape[1]

    def idx(self, split: int) -> np.ndarray:
        return np.where(self.split == split)[0]

    def risk(self, ev: np.ndarray | slice = slice(None)) -> np.ndarray:
        return (self.fdepth[ev] > self.flood_thr).astype(np.float32)

    def depth(self, ev: np.ndarray | slice = slice(None)) -> np.ndarray:
        """Depth above invert (m) = head - invert, clipped at 0."""
        return np.clip(self.head[ev] - self.elev, 0.0, None)


def _find_col(x: np.ndarray, target: np.ndarray, default: int) -> int:
    if x.shape[1] > default and np.allclose(x[:, default], target, atol=1e-4):
        return default
    for j in range(x.shape[1]):
        if np.allclose(x[:, j], target, atol=1e-4):
            return j
    raise ValueError("could not locate a node_features column matching the graph array; "
                     "node_features must contain raw elevation_m / max_depth_m columns")


def load_swmm(net: str, root: Path | None = None, stride: int = 1) -> SwmmNet:
    d = Path(root or SWMM_DIR) / net
    gp, ep = d / "graph.npz", d / "events.npz"
    if not gp.exists() or not ep.exists():
        raise FileNotFoundError(f"{gp} / {ep} not found - generate the SWMM dataset first")
    g = np.load(gp, allow_pickle=False)
    e = np.load(ep, allow_pickle=False)
    x = g["node_features"].astype(np.float32)
    elev = g["elevation_m"].astype(np.float32)
    md = g["max_depth_m"].astype(np.float32)
    S = e["rain"].shape[0]
    extrap = e["extrap"].astype(bool) if "extrap" in e.files else np.zeros(S, dtype=bool)
    rain, head, flow, fd = (e["rain"].astype(np.float32), e["head"].astype(np.float32),
                            e["flow"].astype(np.float32), e["flood_depth"].astype(np.float32))
    if stride > 1:   # coarsen time: rain = block mean, head/flow = end of block, flood depth = block max
        S0, T0 = rain.shape
        T1 = T0 // stride
        rain = rain[:, :T1 * stride].reshape(S0, T1, stride).mean(-1)
        head = head[:, stride - 1:T1 * stride:stride]
        flow = flow[:, stride - 1:T1 * stride:stride]
        fd = fd[:, :T1 * stride].reshape(S0, T1, stride, -1).max(2)
    return SwmmNet(
        name=net, x=x, edge_index=g["edge_index"].astype(np.int64),
        edge_attr=g["edge_attr"].astype(np.float32), elev=elev, max_depth=md,
        rain=rain, head=head, flow=flow, fdepth=fd,
        split=e["split"].astype(np.int64), extrap=extrap,
        wall_s=e["swmm_wall_s"].astype(np.float64) if "swmm_wall_s" in e.files else np.zeros(S),
        data_hash=_hash_files(gp, ep),
        elev_col=_find_col(x, elev, 0), maxdepth_col=_find_col(x, md, 1),
    )


# --------------------------------------------------------------------------- normalisation


def fit_normalisation(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-column (mean, std, log_mask). Non-negative heavy-tailed columns get log1p."""
    a = a.astype(np.float64)
    log = ((a.min(0) >= 0) & (a.max(0) > 50.0)).astype(np.float32)
    t = np.where(log > 0.5, np.log1p(np.clip(a, 0, None)), a)
    mean = t.mean(0)
    std = np.maximum(t.std(0), 1e-6)
    std = np.where(std < 1e-5, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32), log


def apply_normalisation(a: np.ndarray, mean, std, log) -> np.ndarray:
    t = np.where(log > 0.5, np.log1p(np.clip(a, 0, None)), a)
    return ((t - mean) / std).astype(np.float32)


def fit_scales(net: SwmmNet) -> dict[str, float]:
    """Target scales from TRAIN events only."""
    tr = net.idx(0)
    depth = net.depth(tr)
    fd = net.fdepth[tr]
    pos = fd[fd > net.flood_thr]
    return {
        "depth_scale": float(max(depth.std(), 1e-3)),
        "fdepth_scale": float(max(pos.mean() if pos.size else 0.1, 1e-3)),
        "flow_scale": float(max(net.flow[tr].std(), 1e-6)),
        "rain_scale": float(max(net.rain[tr].max(), 1.0)),
    }


# --------------------------------------------------------------------------- batching


class GraphBatcher:
    """Replicates the (fixed) graph B times as a disjoint union so B events run at once."""

    def __init__(self, net: SwmmNet):
        self.net = net
        self._cache: dict[int, tuple] = {}
        self.x = to_tensor(net.x)
        self.ei = to_tensor(net.edge_index)
        self.ea = to_tensor(net.edge_attr)
        self.elev = to_tensor(net.elev)

    def graph(self, B: int):
        from torch_geometric.data import Data
        if B not in self._cache:
            N = self.net.N
            off = (torch.arange(B) * N).repeat_interleave(self.net.E)
            ei = self.ei.repeat(1, B) + off.unsqueeze(0)
            self._cache[B] = (Data(x=self.x.repeat(B, 1), edge_index=ei,
                                   edge_attr=self.ea.repeat(B, 1)), ei, self.elev.repeat(B))
        return self._cache[B]

    def batch(self, events: np.ndarray, t0: int = 0, t1: int | None = None):
        """-> data, rain (T,B*N,1), targets dict of (T,B*N)/(T,B*E), edge_index, elev."""
        n = self.net
        B = len(events)
        sl = slice(t0, t1)
        data, ei, elev = self.graph(B)

        def nodes(a):   # (B,T,N) -> (T,B*N)
            return to_tensor(np.ascontiguousarray(a[events][:, sl].transpose(1, 0, 2))).reshape(-1, B * n.N)

        rain = to_tensor(n.rain[events][:, sl].T.copy())                  # (T,B)
        rain = rain.unsqueeze(-1).expand(-1, -1, n.N).reshape(rain.size(0), B * n.N, 1)
        flow = to_tensor(np.ascontiguousarray(n.flow[events][:, sl].transpose(1, 0, 2))).reshape(-1, B * n.E)
        tgt = {"head": nodes(n.head), "flood_depth": nodes(n.fdepth),
               "risk": nodes(n.fdepth > n.flood_thr).float(), "flow": flow}
        return data, rain.contiguous(), tgt, ei, elev


# --------------------------------------------------------------------------- sanity


def sanity(net: SwmmNet) -> dict:
    out = {"n_events": net.S, "T": net.T, "N": net.N, "E": net.E}
    ok = True
    rates = {}
    for name, s in (("train", 0), ("val", 1), ("test", 2)):
        ix = net.idx(s)
        rates[name] = float(net.risk(ix).mean()) if ix.size else float("nan")
        out[f"n_{name}"] = int(ix.size)
    allrate = float(net.risk().mean())
    out["flood_rate_overall"] = allrate
    out["flood_rate_by_split"] = rates
    out["events_with_any_flood"] = float((net.risk().reshape(net.S, -1).max(1)).mean())
    d = net.head - net.elev
    out["head_below_invert_frac"] = float((d < -1e-3).mean())
    out["head_above_invert_plus_maxdepth_frac"] = float((d > net.max_depth + 1e-3).mean())
    out["extrap_events"] = int(net.extrap.sum())
    out["rain_peak_range"] = [float(net.rain.max(1).min()), float(net.rain.max(1).max())]
    if not (0.01 < allrate < 0.99):
        ok = False
        out["FAIL"] = f"overall flood positive rate {allrate:.4f} is degenerate (need 0.01..0.99)"
    for k in ("train", "val", "test"):
        if out[f"n_{k}"] == 0:
            ok = False
            out["FAIL"] = f"empty {k} split"
    out["ok"] = ok
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    net = load_swmm(a.net, stride=a.stride)
    rep = sanity(net)
    for k, v in rep.items():
        print(f"{k}: {v}")
    sys.exit(0 if rep["ok"] else 1)
