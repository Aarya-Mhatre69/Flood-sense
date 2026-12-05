"""
Servable per-node MLP (no message passing, no recurrent state).

This is the architecture of the ``node_mlp`` baseline in ``training/baselines.py``, packaged
behind the same model contract as ``FloodGNN`` so the API can serve it unchanged:

  * ``forward(data, rain)``  -> last step ``{hydraulic_head, flood_depth, flood_risk, edge_flow}``
  * ``run(data, rain)``      -> full sequence plus ``depth`` / ``risk_logit`` (as FloodGNN.run)
  * ``precompute_static(data)`` / ``static=`` -> cache of everything that depends only on the graph
  * raw (un-normalised) SI features go in; the model owns the standardisation (buffers below)

Causal rain history features (6 per step, identical to ``training.baselines.rain_features``):
rain, three exponential moving averages (tau = 3, 12, 48 steps), log1p(cumulative rain),
running maximum.  All are computed from the rain sequence handed to the model, so the
sequence must use the time step the model was trained on (``serving.dt_minutes``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

TAUS = (3.0, 12.0, 48.0)
N_RAIN_FEATS = 1 + len(TAUS) + 2


@dataclass
class NodeMLPConfig:
    node_dim: int = 8
    edge_dim: int = 3
    width: int = 128
    n_rain_feats: int = N_RAIN_FEATS
    elev_col: int = 0
    maxdepth_col: int = 1
    rain_scale: float = 100.0

    def to_dict(self) -> dict:
        return asdict(self)


def rain_features_torch(rain: Tensor, rain_scale: float) -> Tensor:
    """(T, M) mm/hr -> (T, M, 6) causal features (matches training.baselines.rain_features)."""
    r = rain.float() / rain_scale
    feats = [r]
    for tau in TAUS:
        a = 1.0 / tau
        prev = torch.zeros_like(r[0])
        e = []
        for t in range(r.size(0)):
            prev = prev + a * (r[t] - prev)
            e.append(prev)
        feats.append(torch.stack(e))
    feats.append(torch.log1p(torch.cumsum(r, 0)))
    feats.append(torch.cummax(r, 0).values)
    return torch.stack(feats, -1)


class ServedNodeMLP(nn.Module):
    def __init__(self, config: NodeMLPConfig | None = None, **kw):
        super().__init__()
        cfg = config if config is not None else NodeMLPConfig(**kw)
        self.cfg = cfg
        w, k = cfg.width, cfg.n_rain_feats
        for name, n in (("x", cfg.node_dim), ("e", cfg.edge_dim)):
            self.register_buffer(f"{name}_mean", torch.zeros(n))
            self.register_buffer(f"{name}_std", torch.ones(n))
            self.register_buffer(f"{name}_log", torch.zeros(n))
        self.register_buffer("depth_scale", torch.tensor(1.0))
        self.register_buffer("fdepth_scale", torch.tensor(1.0))
        self.register_buffer("flow_scale", torch.tensor(1.0))
        # same layer layout as training.baselines.NodeMLP so its state_dict loads directly
        self.node = nn.Sequential(nn.Linear(cfg.node_dim + k, w), nn.ReLU(),
                                  nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 3))
        self.edge = nn.Sequential(nn.Linear(cfg.edge_dim + 2 * cfg.node_dim + k, w), nn.ReLU(),
                                  nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 1))

    @torch.no_grad()
    def set_normalisation(self, x_mean, x_std, x_log, e_mean, e_std, e_log,
                          depth_scale: float, fdepth_scale: float, flow_scale: float) -> None:
        for name, v in (("x_mean", x_mean), ("x_std", x_std), ("x_log", x_log),
                        ("e_mean", e_mean), ("e_std", e_std), ("e_log", e_log)):
            getattr(self, name).copy_(v)
        self.depth_scale.fill_(float(depth_scale))
        self.fdepth_scale.fill_(float(fdepth_scale))
        self.flow_scale.fill_(float(flow_scale))

    @staticmethod
    def _norm(v: Tensor, mean: Tensor, std: Tensor, log: Tensor) -> Tensor:
        v = torch.where(log > 0.5, torch.log1p(v.clamp(min=0.0)), v)
        return (v - mean) / std

    def precompute_static(self, data):
        """Everything that depends only on the (immutable) graph."""
        x, ea, ei = data.x.float(), data.edge_attr.float(), data.edge_index
        xn = self._norm(x, self.x_mean, self.x_std, self.x_log)
        en = self._norm(ea, self.e_mean, self.e_std, self.e_log)
        base = torch.cat([en, xn[ei[0]], xn[ei[1]]], -1)
        return x[:, self.cfg.elev_col:self.cfg.elev_col + 1], xn, base, ei

    def run(self, data, rainfall_seq: Tensor, static=None, last_only: bool = False) -> dict[str, Tensor]:
        elev, xn, base, ei = static if static is not None else self.precompute_static(data)
        rf = rain_features_torch(rainfall_seq[..., 0], self.cfg.rain_scale)       # (T, M, k)
        if last_only:
            rf = rf[-1:]
        T = rf.size(0)
        nin = torch.cat([xn.unsqueeze(0).expand(T, -1, -1), rf], -1)
        ein = torch.cat([base.unsqueeze(0).expand(T, -1, -1), rf[:, ei[0]]], -1)
        o = self.node(nin)
        depth = F.softplus(o[..., :1]) * self.depth_scale
        return {
            "hydraulic_head": elev.unsqueeze(0) + depth,
            "depth": depth,
            "flood_depth": F.softplus(o[..., 1:2]) * self.fdepth_scale,
            "risk_logit": o[..., 2:3],
            "flood_risk": torch.sigmoid(o[..., 2:3]),
            "edge_flow": self.edge(ein) * self.flow_scale,
        }

    def forward(self, data, rainfall_seq: Tensor, static=None) -> dict[str, Tensor]:
        o = self.run(data, rainfall_seq, static=static, last_only=True)
        return {k: o[k][-1] for k in ("hydraulic_head", "flood_depth", "flood_risk", "edge_flow")}
