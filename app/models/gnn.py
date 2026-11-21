"""
FloodGNN - recurrent encoder / message-passing / decoder surrogate for a drainage network.

This is a *data-driven* surrogate trained on SWMM solver output.  Nothing in the
architecture enforces hydraulics except two structural constraints that are stated
honestly below.

Per time step t (all state lives in registered submodules / tensors, no function attrs):

  1. Encode   static node features (standardised), edge attributes, and the rainfall
              at step t (divided by the fixed ``rain_scale``).
  2. Fuse     [static embedding, rain embedding, recurrent state h_{t-1}] -> u_t.
  3. Process  ``num_layers`` GATv2 layers with a residual connection around every layer.
              With ``bidirectional=True`` messages also flow against the pipe direction
              (needed for backwater); reverse edges carry a learned direction embedding.
  4. Recur    h_t = LayerNorm(GRUCell(m_t, h_{t-1})); the state is carried in latent space,
              so gradients flow through time (no detach).
  5. Decode   heads read cat[m_t, static embedding] (a true encoder -> decoder skip):
                depth above invert   softplus >= 0     -> hydraulic_head = invert + depth
                flood_depth          softplus >= 0
                flood_risk logit     -> sigmoid
                edge_flow            from [m_src, m_dst, edge embedding]

Structural constraints (the only physics baked in): depth >= 0 so head >= invert, and
flood_depth >= 0.  Mass conservation is NOT enforced.

``forward`` follows the plan's contract and returns the LAST step; ``run`` returns the
full sequence plus auxiliary tensors (risk logits).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

try:
    from torch_geometric.data import Data
    from torch_geometric.nn import GATv2Conv
except ImportError as _e:  # no silent stub: a GNN without message passing is not a GNN
    raise ImportError(
        "torch_geometric is required for app.models.gnn (pip install torch_geometric). "
        "Refusing to fall back to an identity stub."
    ) from _e


# --------------------------------------------------------------------------- config


@dataclass
class FloodGNNConfig:
    node_dim: int = 8
    edge_dim: int = 3
    hidden_dim: int = 64
    num_layers: int = 4
    num_heads: int = 4
    dropout: float = 0.1
    bidirectional: bool = True        # reverse message passing (backwater)
    message_passing: bool = True      # False = ablation: node-wise layers, same widths
    elev_col: int = 0                 # column of raw node features holding invert elevation (m)
    maxdepth_col: int = 1             # column holding max depth (m)
    rain_scale: float = 100.0         # fixed divisor for rainfall (mm/hr)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- blocks


def _mlp(i: int, h: int, o: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class GATv2Block(nn.Module):
    """Pre-norm residual block: h + dropout(act(conv(norm(h))))."""

    def __init__(self, hidden: int, heads: int, dropout: float, message_passing: bool):
        super().__init__()
        self.mp = message_passing
        self.norm = nn.LayerNorm(hidden)
        if message_passing:
            self.conv = GATv2Conv(hidden, hidden, heads=heads, concat=False,
                                  edge_dim=hidden, dropout=dropout)
        else:
            self.conv = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: Tensor, edge_index: Tensor, edge_emb: Tensor) -> Tensor:
        z = self.norm(h)
        z = self.conv(z, edge_index, edge_attr=edge_emb) if self.mp else self.conv(z)
        return h + self.drop(F.relu(z))


# --------------------------------------------------------------------------- model


class FloodGNN(nn.Module):
    def __init__(self, config: FloodGNNConfig | None = None, **kw):
        super().__init__()
        cfg = config if config is not None else FloodGNNConfig(**kw)
        self.cfg = cfg
        H = cfg.hidden_dim

        # normalisation / scaling state (set from training data, saved in the state_dict)
        self.register_buffer("x_mean", torch.zeros(cfg.node_dim))
        self.register_buffer("x_std", torch.ones(cfg.node_dim))
        self.register_buffer("x_log", torch.zeros(cfg.node_dim))
        self.register_buffer("e_mean", torch.zeros(cfg.edge_dim))
        self.register_buffer("e_std", torch.ones(cfg.edge_dim))
        self.register_buffer("e_log", torch.zeros(cfg.edge_dim))
        self.register_buffer("depth_scale", torch.tensor(1.0))    # m
        self.register_buffer("fdepth_scale", torch.tensor(1.0))   # m
        self.register_buffer("flow_scale", torch.tensor(1.0))     # m3/s

        self.node_enc = nn.Sequential(nn.Linear(cfg.node_dim, H), nn.LayerNorm(H), nn.ReLU())
        self.edge_enc = nn.Sequential(nn.Linear(cfg.edge_dim, H), nn.LayerNorm(H), nn.ReLU())
        self.rain_enc = nn.Sequential(nn.Linear(1, H // 4), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(H + H // 4 + H, H), nn.LayerNorm(H), nn.ReLU())
        self.dir_emb = nn.Parameter(torch.zeros(2, H))  # [forward, reverse]
        nn.init.normal_(self.dir_emb, std=0.1)
        self.blocks = nn.ModuleList(
            [GATv2Block(H, cfg.num_heads, cfg.dropout, cfg.message_passing)
             for _ in range(cfg.num_layers)]
        )
        self.gru = nn.GRUCell(H, H)
        self.gru_norm = nn.LayerNorm(H)

        self.depth_head = _mlp(2 * H, H // 2)
        self.fdepth_head = _mlp(2 * H, H // 2)
        self.risk_head = _mlp(2 * H, H // 2)
        self.flow_head = _mlp(3 * H, H // 2)

    # -- normalisation ------------------------------------------------------------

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

    # -- core ---------------------------------------------------------------------

    def _static(self, data: "Data"):
        x = data.x.float()
        ea = data.edge_attr.float()
        ei = data.edge_index
        s = self.node_enc(self._norm(x, self.x_mean, self.x_std, self.x_log))
        e = self.edge_enc(self._norm(ea, self.e_mean, self.e_std, self.e_log))
        if self.cfg.bidirectional:
            ei_all = torch.cat([ei, ei.flip(0)], dim=1)
            e_all = torch.cat([e + self.dir_emb[0], e + self.dir_emb[1]], dim=0)
        else:
            ei_all, e_all = ei, e + self.dir_emb[0]
        return x[:, self.cfg.elev_col:self.cfg.elev_col + 1], s, e, ei_all, e_all

    def run(self, data: "Data", rainfall_seq: Tensor, h0: Tensor | None = None) -> dict[str, Tensor]:
        """Full-sequence pass. rainfall_seq (T,N,1) mm/hr. Returns (T,.,1) tensors."""
        elev, s, e, ei_all, e_all = self._static(data)
        N = s.size(0)
        H = self.cfg.hidden_dim
        src, dst = data.edge_index[0], data.edge_index[1]
        h = torch.zeros(N, H, device=s.device, dtype=s.dtype) if h0 is None else h0
        outs: dict[str, list[Tensor]] = {k: [] for k in
                                         ("depth", "flood_depth", "risk_logit", "edge_flow_n")}
        rain = rainfall_seq.float() / self.cfg.rain_scale
        for t in range(rain.size(0)):
            u = self.fusion(torch.cat([s, self.rain_enc(rain[t]), h], dim=-1))
            m = u
            for blk in self.blocks:
                m = blk(m, ei_all, e_all)
            h = self.gru_norm(self.gru(m, h))
            dec = torch.cat([m, s], dim=-1)                       # encoder -> decoder skip
            outs["depth"].append(F.softplus(self.depth_head(dec)))
            outs["flood_depth"].append(F.softplus(self.fdepth_head(dec)))
            outs["risk_logit"].append(self.risk_head(dec))
            outs["edge_flow_n"].append(self.flow_head(torch.cat([m[src], m[dst], e], dim=-1)))
        st = {k: torch.stack(v) for k, v in outs.items()}
        depth = st["depth"] * self.depth_scale                    # (T,N,1) m above invert
        return {
            "hydraulic_head": elev.unsqueeze(0) + depth,
            "depth": depth,
            "flood_depth": st["flood_depth"] * self.fdepth_scale,
            "risk_logit": st["risk_logit"],
            "flood_risk": torch.sigmoid(st["risk_logit"]),
            "edge_flow": st["edge_flow_n"] * self.flow_scale,
        }

    def forward(self, data: "Data", rainfall_seq: Tensor) -> dict[str, Tensor]:
        """Contract output at the last step: head (N,1) m, flood_depth (N,1) m,
        flood_risk (N,1) in [0,1], edge_flow (E,1) m3/s."""
        o = self.run(data, rainfall_seq)
        return {k: o[k][-1] for k in ("hydraulic_head", "flood_depth", "flood_risk", "edge_flow")}


TemporalFloodGNN = FloodGNN  # backwards-compatible name


def node_flow_ls(edge_flow: Tensor, edge_index: Tensor, n_nodes: int) -> Tensor:
    """Outflow (L/s) of each node: sum of edge_flow (m3/s) over edges leaving it.
    edge_flow (...,E,1) -> (...,N,1)."""
    out = torch.zeros(*edge_flow.shape[:-2], n_nodes, edge_flow.size(-1),
                      dtype=edge_flow.dtype, device=edge_flow.device)
    out.index_add_(-2, edge_index[0], edge_flow)
    return out * 1000.0


# --------------------------------------------------------------------------- checkpoints


def save_checkpoint(model: FloodGNN, path: str, metrics: dict, data_hash: str) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": model.cfg.to_dict(),
            "rain_scale": float(model.cfg.rain_scale),
            "metrics": metrics,
            "data_hash": data_hash,
        },
        path,
    )


def load_model(model_path: str, device: str = "cpu") -> FloodGNN:
    """Rebuild the architecture from the checkpoint config; weights_only load."""
    ck = torch.load(model_path, map_location=device, weights_only=True)
    for k in ("state_dict", "config", "rain_scale"):
        if k not in ck:
            raise ValueError(f"checkpoint {model_path} missing '{k}'")
    cfg = FloodGNNConfig(**ck["config"])
    model = FloodGNN(cfg)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    model.metrics = ck.get("metrics") or None
    model.checkpoint_metrics = model.metrics
    model.data_hash = ck.get("data_hash", "")
    return model
