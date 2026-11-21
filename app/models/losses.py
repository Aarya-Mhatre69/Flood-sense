"""
Multi-task supervised loss for FloodGNN (every term is fit to SWMM output).

Terms (all on scale-normalised targets so no term dominates by unit choice):
  head   Huber on depth-above-invert (m / depth_scale); head = invert + depth
  fdepth Huber on log1p(flood_depth / fdepth_scale)
  risk   BCE-with-logits, pos_weight for class imbalance, label = flood_depth > thr
  flow   Huber on edge flow (m3/s / flow_scale), trained directly against SWMM link flow
  balance (optional, default weight 0) Huber on the per-node net-flow residual
         sum_in(Q) - sum_out(Q) against the same residual computed from SWMM flows.
         This is graph-structured supervision, NOT a mass-balance constraint (there is
         no lateral-inflow / storage data to close a real continuity equation).

The previous momentum / boundary / un-sourced-continuity "physics" terms were deleted:
they were vacuous or unreachable and are not claimed to help.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass
class LossWeights:
    head: float = 1.0
    fdepth: float = 1.0
    risk: float = 1.0
    flow: float = 1.0
    balance: float = 0.0


def node_net_flow(q: Tensor, edge_index: Tensor, n_nodes: int) -> Tensor:
    """(T,E) -> (T,N): inflow minus outflow per node."""
    out = torch.zeros(q.size(0), n_nodes, dtype=q.dtype, device=q.device)
    out.index_add_(1, edge_index[1], q)
    out.index_add_(1, edge_index[0], -q)
    return out


def flood_losses(
    out: dict[str, Tensor],
    tgt: dict[str, Tensor],
    edge_index: Tensor,
    elev: Tensor,
    depth_scale: float,
    fdepth_scale: float,
    flow_scale: float,
    pos_weight: float,
    w: LossWeights,
) -> tuple[Tensor, dict[str, float]]:
    """
    out : model.run() output ((T,N,1)/(T,E,1) tensors)
    tgt : {"head":(T,N), "flood_depth":(T,N), "risk":(T,N), "flow":(T,E)}
    elev: (N,) invert elevation (m)
    """
    d_true = (tgt["head"] - elev).clamp(min=0.0)
    d_pred = out["depth"].squeeze(-1)
    l_head = F.huber_loss(d_pred / depth_scale, d_true / depth_scale, delta=1.0)

    fd_pred = out["flood_depth"].squeeze(-1).clamp(min=0.0)
    l_fd = F.huber_loss(torch.log1p(fd_pred / fdepth_scale),
                        torch.log1p(tgt["flood_depth"].clamp(min=0.0) / fdepth_scale), delta=1.0)

    l_risk = F.binary_cross_entropy_with_logits(
        out["risk_logit"].squeeze(-1), tgt["risk"],
        pos_weight=torch.tensor(pos_weight, device=tgt["risk"].device))

    q_pred = out["edge_flow"].squeeze(-1)
    l_flow = F.huber_loss(q_pred / flow_scale, tgt["flow"] / flow_scale, delta=1.0)

    total = w.head * l_head + w.fdepth * l_fd + w.risk * l_risk + w.flow * l_flow
    comps = {"head": l_head.item(), "fdepth": l_fd.item(),
             "risk": l_risk.item(), "flow": l_flow.item()}
    if w.balance > 0:
        n = elev.numel()
        r_pred = node_net_flow(q_pred, edge_index, n) / flow_scale
        r_true = node_net_flow(tgt["flow"], edge_index, n) / flow_scale
        l_bal = F.huber_loss(r_pred, r_true, delta=1.0)
        total = total + w.balance * l_bal
        comps["balance"] = l_bal.item()
    comps["total"] = total.item()
    return total, comps
