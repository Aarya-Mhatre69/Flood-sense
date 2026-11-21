"""
Mandatory baselines, evaluated on exactly the same event splits as the GNN.

  dry_state   zero-rain-response: head = invert elevation, flow = 0, no flooding
  node_mean   per-node climatology of the training events (time-constant prediction)
  ridge       linear regression on [static features, rain-history features, and their
              products]; exact ridge solved from normal equations, lambda chosen on val
  node_mlp    per-node MLP, NO message passing and no recurrent state; sees the same
              static features and hand-built rain-history features (EMAs, cumulative
              rain, running max).  Width chosen so the parameter count ~ the GNN's.

All return dicts of numpy arrays: head (n,T,N), flow (n,T,E), risk (n,T,N) in [0,1],
fdepth (n,T,N).
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.models.losses import LossWeights, flood_losses
from app.models.tensor_compat import to_numpy, to_tensor
from training.dataset import SwmmNet, apply_normalisation, fit_normalisation, fit_scales
from training.train import seed_everything

TAUS = (3.0, 12.0, 48.0)


def rain_features(rain: np.ndarray, rain_scale: float) -> np.ndarray:
    """(S,T) mm/hr -> (S,T,6) causal features."""
    r = rain / rain_scale
    S, T = r.shape
    feats = [r]
    for tau in TAUS:
        a = 1.0 / tau
        e = np.zeros_like(r)
        prev = np.zeros(S, dtype=np.float32)
        for t in range(T):
            prev = prev + a * (r[:, t] - prev)
            e[:, t] = prev
        feats.append(e)
    feats.append(np.log1p(np.cumsum(r, 1)))
    feats.append(np.maximum.accumulate(r, 1))
    return np.stack(feats, -1).astype(np.float32)


# --------------------------------------------------------------------------- trivial


def dry_state(net: SwmmNet, events: np.ndarray) -> dict:
    n = len(events)
    return {"head": np.broadcast_to(net.elev, (n, net.T, net.N)).copy(),
            "flow": np.zeros((n, net.T, net.E), np.float32),
            "risk": np.zeros((n, net.T, net.N), np.float32),
            "fdepth": np.zeros((n, net.T, net.N), np.float32)}


def node_mean_fit(net: SwmmNet):
    tr = net.idx(0)
    return {"head": net.head[tr].mean((0, 1)), "flow": net.flow[tr].mean((0, 1)),
            "risk": net.risk(tr).mean((0, 1)), "fdepth": net.fdepth[tr].mean((0, 1))}


def node_mean_predict(net: SwmmNet, p: dict, events: np.ndarray) -> dict:
    n = len(events)
    return {k: np.broadcast_to(v, (n, net.T, v.shape[0])).copy() for k, v in p.items()}


# --------------------------------------------------------------------------- ridge


def _node_design(net, xn, rf):
    """rf (T,k) -> (T*N, D)"""
    T, k = rf.shape
    N, Fd = xn.shape
    xs = np.broadcast_to(xn, (T, N, Fd))
    r = np.broadcast_to(rf[:, None, :], (T, N, k))
    inter = (xs[..., :, None] * r[..., None, :]).reshape(T, N, Fd * k)
    one = np.ones((T, N, 1), np.float32)
    return np.concatenate([one, xs, r, inter], -1).reshape(T * N, -1)


def _edge_design(net, xn, en, rf):
    T, k = rf.shape
    base = np.concatenate([en, xn[net.edge_index[0]], xn[net.edge_index[1]]], -1)   # (E,D0)
    E, D0 = base.shape
    b = np.broadcast_to(base, (T, E, D0))
    r = np.broadcast_to(rf[:, None, :], (T, E, k))
    inter = (b[..., :, None] * r[..., None, :]).reshape(T, E, D0 * k)
    one = np.ones((T, E, 1), np.float32)
    return np.concatenate([one, b, r, inter], -1).reshape(T * E, -1)


class Ridge:
    LAMS = (1e-4, 1e-2, 1.0, 100.0, 1e4)

    def fit(self, net: SwmmNet) -> "Ridge":
        t0 = time.perf_counter()
        self.sc = fit_scales(net)
        self.fm, self.fs, self.fl = fit_normalisation(net.x)
        self.em, self.es, self.el = fit_normalisation(net.edge_attr)
        self.xn = apply_normalisation(net.x, self.fm, self.fs, self.fl)
        self.en = apply_normalisation(net.edge_attr, self.em, self.es, self.el)
        self.rf_all = rain_features(net.rain, self.sc["rain_scale"])
        stats = {}
        for name, split in (("train", 0), ("val", 1)):
            ev = net.idx(split)
            XtX_n = XtX_e = None
            Xty_n = {"depth": 0, "fdepth": 0, "risk": 0}; Xty_e = 0
            yty = {"depth": 0.0, "fdepth": 0.0, "risk": 0.0, "flow": 0.0}
            cnt_n = cnt_e = 0
            for i in ev:
                Xn = _node_design(net, self.xn, self.rf_all[i]).astype(np.float64)
                Xe = _edge_design(net, self.xn, self.en, self.rf_all[i]).astype(np.float64)
                ys = {"depth": net.depth(i).reshape(-1) / self.sc["depth_scale"],
                      "fdepth": net.fdepth[i].reshape(-1) / self.sc["fdepth_scale"],
                      "risk": net.risk(i).reshape(-1)}
                yf = net.flow[i].reshape(-1) / self.sc["flow_scale"]
                XtX_n = Xn.T @ Xn if XtX_n is None else XtX_n + Xn.T @ Xn
                XtX_e = Xe.T @ Xe if XtX_e is None else XtX_e + Xe.T @ Xe
                for k, y in ys.items():
                    Xty_n[k] = Xty_n[k] + Xn.T @ y; yty[k] += float(y @ y)
                Xty_e = Xty_e + Xe.T @ yf; yty["flow"] += float(yf @ yf)
                cnt_n += Xn.shape[0]; cnt_e += Xe.shape[0]
            stats[name] = (XtX_n, Xty_n, XtX_e, Xty_e, yty, cnt_n, cnt_e)
        Xn_, Yn_, Xe_, Ye_, _, _, _ = stats["train"]
        Vn_, VYn_, Ve_, VYe_, vyty, vcn, vce = stats["val"]
        best = (np.inf, None)
        for lam in self.LAMS:
            w = {}
            tot = 0.0
            for k in ("depth", "fdepth", "risk"):
                A = Xn_ + lam * np.eye(Xn_.shape[0])
                wk = np.linalg.solve(A, Yn_[k]); w[k] = wk
                tot += (vyty[k] - 2 * wk @ VYn_[k] + wk @ Vn_ @ wk) / vcn
            wf = np.linalg.solve(Xe_ + lam * np.eye(Xe_.shape[0]), Ye_); w["flow"] = wf
            tot += (vyty["flow"] - 2 * wf @ VYe_ + wf @ Ve_ @ wf) / vce
            if tot < best[0]:
                best = (tot, lam, w)
        self.val_mse, self.lam, self.w = best
        self.train_seconds = time.perf_counter() - t0
        return self

    def predict(self, net: SwmmNet, events: np.ndarray) -> dict:
        out = {"head": [], "flow": [], "risk": [], "fdepth": []}
        for i in events:
            Xn = _node_design(net, self.xn, self.rf_all[i])
            Xe = _edge_design(net, self.xn, self.en, self.rf_all[i])
            d = np.clip((Xn @ self.w["depth"]) * self.sc["depth_scale"], 0, None)
            out["head"].append((net.elev + d.reshape(net.T, net.N)))
            out["fdepth"].append(np.clip(Xn @ self.w["fdepth"], 0, None).reshape(net.T, net.N)
                                 * self.sc["fdepth_scale"])
            out["risk"].append(np.clip(Xn @ self.w["risk"], 0, 1).reshape(net.T, net.N))
            out["flow"].append((Xe @ self.w["flow"]).reshape(net.T, net.E) * self.sc["flow_scale"])
        return {k: np.stack(v).astype(np.float32) for k, v in out.items()}


# --------------------------------------------------------------------------- node MLP


class NodeMLP(nn.Module):
    """Per-node MLP; no message passing, no recurrence."""

    def __init__(self, f_node: int, f_edge: int, k: int, width: int, sc: dict):
        super().__init__()
        self.node = nn.Sequential(nn.Linear(f_node + k, width), nn.ReLU(),
                                  nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 3))
        self.edge = nn.Sequential(nn.Linear(f_edge + 2 * f_node + k, width), nn.ReLU(),
                                  nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))
        self.sc = sc

    def forward(self, xn, en, ei, rf):
        """rf (T,k) -> dict of (T,N,1)/(T,E,1) (same keys flood_losses expects)."""
        T, k = rf.shape
        N, E = xn.size(0), en.size(0)
        nin = torch.cat([xn.expand(T, N, -1), rf[:, None, :].expand(T, N, k)], -1)
        base = torch.cat([en, xn[ei[0]], xn[ei[1]]], -1)
        ein = torch.cat([base.expand(T, E, -1), rf[:, None, :].expand(T, E, k)], -1)
        o = self.node(nin)
        return {"depth": F.softplus(o[..., :1]) * self.sc["depth_scale"],
                "flood_depth": F.softplus(o[..., 1:2]) * self.sc["fdepth_scale"],
                "risk_logit": o[..., 2:3],
                "edge_flow": self.edge(ein) * self.sc["flow_scale"]}


def _width_for_params(target: int, f_node: int, f_edge: int, k: int) -> int:
    best, bw = None, 8
    for w in range(8, 512):
        p = (f_node + k) * w + w + w * w + w + 3 * w + 3 \
            + (f_edge + 2 * f_node + k) * w + w + w * w + w + w + 1
        if best is None or abs(p - target) < best:
            best, bw = abs(p - target), w
    return bw


class MLPBaseline:
    def __init__(self, target_params: int, steps: int = 3000, t_batch: int = 32, lr: float = 2e-3):
        self.target_params, self.steps, self.t_batch, self.lr = target_params, steps, t_batch, lr

    def fit(self, net: SwmmNet, seed: int, verbose: bool = True) -> "MLPBaseline":
        seed_everything(seed)
        t0 = time.perf_counter()
        self.sc = fit_scales(net)
        fm, fs, fl = fit_normalisation(net.x)
        em, es, el = fit_normalisation(net.edge_attr)
        self.xn = to_tensor(apply_normalisation(net.x, fm, fs, fl))
        self.en = to_tensor(apply_normalisation(net.edge_attr, em, es, el))
        self.ei = to_tensor(net.edge_index)
        self.elev = to_tensor(net.elev)
        self.rf = to_tensor(rain_features(net.rain, self.sc["rain_scale"]))      # (S,T,k)
        k = self.rf.size(-1)
        w = _width_for_params(self.target_params, self.xn.size(1), self.en.size(1), k)
        self.net_ = NodeMLP(self.xn.size(1), self.en.size(1), k, w, self.sc)
        self.n_params = sum(p.numel() for p in self.net_.parameters())
        tr, va = net.idx(0), net.idx(1)
        pos = float(net.risk(tr).mean())
        pos_w = float(np.clip((1 - pos) / max(pos, 1e-6), 1.0, 20.0))
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.steps)
        wts = LossWeights()
        rng = np.random.RandomState(seed)
        head_t, fd_t = to_tensor(net.head), to_tensor(net.fdepth)
        flow_t = to_tensor(net.flow)
        risk_t = (fd_t > net.flood_thr).float()

        def tgts(ev, ts):
            return {"head": head_t[ev, ts], "flood_depth": fd_t[ev, ts],
                    "risk": risk_t[ev, ts], "flow": flow_t[ev, ts]}

        best, best_state = np.inf, None
        for step in range(1, self.steps + 1):
            self.net_.train()
            ev = to_tensor(rng.choice(tr, self.t_batch)); ts = to_tensor(rng.randint(0, net.T, self.t_batch))
            out = self.net_(self.xn, self.en, self.ei, self.rf[ev, ts])
            loss, _ = flood_losses(out, tgts(ev, ts), self.ei, self.elev, self.sc["depth_scale"],
                                   self.sc["fdepth_scale"], self.sc["flow_scale"], pos_w, wts)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
            opt.step(); sched.step()
            if step % 250 == 0 or step == self.steps:
                vl = self._val_loss(net, va, tgts, pos_w)
                if verbose:
                    print(f"mlp step {step} train={loss.item():.4f} val={vl:.4f}", flush=True)
                if vl < best:
                    best = vl
                    best_state = {kk: v.clone() for kk, v in self.net_.state_dict().items()}
        self.net_.load_state_dict(best_state)
        self.best_val_loss = best
        self.train_seconds = time.perf_counter() - t0
        return self

    @torch.no_grad()
    def _val_loss(self, net, va, tgts, pos_w) -> float:
        self.net_.eval()
        tot = 0.0
        for i in va:
            ts = to_tensor(np.arange(0, net.T, 2))
            ev = to_tensor(np.full(len(ts), i))
            out = self.net_(self.xn, self.en, self.ei, self.rf[ev, ts])
            _, c = flood_losses(out, tgts(ev, ts), self.ei, self.elev, self.sc["depth_scale"],
                                self.sc["fdepth_scale"], self.sc["flow_scale"], pos_w, LossWeights())
            tot += c["total"]
        return tot / len(va)

    @torch.no_grad()
    def predict(self, net: SwmmNet, events: np.ndarray) -> dict:
        self.net_.eval()
        out = {"head": [], "flow": [], "risk": [], "fdepth": []}
        for i in events:
            o = self.net_(self.xn, self.en, self.ei, self.rf[int(i)])
            out["head"].append(to_numpy(self.elev + o["depth"].squeeze(-1)))
            out["fdepth"].append(to_numpy(o["flood_depth"].squeeze(-1)))
            out["risk"].append(to_numpy(torch.sigmoid(o["risk_logit"]).squeeze(-1)))
            out["flow"].append(to_numpy(o["edge_flow"].squeeze(-1)))
        return {k: np.stack(v).astype(np.float32) for k, v in out.items()}
