"""
Train FloodGNN on a SWMM event dataset.

* per-event splits from events.npz `split`; checkpoint selected on VAL loss only
* test split is never touched here (training/evaluate.py evaluates it once at the end)
* loss: multi-task supervised (see app/models/losses.py)

    python -m training.train --net example1 --epochs 40 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from app.models.gnn import FloodGNN, FloodGNNConfig, save_checkpoint
from app.models.losses import LossWeights, flood_losses
from app.models.tensor_compat import to_numpy, to_tensor
from training.dataset import GraphBatcher, SwmmNet, fit_normalisation, fit_scales, load_swmm


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_events: int = 8
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 10
    train_T: int | None = None       # random-crop length for training (None = full event)
    grad_clip: float = 1.0
    weights: LossWeights = field(default_factory=LossWeights)
    model: dict = field(default_factory=dict)   # overrides for FloodGNNConfig


@dataclass
class TrainResult:
    model: FloodGNN
    history: list
    best_val_loss: float
    best_epoch: int
    train_seconds: float
    scales: dict
    pos_weight: float


def build_model(net: SwmmNet, overrides: dict, scales: dict | None = None) -> FloodGNN:
    scales = scales or fit_scales(net)
    cfg = FloodGNNConfig(node_dim=net.x.shape[1], edge_dim=net.edge_attr.shape[1],
                         elev_col=net.elev_col, maxdepth_col=net.maxdepth_col,
                         rain_scale=scales["rain_scale"], **overrides)
    m = FloodGNN(cfg)
    xm, xs, xl = fit_normalisation(net.x)
    em, es, el = fit_normalisation(net.edge_attr)
    t = to_tensor
    m.set_normalisation(t(xm), t(xs), t(xl), t(em), t(es), t(el),
                        scales["depth_scale"], scales["fdepth_scale"], scales["flow_scale"])
    return m


def _loss(model, batcher, events, scales, pos_w, weights, t0=0, t1=None):
    data, rain, tgt, ei, elev = batcher.batch(events, t0, t1)
    out = model.run(data, rain)
    return flood_losses(out, tgt, ei, elev, scales["depth_scale"], scales["fdepth_scale"],
                        scales["flow_scale"], pos_w, weights)


@torch.no_grad()
def eval_loss(model, batcher, events, scales, pos_w, bs=16) -> float:
    """Val loss with dropout off; excludes the optional balance term so that variants
    are compared on the same four supervised terms."""
    model.eval()
    w = LossWeights(balance=0.0)
    tot, n = 0.0, 0
    for i in range(0, len(events), bs):
        ev = events[i:i + bs]
        _, c = _loss(model, batcher, ev, scales, pos_w, w)
        tot += c["total"] * len(ev); n += len(ev)
    return tot / max(n, 1)


@torch.no_grad()
def predict_gnn(model: FloodGNN, net: SwmmNet, events: np.ndarray, bs: int = 16) -> dict:
    model.eval()
    b = GraphBatcher(net)
    res = {"head": [], "flow": [], "risk": [], "fdepth": []}
    for i in range(0, len(events), bs):
        ev = events[i:i + bs]
        B = len(ev)
        data, rain, _, _, _ = b.batch(ev)
        o = model.run(data, rain)
        T = rain.size(0)
        res["head"].append(to_numpy(o["hydraulic_head"]).reshape(T, B, net.N).transpose(1, 0, 2))
        res["fdepth"].append(to_numpy(o["flood_depth"]).reshape(T, B, net.N).transpose(1, 0, 2))
        res["risk"].append(to_numpy(o["flood_risk"]).reshape(T, B, net.N).transpose(1, 0, 2))
        res["flow"].append(to_numpy(o["edge_flow"]).reshape(T, B, net.E).transpose(1, 0, 2))
    return {k: np.concatenate(v) for k, v in res.items()}


def train_gnn(net: SwmmNet, tc: TrainConfig, seed: int, log_csv: str | None = None,
              verbose: bool = True) -> TrainResult:
    seed_everything(seed)
    scales = fit_scales(net)
    tr_ev, va_ev = net.idx(0), net.idx(1)
    if tr_ev.size == 0 or va_ev.size == 0:
        raise ValueError("need non-empty train and val splits")
    pos = float(net.risk(tr_ev).mean())
    pos_w = float(np.clip((1 - pos) / max(pos, 1e-6), 1.0, 20.0))
    model = build_model(net, tc.model, scales)
    batcher = GraphBatcher(net)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc.epochs)
    rng = np.random.RandomState(seed)

    writer = None
    fh = None
    if log_csv:
        Path(log_csv).parent.mkdir(parents=True, exist_ok=True)
        fh = open(log_csv, "w", newline="")
        writer = csv.DictWriter(fh, fieldnames=["epoch", "lr", "train_total", "train_head",
                                                "train_fdepth", "train_risk", "train_flow",
                                                "val_loss", "seconds"])
        writer.writeheader()

    best, best_ep, best_state, bad = float("inf"), 0, None, 0
    history = []
    t_start = time.perf_counter()
    for ep in range(1, tc.epochs + 1):
        model.train()
        perm = rng.permutation(tr_ev)
        acc = {k: [] for k in ("total", "head", "fdepth", "risk", "flow")}
        for i in range(0, len(perm), tc.batch_events):
            ev = perm[i:i + tc.batch_events]
            t0, t1 = 0, None
            if tc.train_T and net.T > tc.train_T:
                t0 = int(rng.randint(0, net.T - tc.train_T + 1)); t1 = t0 + tc.train_T
            loss, c = _loss(model, batcher, ev, scales, pos_w, tc.weights, t0, t1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()
            for k in acc:
                acc[k].append(c[k])
        sched.step()
        vl = eval_loss(model, batcher, va_ev, scales, pos_w)
        row = {"epoch": ep, "lr": sched.get_last_lr()[0],
               **{f"train_{k}": float(np.mean(v)) for k, v in acc.items()},
               "val_loss": vl, "seconds": time.perf_counter() - t_start}
        history.append(row)
        if writer:
            writer.writerow(row); fh.flush()
        if verbose:
            print(f"ep {ep:3d} train={row['train_total']:.4f} val={vl:.4f} "
                  f"({row['seconds']:.0f}s)", flush=True)
        if vl < best:
            best, best_ep, bad = vl, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= tc.patience:
                break
    if fh:
        fh.close()
    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(model, history, best, best_ep, time.perf_counter() - t_start,
                       scales, pos_w)


def main() -> None:
    from app.config import MODEL_PATH
    from training.metrics import best_threshold, full_report

    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--no-bidirectional", action="store_true")
    ap.add_argument("--train-T", type=int, default=None)
    ap.add_argument("--out", default=str(MODEL_PATH))
    ap.add_argument("--log", default=None)
    a = ap.parse_args()

    net = load_swmm(a.net)
    tc = TrainConfig(epochs=a.epochs, train_T=a.train_T,
                     model={"hidden_dim": a.hidden, "num_layers": a.layers,
                            "bidirectional": not a.no_bidirectional})
    r = train_gnn(net, tc, a.seed, log_csv=a.log)
    va, te = net.idx(1), net.idx(2)
    # threshold from val; test evaluated exactly once, after model selection
    pv = predict_gnn(r.model, net, va)
    thr = best_threshold(pv["risk"].reshape(-1), net.risk(va).reshape(-1))
    pt = predict_gnn(r.model, net, te)
    tr = {"head": net.head[te], "flow": net.flow[te], "risk": net.risk(te), "fdepth": net.fdepth[te]}
    rep = full_report(pt, tr, thr, net.extrap[te])
    rep.pop("per_event", None)
    metrics = {"val_loss": r.best_val_loss, "best_epoch": r.best_epoch, "seed": a.seed,
               "test": json.loads(json.dumps(rep))}
    save_checkpoint(r.model, a.out, metrics, net.data_hash)
    print(json.dumps(metrics["test"]["all"], indent=2))


if __name__ == "__main__":
    main()
