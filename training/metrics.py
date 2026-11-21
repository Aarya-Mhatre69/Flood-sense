"""Evaluation metrics on numpy arrays. Heads in metres, flows in m3/s."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def _rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))


def nse(pred, true) -> float:
    den = float(np.sum((true - true.mean()) ** 2))
    return float(1.0 - np.sum((pred - true) ** 2) / den) if den > 0 else float("nan")


def prf(prob: np.ndarray, y: np.ndarray, thr: float) -> dict:
    p = prob >= thr
    t = y > 0.5
    tp = float(np.sum(p & t)); fp = float(np.sum(p & ~t)); fn = float(np.sum(~p & t))
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return {"f1": f1, "precision": prec, "recall": rec}


def best_threshold(prob: np.ndarray, y: np.ndarray) -> float:
    """Threshold maximising F1 (call on VALIDATION data only)."""
    best, bt = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 19):
        f = prf(prob, y, t)["f1"]
        if f > best:
            best, bt = f, float(t)
    return bt


def split_metrics(pred: dict, tr: dict, thr: float) -> dict:
    """
    pred/tr: head (n,T,N), flow (n,T,E), risk (n,T,N) [prob for pred, 0/1 for truth],
             fdepth (n,T,N)
    """
    y = tr["risk"].reshape(-1)
    pr = pred["risk"].reshape(-1)
    m = {
        "head_rmse_m": _rmse(pred["head"], tr["head"]),
        "head_mae_m": float(np.mean(np.abs(pred["head"] - tr["head"]))),
        "flow_rmse_m3s": _rmse(pred["flow"], tr["flow"]),
        "flow_nse": nse(pred["flow"].reshape(-1), tr["flow"].reshape(-1)),
        "flood_depth_rmse_m": _rmse(pred["fdepth"], tr["fdepth"]),
        "flood_prevalence": float(y.mean()),
        "risk_threshold": thr,
        "flood_pr_auc": float(average_precision_score(y > 0.5, pr)) if 0 < y.sum() else float("nan"),
    }
    m.update({f"flood_{k}": v for k, v in prf(pr, y, thr).items()})
    return m


def per_event(pred: dict, tr: dict, thr: float) -> dict:
    n = tr["head"].shape[0]
    hr, fr, f1 = [], [], []
    for i in range(n):
        hr.append(_rmse(pred["head"][i], tr["head"][i]))
        fr.append(_rmse(pred["flow"][i], tr["flow"][i]))
        yi = tr["risk"][i]
        f1.append(prf(pred["risk"][i], yi, thr)["f1"] if yi.sum() > 0 else float("nan"))
    return {"head_rmse_m": hr, "flow_rmse_m3s": fr, "flood_f1": f1}


def full_report(pred: dict, tr: dict, thr: float, extrap: np.ndarray) -> dict:
    rep = {"all": split_metrics(pred, tr, thr)}
    def sub(d, k):
        return {kk: v[k] for kk, v in d.items()}
    if extrap.any():
        rep["extrap"] = split_metrics(sub(pred, extrap), sub(tr, extrap), thr)
    if (~extrap).any() and extrap.any():
        rep["in_distribution"] = split_metrics(sub(pred, ~extrap), sub(tr, ~extrap), thr)
    pe = per_event(pred, tr, thr)
    rep["per_event"] = {k: [None if np.isnan(x) else float(x) for x in v] for k, v in pe.items()}
    return rep
