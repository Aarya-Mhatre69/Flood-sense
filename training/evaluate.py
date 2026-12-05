"""
Held-out-event evaluation of the GNN against mandatory baselines -> results/eval.json.

Protocol
--------
* splits are per whole SWMM event (events.npz `split`); nothing is windowed
* every NN is trained per seed, its checkpoint chosen on VAL loss, the risk decision
  threshold chosen on VAL, and the TEST split is predicted exactly once afterwards
* metrics: head RMSE/MAE (m), flow RMSE (m3/s) / NSE, flood F1 / precision / recall,
  flood prevalence, PR-AUC; overall, on the `extrap` subset, and per event
* models: dry_state, node_mean, ridge, node_mlp (no message passing), and the GNN plus
  ablations: gnn_unidirectional, gnn_no_mp (message passing off), gnn_balance

    python -m training.evaluate --net synthnet --job baselines
    python -m training.evaluate --net synthnet --job gnn:gnn:0   # variant gnn, seed 0
    python -m training.evaluate --net synthnet --job mlp:0
    python -m training.evaluate --net synthnet --merge           # -> results/eval.json
Jobs write results/parts/*.json (+ checkpoints) so they can run in parallel processes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
from pathlib import Path

import numpy as np
import torch

from app.models.gnn import save_checkpoint
from app.models.losses import LossWeights
from training.baselines import MLPBaseline, Ridge, dry_state, node_mean_fit, node_mean_predict
from training.dataset import ROOT, load_swmm, sanity
from training.metrics import best_threshold, full_report
from training.train import TrainConfig, predict_gnn, train_gnn

HEADLINE = ["head_rmse_m", "head_mae_m", "flow_rmse_m3s", "flow_nse", "flood_f1",
            "flood_precision", "flood_recall", "flood_pr_auc", "flood_depth_rmse_m"]


def hardware() -> dict:
    cpu = platform.processor()
    try:
        import subprocess
        cpu = subprocess.run(["wmic", "cpu", "get", "name"], capture_output=True, text=True,
                             timeout=10).stdout.split("\n")[1].strip() or cpu
    except Exception:
        pass
    return {"platform": platform.platform(), "cpu": cpu, "logical_cores": __import__("os").cpu_count(),
            "torch": torch.__version__, "device": "cpu", "torch_threads": torch.get_num_threads(),
            "python": platform.python_version()}


def _truth(net, ev):
    return {"head": net.head[ev], "flow": net.flow[ev], "risk": net.risk(ev), "fdepth": net.fdepth[ev]}


def _score(net, pred_val, pred_test):
    va, te = net.idx(1), net.idx(2)
    thr = best_threshold(pred_val["risk"].reshape(-1), net.risk(va).reshape(-1))
    return full_report(pred_test, _truth(net, te), thr, net.extrap[te])


def _agg(runs: list[dict]) -> dict:
    out = {}
    for scope in ("all", "extrap", "in_distribution"):
        rows = [r["test"][scope] for r in runs if scope in r["test"]]
        if not rows:
            continue
        out[scope] = {}
        for k in HEADLINE:
            v = np.array([r[k] for r in rows], dtype=float)
            out[scope][k] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v)), "n_seeds": len(v)}
    return out


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else float(o)
    return o



SPECS = {
    "gnn": ({}, LossWeights()),
    "gnn_unidirectional": ({"bidirectional": False}, LossWeights()),
    "gnn_no_mp": ({"message_passing": False}, LossWeights()),
    "gnn_balance": ({}, LossWeights(balance=0.1)),
}


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(_clean(obj), f)


def _val_thr(net, pv):
    return best_threshold(pv["risk"].reshape(-1), net.risk(net.idx(1)).reshape(-1))


def job_baselines(net, parts: Path):
    va, te = net.idx(1), net.idx(2)
    r = _score(net, dry_state(net, va), dry_state(net, te))
    _write(parts / "dry_state.json", {"name": "dry_state", "n_params": 0,
                                      "run": {"seed": None, "train_seconds": 0.0, "test": r}})
    nm = node_mean_fit(net)
    r = _score(net, node_mean_predict(net, nm, va), node_mean_predict(net, nm, te))
    _write(parts / "node_mean.json", {"name": "node_mean", "n_params": int(sum(v.size for v in nm.values())),
                                      "run": {"seed": None, "train_seconds": 0.0, "test": r}})
    rg = Ridge().fit(net)
    r = _score(net, rg.predict(net, va), rg.predict(net, te))
    _write(parts / "ridge.json", {"name": "ridge", "n_params": int(sum(w.size for w in rg.w.values())),
                                  "run": {"seed": None, "train_seconds": rg.train_seconds,
                                          "lambda": rg.lam, "test": r}})


def job_gnn(net, parts: Path, variant: str, seed: int, a):
    va, te = net.idx(1), net.idx(2)
    mo, w = SPECS[variant]
    tc = TrainConfig(epochs=a.epochs, batch_events=a.batch_events, train_T=a.train_T,
                     model={"hidden_dim": a.hidden, "num_layers": a.layers, **mo}, weights=w)
    tr = train_gnn(net, tc, seed, log_csv=str(parts / f"train_{variant}_s{seed}.csv"), verbose=True)
    n_params = sum(p.numel() for p in tr.model.parameters())
    thr = _val_thr(net, predict_gnn(tr.model, net, va))
    pt = predict_gnn(tr.model, net, te)        # test touched once per trained model
    rep = full_report(pt, _truth(net, te), thr, net.extrap[te])
    run = {"seed": seed, "train_seconds": tr.train_seconds, "best_epoch": tr.best_epoch,
           "val_loss": tr.best_val_loss, "epochs_run": len(tr.history), "test": rep}
    _write(parts / f"{variant}_s{seed}.json", {"name": variant, "n_params": n_params, "run": run})
    summ = {k: v for k, v in rep.items() if k != "per_event"}
    save_checkpoint(tr.model, str(parts / f"{variant}_s{seed}.pt"),
                    {"seed": seed, "variant": variant, "selected_on": "val_loss",
                     "val_loss": tr.best_val_loss, "network": net.name, "test": _clean(summ)},
                    net.data_hash)


def job_ckpt(net, parts: Path, ckpt: str, name: str, a):
    """Score an already-trained GNN checkpoint with the same protocol as job_gnn (threshold on val, test once)."""
    from app.models.gnn import load_model
    model = load_model(ckpt, device="cpu")
    meta = getattr(model, "metrics", None) or {}
    va, te = net.idx(1), net.idx(2)
    thr = _val_thr(net, predict_gnn(model, net, va))
    rep = full_report(predict_gnn(model, net, te), _truth(net, te), thr, net.extrap[te])
    run = {"seed": meta.get("seed", 0), "train_seconds": float(meta.get("train_seconds", 0.0) or 0.0),
           "best_epoch": meta.get("best_epoch"), "val_loss": meta.get("val_loss"), "source_checkpoint": Path(ckpt).name,
           "test": rep}
    _write(parts / f"{name}_s{run['seed']}.json",
           {"name": name, "n_params": sum(p.numel() for p in model.parameters()), "run": run})
    print(json.dumps({k: v for k, v in _clean(rep).get("all", {}).items()}, indent=1))


def job_mlp(net, parts: Path, seed: int, a):
    from training.train import build_model
    va, te = net.idx(1), net.idx(2)
    ref = build_model(net, {"hidden_dim": a.hidden, "num_layers": a.layers})
    gp = sum(p.numel() for p in ref.parameters())
    m = MLPBaseline(gp, steps=a.mlp_steps).fit(net, seed, verbose=True)
    thr = _val_thr(net, m.predict(net, va))
    rep = full_report(m.predict(net, te), _truth(net, te), thr, net.extrap[te])
    _write(parts / f"node_mlp_s{seed}.json", {"name": "node_mlp", "n_params": m.n_params,
           "run": {"seed": seed, "train_seconds": m.train_seconds, "val_loss": m.best_val_loss, "test": rep}})


def merge(net, parts: Path, out: Path, model_out: str, a):
    import shutil
    by: dict = {}
    for f in sorted(parts.glob("*.json")):
        d = json.load(open(f))
        e = by.setdefault(d["name"], {"n_params": d["n_params"], "runs": []})
        e["runs"].append(d["run"])
    va, te = net.idx(1), net.idx(2)
    result = {
        "hardware": hardware(), "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "network": net.name, "data_hash": net.data_hash, "time_stride": a.stride,
        "dt_minutes": 5 * a.stride, "T_steps": net.T,
        "seeds": sorted({r["seed"] for e in by.values() for r in e["runs"] if r["seed"] is not None}),
        "n_events": {"total": net.S, "train": int(net.idx(0).size), "val": int(va.size),
                     "test": int(te.size), "test_extrap": int(net.extrap[te].sum())},
        "flood_threshold_m": net.flood_thr, "dataset_sanity": sanity(net),
        "gnn_hyperparams": {"hidden_dim": a.hidden, "num_layers": a.layers, "epochs": a.epochs,
                            "batch_events": a.batch_events},
        "protocol": "per-event splits; ckpt + risk threshold chosen on val; test predicted once per model",
        "models": {}, "per_event_seed0": {},
    }
    for name, e in by.items():
        runs = sorted(e["runs"], key=lambda r: (r["seed"] is None, r["seed"] or 0))
        result["models"][name] = {
            "n_params": e["n_params"],
            "per_seed": [{**r, "test": {k: v for k, v in r["test"].items() if k != "per_event"}} for r in runs],
            "summary": _agg(runs), "mean_train_seconds": float(np.mean([r["train_seconds"] for r in runs]))}
        if runs[0]["test"].get("per_event"):
            result["per_event_seed0"][name] = runs[0]["test"]["per_event"]
    if "gnn" in by:
        best = min(by["gnn"]["runs"], key=lambda r: r["val_loss"])
        Path(model_out).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parts / f"gnn_s{best['seed']}.pt", model_out)
        try:
            ck_path = Path(model_out).resolve().relative_to(ROOT).as_posix()
        except ValueError:
            ck_path = Path(model_out).name
        result["checkpoint"] = {"path": ck_path, "variant": "gnn", "seed": best["seed"],
                                "selected_on": "val_loss (not test)"}
    _write(out, result)
    print(f"wrote {out}")


def main() -> None:
    from app.config import MODEL_PATH

    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--job", default=None, help="baselines | gnn:<variant>:<seed> | mlp:<seed> | ckpt:<path>:<name>")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--train-T", type=int, default=None)
    ap.add_argument("--batch-events", type=int, default=8)
    ap.add_argument("--mlp-steps", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--parts-dir", default=str(ROOT / "results" / "parts"))
    ap.add_argument("--out", default=str(ROOT / "results" / "eval.json"))
    ap.add_argument("--model-out", default=str(MODEL_PATH.with_name("model_weights_gnn.pt")),
                    help="GNN candidate checkpoint (best seed on val loss). The served model is chosen by "
                         "python -m training.select_serving")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    net = load_swmm(a.net, stride=a.stride)
    rep = sanity(net)
    if not rep["ok"]:
        raise SystemExit(f"dataset sanity failed: {rep}")
    parts = Path(a.parts_dir)
    if a.merge:
        merge(net, parts, Path(a.out), a.model_out, a)
    elif a.job == "baselines":
        job_baselines(net, parts)
    elif a.job and a.job.startswith("gnn:"):
        _, v, s = a.job.split(":")
        job_gnn(net, parts, v, int(s), a)
    elif a.job and a.job.startswith("ckpt:"):
        _, path, name = a.job.split(":", 2) if a.job.count(":") == 2 else (None, *a.job[5:].rsplit(":", 1))
        job_ckpt(net, parts, path, name, a)
    elif a.job and a.job.startswith("mlp:"):
        job_mlp(net, parts, int(a.job.split(":")[1]), a)
    else:
        ap.error("need --job or --merge")


if __name__ == "__main__":
    main()
