"""
Train the node-MLP baseline and export it as a servable checkpoint (``arch: node_mlp``).

This writes the MLP *candidate* (data/graph/model_weights_mlp.pt). Which candidate the API serves
(data/graph/model_weights.pt) is decided by ``python -m training.select_serving``.

    python -m training.export_serving --net synthnet --seed 0 --threads 3
        [--out data/graph/model_weights_mlp.pt]   # then: python -m training.select_serving

``metrics.beats_baselines`` is NOT hand-set: ``beats_baselines()`` recomputes it from
results/eval.json (3-seed mean of the MLP vs dry_state / node_mean / ridge on head RMSE,
flow NSE, flood F1 and PR-AUC).  The exported run's own test report (touched once, after
model and threshold selection on val) is stored next to it.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch

from app.models.gnn import DEFAULT_SERVING, save_checkpoint
from app.models.node_mlp import NodeMLPConfig, ServedNodeMLP
from training.baselines import MLPBaseline
from training.dataset import ROOT, GraphBatcher, fit_normalisation, load_swmm
from training.evaluate import _clean, _truth, _val_thr
from training.metrics import full_report
from training.train import build_model

BASELINES = ("dry_state", "node_mean", "ridge")
# (metric, higher_is_better) compared on the "all" split, mean over seeds
CRITERIA = (("head_rmse_m", False), ("flow_nse", True), ("flood_f1", True), ("flood_pr_auc", True))


def beats_baselines(eval_json: dict, name: str, baselines=BASELINES) -> dict:
    """True only if `name` is better than EVERY baseline on EVERY criterion (3-seed means)."""
    models = eval_json["models"]
    me = models[name]["summary"]["all"]
    detail, ok = {}, True
    for b in baselines:
        if b not in models:
            continue
        other = models[b]["summary"]["all"]
        for m, hi in CRITERIA:
            a, o = me[m]["mean"], other[m]["mean"]
            win = (a > o) if hi else (a < o)
            detail[f"{b}.{m}"] = {"model": round(a, 4), "baseline": round(o, 4), "win": bool(win)}
            ok = ok and bool(win)
    return {"beats_baselines": ok, "criteria": detail}


def build_served(net, mlp: MLPBaseline) -> ServedNodeMLP:
    """Copy a fitted training-side NodeMLP into the servable module (weights + normalisation)."""
    k = mlp.rf.size(-1)
    w = mlp.net_.node[0].out_features
    cfg = NodeMLPConfig(node_dim=net.x.shape[1], edge_dim=net.edge_attr.shape[1], width=w,
                        n_rain_feats=k, elev_col=net.elev_col, maxdepth_col=net.maxdepth_col,
                        rain_scale=mlp.sc["rain_scale"])
    m = ServedNodeMLP(cfg)
    xm, xs, xl = fit_normalisation(net.x)
    em, es, el = fit_normalisation(net.edge_attr)
    t = torch.as_tensor
    m.set_normalisation(t(xm), t(xs), t(xl), t(em), t(es), t(el),
                        mlp.sc["depth_scale"], mlp.sc["fdepth_scale"], mlp.sc["flow_scale"])
    m.node.load_state_dict(mlp.net_.node.state_dict())
    m.edge.load_state_dict(mlp.net_.edge.state_dict())
    return m.eval()


@torch.no_grad()
def parity(net, mlp: MLPBaseline, served: ServedNodeMLP, events: np.ndarray) -> float:
    """max |served.run - MLPBaseline.predict| over head/risk/flow for the given events."""
    ref = mlp.predict(net, events)
    data, rain, _, _, _ = GraphBatcher(net).batch(events)
    o = served.run(data, rain)
    B, T = len(events), rain.size(0)
    head = o["hydraulic_head"].numpy().reshape(T, B, net.N).transpose(1, 0, 2)
    risk = o["flood_risk"].numpy().reshape(T, B, net.N).transpose(1, 0, 2)
    flow = o["edge_flow"].numpy().reshape(T, B, net.E).transpose(1, 0, 2)
    return float(max(np.abs(head - ref["head"]).max(), np.abs(risk - ref["risk"]).max(),
                     np.abs(flow - ref["flow"]).max()))


def main() -> None:
    from app.config import MODEL_PATH

    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="synthnet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=32, help="GNN width used to size the MLP (as eval)")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--mlp-steps", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--eval-json", default=str(ROOT / "results" / "eval.json"))
    ap.add_argument("--out", default=str(Path(MODEL_PATH).with_name("model_weights_mlp.pt")))
    ap.add_argument("--report", default=str(ROOT / "results" / "serving_mlp.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    net = load_swmm(a.net, stride=a.stride)
    ev = json.load(open(a.eval_json))
    va, te = net.idx(1), net.idx(2)
    ref = build_model(net, {"hidden_dim": a.hidden, "num_layers": a.layers})
    mlp = MLPBaseline(sum(p.numel() for p in ref.parameters()), steps=a.mlp_steps).fit(net, a.seed)
    served = build_served(net, mlp)
    drift = parity(net, mlp, served, va[:8])
    if drift > 1e-4:
        raise SystemExit(f"served module disagrees with the trained baseline (max abs diff {drift})")

    thr = _val_thr(net, mlp.predict(net, va))
    rep = full_report(mlp.predict(net, te), _truth(net, te), thr, net.extrap[te])
    rep.pop("per_event", None)
    verdict = beats_baselines(ev, "node_mlp")
    summ = ev["models"]["node_mlp"]["summary"]
    metrics = _clean({
        "variant": "node_mlp", "seed": a.seed, "val_loss": mlp.best_val_loss, "network": net.name,
        "risk_threshold": thr,
        "test": rep,                                   # this checkpoint, test split touched once
        "eval_json_3seed_mean_all": {k: v["mean"] for k, v in summ["all"].items()},
        "eval_json_date": ev.get("date"),
        "beats_baselines": verdict["beats_baselines"],
        "beats_baselines_vs": [b for b in BASELINES if b in ev["models"]],
        "beats_gnn": beats_baselines(ev, "node_mlp", ("gnn",))["beats_baselines"],
        "source": "results/eval.json",
    })
    serving = {**DEFAULT_SERVING, "time_stride": a.stride, "T_train": net.T}
    extra = {"torch": str(torch.__version__), "python": str(platform.python_version()), "seed": a.seed,
             "node_feature_names": ["elevation_m", "max_depth_m", "sub_area_m2", "imperv_pct",
                                    "sub_slope_pct", "in_degree", "out_degree", "is_outfall"],
             "flood_threshold_m": net.flood_thr, "mlp_steps": a.mlp_steps}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(served, a.out, metrics, net.data_hash, serving=serving, extra=extra)
    Path(a.report).write_text(json.dumps(_clean({
        "checkpoint": Path(a.out).relative_to(ROOT).as_posix() if Path(a.out).is_absolute() and ROOT in Path(a.out).parents else str(a.out),
        "arch": "node_mlp", "metrics": metrics, "beats_baselines_detail": verdict["criteria"],
        "parity_max_abs_diff_vs_training_predict": drift, "serving": serving}), indent=2))
    print(json.dumps({"beats_baselines": metrics["beats_baselines"], "beats_gnn": metrics["beats_gnn"],
                      "test_all": metrics["test"]["all"], "parity": drift}, indent=2))


if __name__ == "__main__":
    main()
