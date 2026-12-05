"""Steady-rain check: real SWMM vs the served models under constant rain.

The models were trained on 400 shaped design storms. The startup gate (app.api.inference.rain_response) feeds them
constant rain, where the served MLP and the GNN disagree strongly. This script asks SWMM what actually happens:
constant rain from a dry start for 8 h (the models' 24 x 20-min window), state at the end of hour 8.

    python scripts/steady_rain_check.py            # -> results/steady_rain_check.json
    python scripts/steady_rain_check.py --net navi_mumbai   # candidates data/graph/navi_mumbai.{gnn,mlp}.pt
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from app.api.graph_store import load_all_graphs  # noqa: E402
from app.api.inference import FLOODED_DEPTH_M, run_model  # noqa: E402
from app.models.gnn import load_model  # noqa: E402
from swmm import load_net  # noqa: E402
from swmm.runner import run_event  # noqa: E402
from swmm.storms import STEP_MIN  # noqa: E402

LEVELS = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 75.0, 100.0, 150.0, 200.0]
HOURS = 8
MODELS = {"node_mlp": "data/graph/model_weights_mlp.pt", "gnn": "data/graph/model_weights_gnn.pt"}


def candidates(net_name: str) -> dict:
    if net_name == "synthnet":
        return MODELS
    return {"node_mlp": f"data/graph/{net_name}.mlp.pt", "gnn": f"data/graph/{net_name}.gnn.pt"}


def out_path(net_name: str) -> Path:
    return ROOT / "results" / ("steady_rain_check.json" if net_name == "synthnet" else f"steady_rain_check_{net_name}.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="synthnet")
    a = ap.parse_args()
    net = load_net(a.net, ROOT)
    T = HOURS * 60 // STEP_MIN
    nonout = ~net.is_outfall

    truth = []
    with tempfile.TemporaryDirectory(prefix="fs_steady_") as wd:
        for lv in LEVELS:
            res = run_event(net, np.full(T, lv, np.float32), T, workdir=wd)
            fd = np.maximum(res["depth"][-1] - net.max_depth, 0.0); fd[~nonout] = 0.0
            truth.append({"head": res["head"][-1], "fd": fd, "cont": float(res["routing_cont_pct"])})
            print(f"SWMM {lv:6.1f} mm/h: flooded {int((fd > FLOODED_DEPTH_M).sum())}/{len(fd)}  "
                  f"max depth {fd.max():.3f} m  continuity {res['routing_cont_pct']:+.2f}%", flush=True)

    bundle = load_all_graphs()[a.net]
    out = {"date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "what": f"constant rain from dry for {HOURS} h on {a.net}; SWMM state vs model output at the end of hour {HOURS}",
           "flooded_definition_m": FLOODED_DEPTH_M, "levels_mm_hr": LEVELS, "n_nodes": int(len(net.node_ids)),
           "swmm": {"flooded_nodes": [int((t["fd"] > FLOODED_DEPTH_M).sum()) for t in truth],
                    "max_flood_depth_m": [round(float(t["fd"].max()), 3) for t in truth],
                    "routing_continuity_pct": [round(t["cont"], 3) for t in truth]},
           "models": {}}
    for name, path in candidates(a.net).items():
        if not (ROOT / path).is_file():
            continue
        m = load_model(str(ROOT / path), device="cpu")
        res = run_model(m, bundle, np.stack([np.full(HOURS, lv, np.float32) for lv in LEVELS]))
        rows = {"checkpoint": path, "flooded_nodes": [], "flood_agreement": [], "head_rmse_m": [], "flood_depth_rmse_m": []}
        for i, t in enumerate(truth):
            pf, tf = res["depth_m"][i] > FLOODED_DEPTH_M, t["fd"] > FLOODED_DEPTH_M
            rows["flooded_nodes"].append(int(pf.sum()))
            rows["flood_agreement"].append(round(float((pf == tf)[nonout].mean()), 3))
            rows["head_rmse_m"].append(round(float(np.sqrt(np.mean((res["head_m"][i] - t["head"]) ** 2))), 3))
            rows["flood_depth_rmse_m"].append(round(float(np.sqrt(np.mean((res["depth_m"][i] - t["fd"]) ** 2))), 3))
        rows["mean_flood_agreement"] = round(float(np.mean(rows["flood_agreement"])), 3)
        rows["mean_head_rmse_m"] = round(float(np.mean(rows["head_rmse_m"])), 3)
        out["models"][name] = rows
        print(name, "flooded", rows["flooded_nodes"], "agreement", rows["mean_flood_agreement"], "head rmse", rows["mean_head_rmse_m"])
    p = out_path(a.net)
    p.write_text(json.dumps(out, indent=2))
    print(f"wrote {p.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
