"""
Pick the model the API serves, from recorded evidence only, and install it as data/graph/model_weights.pt.

Candidates (checkpoints written by training):
    gnn       data/graph/model_weights_gnn.pt   (training.evaluate --merge: best GNN seed on val loss)
    node_mlp  data/graph/model_weights_mlp.pt   (training.export_serving)

Rule, in order:
  1. Required: beats every simple baseline on every test score (results/eval.json, 3-seed means).
  2. Required: passes the startup rain-response gate (no flooding when dry, risk rises with rain).
  3. Among the rest, most wins over the other candidate on five scores: test head RMSE, flow NSE, flood F1,
     flood PR-AUC (results/eval.json) and flood/no-flood agreement with real SWMM under steady rain of 0-50 mm/h
     (results/steady_rain_check.json; above 50 mm/h for 8 h both are far outside training).
     A tie keeps the cheaper model (node_mlp).

    python -m training.select_serving            # writes model_weights.pt + results/serving_model.json
    python -m training.select_serving --net navi_mumbai   # data/graph/navi_mumbai.model.pt (per-city model)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np

from training.dataset import ROOT

CANDIDATES = {"gnn": "data/graph/model_weights_gnn.pt", "node_mlp": "data/graph/model_weights_mlp.pt"}
SCORES = (("head_rmse_m", False), ("flow_nse", True), ("flood_f1", True), ("flood_pr_auc", True))
STEADY_MAX_MM_HR = 50.0


def steady_agreement(steady: dict, name: str, max_mm_hr: float = STEADY_MAX_MM_HR) -> float:
    lv = np.asarray(steady["levels_mm_hr"])
    agr = np.asarray(steady["models"][name]["flood_agreement"])
    return float(agr[lv <= max_mm_hr].mean())


def paths(net: str) -> tuple[dict, Path, Path, Path, Path]:
    """candidates, served checkpoint, report, eval json, steady-rain json for a network."""
    g, r = ROOT / "data" / "graph", ROOT / "results"
    if net == "synthnet":
        return ({k: ROOT / v for k, v in CANDIDATES.items()}, g / "model_weights.pt", r / "serving_model.json",
                r / "eval.json", r / "steady_rain_check.json")
    return ({"gnn": g / f"{net}.gnn.pt", "node_mlp": g / f"{net}.mlp.pt"}, g / f"{net}.model.pt",
            r / f"serving_model_{net}.json", r / f"eval_{net}.json", r / f"steady_rain_check_{net}.json")


def decide(ev: dict, steady: dict, gate: dict[str, bool]) -> dict:
    """Pure decision from the evidence dicts (tested in tests/ml)."""
    from training.export_serving import beats_baselines

    rows = {}
    for name in CANDIDATES:
        if name not in ev["models"]:
            continue
        s = ev["models"][name]["summary"]["all"]
        rows[name] = {"beats_baselines": beats_baselines(ev, name)["beats_baselines"],
                      "rain_gate_ok": bool(gate.get(name, False)),
                      **{k: round(s[k]["mean"], 4) for k, _ in SCORES},
                      "steady_rain_agreement_0_50": round(steady_agreement(steady, name), 4)}
    ok = [n for n, r in rows.items() if r["beats_baselines"] and r["rain_gate_ok"]]
    if not ok:
        raise SystemExit(f"no candidate passes the required checks: {rows}")
    wins = {n: 0 for n in ok}
    if len(ok) == 2:
        a, b = ok
        for k, hi in (*SCORES, ("steady_rain_agreement_0_50", True)):
            x, y = rows[a][k], rows[b][k]
            if x != y:
                wins[a if (x > y) == hi else b] += 1
    best = max(ok, key=lambda n: (wins[n], n == "node_mlp"))
    return {"chosen": best, "wins": wins, "candidates": rows}


def main() -> None:
    from app.api.graph_store import load_all_graphs
    from app.api.inference import warmup
    from app.models.gnn import load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="synthnet")
    a = ap.parse_args()
    cands, out, report_p, ev_p, steady_p = paths(a.net)

    ev = json.load(open(ev_p))
    steady = json.load(open(steady_p))
    bundle = load_all_graphs()[a.net]
    gate, sanity = {}, {}
    for name, p in cands.items():
        if not p.is_file():
            continue
        m = load_model(str(p))
        warmup(m, bundle)
        gate[name], sanity[name] = bool(m.sanity.get("ok")), m.sanity
    d = decide(ev, steady, gate)
    shutil.copyfile(cands[d["chosen"]], out)
    rel = lambda p: p.resolve().relative_to(ROOT).as_posix()  # noqa: E731
    report = {"date": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "network": a.net,
              "served": rel(out), "source": rel(cands[d["chosen"]]),
              "rule": __doc__.split("Rule, in order:")[1].split("python -m")[0].strip(),
              "evidence": [rel(ev_p), rel(steady_p)],
              **d, "rain_gate": sanity}
    report_p.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("chosen", "wins")}, indent=1))


if __name__ == "__main__":
    main()
