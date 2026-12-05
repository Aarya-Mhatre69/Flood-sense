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
    ap.add_argument("--out", default=str(ROOT / "data" / "graph" / "model_weights.pt"))
    ap.add_argument("--report", default=str(ROOT / "results" / "serving_model.json"))
    a = ap.parse_args()

    ev = json.load(open(ROOT / "results" / "eval.json"))
    steady = json.load(open(ROOT / "results" / "steady_rain_check.json"))
    bundle = load_all_graphs()["synthnet"]
    gate, sanity = {}, {}
    for name, rel in CANDIDATES.items():
        p = ROOT / rel
        if not p.is_file():
            continue
        m = load_model(str(p))
        warmup(m, bundle)
        gate[name], sanity[name] = bool(m.sanity.get("ok")), m.sanity
    d = decide(ev, steady, gate)
    shutil.copyfile(ROOT / CANDIDATES[d["chosen"]], a.out)
    report = {"date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
              "served": Path(a.out).resolve().relative_to(ROOT).as_posix(), "source": CANDIDATES[d["chosen"]],
              "rule": __doc__.split("Rule, in order:")[1].split("python -m")[0].strip(),
              "evidence": ["results/eval.json", "results/steady_rain_check.json"],
              **d, "rain_gate": sanity}
    Path(a.report).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("chosen", "wins")}, indent=1))


if __name__ == "__main__":
    main()
