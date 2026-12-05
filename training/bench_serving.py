"""
Measure real serving latency of POST /api/v1/predict (cache-miss, manual rain) and the
rain-response of the served model, then merge the result into results/serving_latency.json.

    python -m training.bench_serving --label before
    python -m training.bench_serving --label after

Each call uses a distinct rainfall value so the response cache never hits. The first
(cold) call is reported separately from the warm median. The rate limiter is raised for
the run only (benchmark traffic, not a security test).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "serving_latency.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--note", default="")
    a = ap.parse_args()

    os.environ.setdefault("RATE_LIMIT_PREDICT", "100000/minute")
    os.environ.setdefault("RATE_LIMIT_DEFAULT", "100000/minute")
    import torch
    from starlette.testclient import TestClient

    from app.main import create_app

    app = create_app()
    with TestClient(app) as c:
        city = next(iter(app.state.graphs), None)
        model = app.state.model
        if city is None or model is None:
            raise SystemExit("need data/graph/<city>.npz and a model checkpoint")

        def call(mm: float) -> tuple[float, dict]:
            t0 = time.perf_counter()
            r = c.post("/api/v1/predict", json={"city_name": city, "rainfall_mm_per_hour": mm,
                                                "use_live_data": False})
            wall = (time.perf_counter() - t0) * 1000
            r.raise_for_status()
            return wall, r.json()

        cold_wall, cold = call(33.33)
        walls, infer = [], []
        for i in range(a.n):
            w, j = call(1.0 + 0.37 * i)
            walls.append(w)
            infer.append(j["summary"]["inference_time_ms"])

        sweep = {}
        for mm in (0, 10, 25, 50, 100, 200):
            _, j = call(float(mm) + 0.001)
            s = j["summary"]
            sweep[str(mm)] = {"flooded_nodes": s["flooded_nodes"], "max_flood_risk": s["max_flood_risk"],
                              "mean_risk": round(sum(n["flood_risk"] for n in j["nodes"]) / len(j["nodes"]), 4),
                              "max_flood_depth_m": s["max_flood_depth_m"]}
        status = cold["model_status"]
        n_nodes = cold["summary"]["total_nodes"]

    def stats(v):
        v = sorted(v)
        return {"median": round(statistics.median(v), 1), "p95": round(v[int(0.95 * (len(v) - 1))], 1),
                "min": round(v[0], 1), "max": round(v[-1], 1)}

    entry = {
        "label": a.label, "note": a.note, "nodes": n_nodes, "model_status": status,
        "model_class": type(model).__name__, "torch_threads": torch.get_num_threads(),
        "n_calls": a.n, "cold_first_call_ms": round(cold_wall, 1),
        "http_wall_ms": stats(walls), "inference_ms_reported": stats(infer),
        "rain_sweep_manual_constant": sweep,
    }
    doc = {"hardware": {"platform": platform.platform(), "logical_cores": os.cpu_count(),
                        "torch": torch.__version__, "python": platform.python_version()},
           "protocol": "POST /api/v1/predict via TestClient, manual constant rain, distinct value per "
                       "call (cache miss), full app lifespan; sequential calls",
           "runs": {}}
    if OUT.exists():
        try:
            doc["runs"] = json.loads(OUT.read_text()).get("runs", {})
        except Exception:
            pass
    doc["runs"][a.label] = entry
    OUT.write_text(json.dumps(doc, indent=2))
    print(json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()
