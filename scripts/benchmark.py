"""
FloodSense - honest speed benchmark: real SWMM wall-clock vs measured model inference.

Nothing here is assumed. The SWMM side comes from (a) the solver wall-clock recorded
per event in data/swmm/<net>/events.npz when the dataset was generated and (b) a live
re-timing of N events right now on this machine (a subprocess in .venv-swmm if the
current interpreter has no pyswmm). The model side is timed here, on the SAME network
(data/swmm/<net>/graph.npz) and hardware. If either side is missing, no speedup number
is produced - only a refusal message.

Usage
-----
  python scripts/benchmark.py --net synthnet --model data/graph/model_weights.pt
  python scripts/benchmark.py --net synthnet --model ckpt.pt --live-events 10 --threads 1,8

Unit of work (stated, not hidden)
---------------------------------
  SWMM : ONE full storm event: T steps (default 96 x 5 min = 8 h), whole network.
  Model: ONE forward() call = the per-node outputs the contract defines (head, flood
         depth, risk, edge flow) for one rain window. `speedup_per_forward` divides one
         SWMM event by one forward call; `speedup_full_trajectory` divides it by
         T forward calls (one per output step), the like-for-like cost if a full
         T-step trajectory is wanted. Both are reported, with the configuration.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

VENV_PY = ROOT / ".venv-swmm" / "Scripts" / "python.exe"
if not VENV_PY.exists():
    VENV_PY = ROOT / ".venv-swmm" / "bin" / "python"


def stats(xs):
    xs = np.asarray(xs, float)
    return dict(n=int(xs.size), median=float(np.median(xs)), mean=float(xs.mean()),
                p95=float(np.percentile(xs, 95)), min=float(xs.min()), max=float(xs.max()))


# ------------------------------------------------------------------ SWMM side
def worker(args):
    """Runs inside an interpreter that has pyswmm; prints JSON with live solver timings."""
    from swmm.network import build_network
    from swmm.runner import time_only
    meta = json.loads((Path(args.data) / args.net / "graph.json").read_text())
    ev = np.load(Path(args.data) / args.net / "events.npz")
    g = np.load(Path(args.data) / args.net / "graph.npz")
    net = build_network(**meta["build_params"])
    assert list(g["node_ids"]) == list(net.node_ids), "rebuilt network differs from dataset graph"
    S, T = ev["rain"].shape
    rng = np.random.default_rng(0)
    pick = rng.choice(S, size=min(args.live_events, S), replace=False)
    with tempfile.TemporaryDirectory() as wd:
        time_only(net, ev["rain"][pick[0]].astype(float), T, wd)           # warm-up (not counted)
        ts = [time_only(net, ev["rain"][int(i)].astype(float), T, wd) for i in pick]
    print("JSON:" + json.dumps(dict(times=ts, events=[int(i) for i in pick], T=int(T))))


def swmm_live(args):
    try:
        import pyswmm  # noqa: F401
        cmd = [sys.executable]
    except ImportError:
        if not VENV_PY.exists():
            return None, "pyswmm not importable and .venv-swmm not found"
        cmd = [str(VENV_PY)]
    cmd += [str(Path(__file__).resolve()), "--worker", "--net", args.net, "--data", args.data,
            "--live-events", str(args.live_events)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("JSON:"):
            return json.loads(line[5:]), None
    return None, f"live SWMM re-timing failed: {r.stderr[-500:] or r.stdout[-500:]}"


# ------------------------------------------------------------------ model side
def load_graph_data(net_dir):
    import torch
    from torch_geometric.data import Data
    g = np.load(net_dir / "graph.npz")
    x = (g["node_features"] - g["node_feat_mean"]) / g["node_feat_std"]
    ea = (g["edge_attr"] - g["edge_feat_mean"]) / g["edge_feat_std"]
    return Data(x=torch.tensor(x, dtype=torch.float32),
                edge_index=torch.tensor(g["edge_index"], dtype=torch.long),
                edge_attr=torch.tensor(ea, dtype=torch.float32)), int(x.shape[0])


def time_model(model, data, rain_T, N, threads, batch, iters, warmup):
    import torch
    torch.set_num_threads(threads)
    rain = torch.rand(rain_T, N, 1) * 100.0
    if batch > 1:
        from torch_geometric.data import Batch
        d = Batch.from_data_list([data.clone() for _ in range(batch)])
        rain = torch.rand(rain_T, N * batch, 1) * 100.0
    else:
        d = data
    ts = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(d, rain)
        for _ in range(iters):
            t0 = time.perf_counter()
            model(d, rain)
            ts.append(time.perf_counter() - t0)
    return ts


def refuse(msg, out_path, partial):
    print("\n  BENCHMARK REFUSED - no speedup number will be reported.")
    print(f"  Reason: {msg}\n")
    partial["speedup"] = None
    partial["refusal_reason"] = msg
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(partial, indent=2))
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description="Honest SWMM-vs-model benchmark")
    ap.add_argument("--net", default="synthnet")
    ap.add_argument("--data", default=str(ROOT / "data" / "swmm"))
    ap.add_argument("--model", default=str(ROOT / "data" / "graph" / "model_weights.pt"))
    ap.add_argument("--live-events", type=int, default=10, help="events re-timed live with SWMM")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8, help="batched-mode batch size")
    ap.add_argument("--threads", default="1,default", help="torch thread counts, e.g. 1,8,default")
    ap.add_argument("--out", default=str(ROOT / "results" / "benchmark.json"))
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args)

    net_dir = Path(args.data) / args.net
    out = dict(date=dt.datetime.now().astimezone().isoformat(timespec="seconds"), network=args.net,
               hardware=dict(cpu=platform.processor(), logical_cores=os.cpu_count(), os=platform.platform(),
                             python=platform.python_version()),
               unit_of_work=__doc__.split("Unit of work (stated, not hidden)")[1].strip())
    # ---- SWMM
    ev_path = net_dir / "events.npz"
    if not ev_path.exists():
        refuse(f"SWMM dataset missing at {ev_path}; run scripts/gen_swmm_dataset.py first", args.out, out)
    ev = np.load(ev_path)
    S, T = ev["rain"].shape
    recorded = stats(ev["swmm_wall_s"])
    live, err = swmm_live(args)
    if live is None:
        refuse(err, args.out, out)
    live_stats = stats(live["times"])
    out["swmm"] = dict(
        recorded_at_dataset_generation_s=recorded, live_retime_s=live_stats, live_events=live["events"],
        T_steps=T, n_nodes=int(ev["head"].shape[2]), n_edges=int(ev["flow"].shape[2]),
        definition="solver wall-clock per full event (open+init+all steps+close), single-threaded, "
                   "excl. result extraction and .inp writing")
    # ---- model
    mp = Path(args.model)
    if not mp.exists():
        out["model"] = None
        refuse(f"model checkpoint not found at {mp}. SWMM side measured (median "
               f"{live_stats['median']:.2f}s/event live, {recorded['median']:.2f}s recorded) but "
               "without a trained model there is nothing to compare; train first.", args.out, out)
    try:
        import torch

        from app.models.gnn import load_model
        ckpt = torch.load(mp, map_location="cpu", weights_only=True)
        model = load_model(str(mp))
        model.eval()
        data, N = load_graph_data(net_dir)
    except Exception as exc:  # contract mismatch, missing torch/PyG, etc.
        refuse(f"could not load model/graph per contract ({type(exc).__name__}: {exc})", args.out, out)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    rain_T = int(cfg.get("seq_len", cfg.get("model_seq_len", 12)))
    tcounts = [torch.get_num_threads() if t == "default" else int(t) for t in args.threads.split(",")]
    default_threads = torch.get_num_threads()
    runs = []
    try:
        for th in tcounts:
            for b in (1, args.batch):
                ts = time_model(model, data, rain_T, N, th, b, args.iters, args.warmup)
                s = stats(ts)
                s.update(torch_threads=th, batch=b, rain_window_steps=rain_T,
                         per_graph_median_s=s["median"] / b)
                runs.append(s)
                print(f"  threads={th:<3} batch={b:<3} median={s['median']*1e3:8.3f} ms  p95={s['p95']*1e3:8.3f} ms "
                      f"(per graph {s['per_graph_median_s']*1e3:.3f} ms)")
    except Exception as exc:
        refuse(f"model forward failed on the dataset graph ({type(exc).__name__}: {exc})", args.out, out)
    out["model"] = dict(path=str(mp), warmup_iters=args.warmup, timed_iters=args.iters,
                        default_torch_threads=default_threads, runs=runs,
                        checkpoint_metrics=ckpt.get("metrics") if isinstance(ckpt, dict) else None,
                        data_hash=ckpt.get("data_hash") if isinstance(ckpt, dict) else None)
    head = next(r for r in runs if r["batch"] == 1)           # first thread config, batch=1
    swmm_med = live_stats["median"]
    out["speedup"] = dict(
        config=f"torch_threads={head['torch_threads']}, batch=1, SWMM single-thread, same machine",
        swmm_median_s_live=swmm_med, swmm_median_s_recorded=recorded["median"],
        model_median_s_per_forward=head["median"],
        speedup_per_forward=swmm_med / head["median"],
        speedup_full_trajectory=swmm_med / (head["median"] * T),
        full_trajectory_assumption=f"{T} forward calls (one per output step) to match SWMM's {T}-step event",
        speedup_per_graph_batched=swmm_med / min(r["per_graph_median_s"] for r in runs if r["batch"] > 1),
        accuracy_note="speedup is only meaningful alongside the held-out error in results/eval.json; "
                      "this script measures time only")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    sp = out["speedup"]
    print(f"\n  SWMM median  : {swmm_med:.3f} s / event (live, n={live_stats['n']}); recorded {recorded['median']:.3f} s (n={recorded['n']})")
    print(f"  Model median : {head['median']*1e3:.3f} ms / forward   [{sp['config']}]")
    print(f"  Speedup      : {sp['speedup_per_forward']:,.0f}x per forward call; "
          f"{sp['speedup_full_trajectory']:,.1f}x for a {T}-step trajectory")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
