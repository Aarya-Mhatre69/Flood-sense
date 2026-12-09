"""Generate the FloodSense ground-truth dataset by running REAL EPA SWMM (pyswmm).

Run with the dedicated venv (pyswmm is not installed globally):

    .venv-swmm\\Scripts\\python scripts/gen_swmm_dataset.py --events 400
    # approximate network for a real area (needs a CityTwin build + OSM extract, see swmm/osm_network.py):
    .venv-swmm\\Scripts\\python scripts/gen_swmm_dataset.py --network osm --name navi_mumbai --workers 4

Outputs
-------
data/swmm/<net>/graph.npz   static graph (raw SI features + stats), see docs/BACKEND_PLAN.md
data/swmm/<net>/graph.json  metadata incl. network params (so the network can be rebuilt)
data/swmm/<net>/events.npz  rain, head, flow, flood_depth, split, swmm_wall_s, extrap (+extras)
results/swmm_dataset.json   dataset statistics, timing, hardware

Labels are the SWMM dynamic-wave solution. Nothing is computed from an invented formula.
The network is SYNTHETIC (swmm/network.py) or an APPROXIMATION inferred from open data (swmm/osm_network.py);
see results/swmm_dataset*.json["network_source"].
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from swmm.network import build_network  # noqa: E402
from swmm.runner import run_event  # noqa: E402
from swmm.storms import STEP_MIN, sample_storm  # noqa: E402

FLOOD_EPS_M = 0.001        # ponded depth above rim counted as "flooded"


def cpu_model() -> str:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        if out:
            return out
    except Exception:
        pass
    return platform.processor() or "unknown"


def hardware() -> dict:
    import os

    import pyswmm
    from swmm.toolkit import solver
    return dict(cpu=cpu_model(), logical_cores=os.cpu_count(), os=platform.platform(),
                python=platform.python_version(), pyswmm=pyswmm.__version__,
                swmm_engine=solver.swmm_version_info() if hasattr(solver, "swmm_version_info") else "n/a",
                numpy=np.__version__)


def manning_capacity(diam, n, slope):
    """Full-flow circular Manning capacity, m3/s."""
    slope = np.maximum(slope, 1e-4)
    A = math.pi / 4 * diam ** 2
    R = diam / 4
    return A * R ** (2 / 3) * np.sqrt(slope) / n


def build_graph_arrays(net, origin_lat, origin_lon):
    N, _E = len(net.node_ids), len(net.links)
    ei = np.array([[k["frm"] for k in net.links], [k["to"] for k in net.links]], dtype=np.int64)
    length = np.array([k["length"] for k in net.links])
    rough = np.array([k["n"] for k in net.links])
    diam = np.array([k["diam"] for k in net.links])
    slope = (net.invert[ei[0]] - net.invert[ei[1]]) / length
    cap = manning_capacity(diam, rough, slope)
    in_deg = np.bincount(ei[1], minlength=N).astype(float)
    out_deg = np.bincount(ei[0], minlength=N).astype(float)
    names = ["elevation_m", "max_depth_m", "sub_area_m2", "imperv_pct", "sub_slope_pct",
             "in_degree", "out_degree", "is_outfall"]
    nf = np.stack([net.invert, net.max_depth, net.sub_area_ha * 1e4, net.sub_imperv,
                   net.sub_slope, in_deg, out_deg, net.is_outfall.astype(float)], 1)
    ea = np.stack([length, rough, cap], 1)
    if "lon" in net.meta:                       # real place: true WGS84 positions from the builder
        lat, lon = np.asarray(net.meta["lat"]), np.asarray(net.meta["lon"])
    else:
        lat = origin_lat + net.node_xy[:, 1] / 111_320.0
        lon = origin_lon + net.node_xy[:, 0] / (111_320.0 * math.cos(math.radians(origin_lat)))

    def stats(a):
        sd = a.std(0)
        return (a.mean(0), np.where(sd < 1e-9, 1.0, sd), a.min(0), a.max(0))
    nm, ns, nmin, nmax = stats(nf)
    em, es, emin, emax = stats(ea)
    f32 = lambda x: np.asarray(x, np.float32)  # noqa: E731
    graph = dict(
        node_features=f32(nf), node_feat_mean=f32(nm), node_feat_std=f32(ns),
        node_feat_min=f32(nmin), node_feat_max=f32(nmax),
        edge_index=ei, edge_attr=f32(ea), edge_feat_mean=f32(em), edge_feat_std=f32(es),
        edge_feat_min=f32(emin), edge_feat_max=f32(emax),
        node_ids=np.array(net.node_ids), lat=lat, lon=lon,
        elevation_m=f32(net.invert), max_depth_m=f32(net.max_depth),
        node_type=np.array(["outfall" if o else "junction" for o in net.is_outfall]),
        metadata=dict(node_feature_names=names, edge_feature_names=["length_m", "roughness", "capacity_m3s"]))
    extra = dict(edge_diameter_m=f32(diam), x_m=f32(net.node_xy[:, 0]), y_m=f32(net.node_xy[:, 1]),
                 is_outfall=net.is_outfall)
    return graph, extra


def _graph_io():
    """Load app/data/graph_io.py by path (avoids importing the heavy app.data package)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("fs_graph_io", ROOT / "app" / "data" / "graph_io.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fs_graph_io"] = mod   # dataclass/typing safety
    spec.loader.exec_module(mod)
    return mod


def write_graph(net, out, a):
    gio = _graph_io()
    g, extra = build_graph_arrays(net, a.origin_lat, a.origin_lon)
    N, E = len(net.node_ids), len(net.links)
    common = dict(name=a.name, center_lat=float(g["lat"].mean()), center_lon=float(g["lon"].mean()),
                  n_nodes=N, n_edges=E, synthetic=True, topology_only=False, labels="EPA SWMM 5 dynamic wave via pyswmm",
                  created=dt.datetime.now(dt.timezone.utc).isoformat(), flow_units="CMS", step_min=STEP_MIN, T=a.T)
    if a.network == "osm":
        g["metadata"].update(
            **common, display_name=f"{a.display_name}: approximate drain network (inferred, not the real system)",
            data_source="approximate_osm", coords_are_local=False,
            layout="real place: drains inferred along OSM main roads and waterways, levels from the Copernicus DEM; "
                   "NOT the city's real drainage system",
            network_generator="swmm/osm_network.py", elevation_source="Copernicus GLO-30 via CityTwin (ground-corrected, local 10th percentile)",
            build_params=dict(network="osm", design_mm_hr=a.design_mm_hr, citytwin=Path(a.citytwin).name,
                              osm_json=Path(a.osm_json).name, n_outfalls=net.meta["n_outfalls"]),
            city=net.meta["city"], origin_lonlat=net.meta["origin_lonlat"], m_per_deg=net.meta["m_per_deg"])
    else:
        g["metadata"].update(
            **common, display_name="Synthetic storm-drain network (SWMM ground truth)", data_source="synthetic",
            coords_are_local=True,
            layout="synthetic planar grid (metres) mapped to lat/lon around an arbitrary origin; NOT a real place",
            network_generator="swmm/network.py",
            build_params=dict(grid=a.grid, seed=a.net_seed, design_mm_hr=a.design_mm_hr), elevation_source="synthetic invert elevations")
    gio.save_graph(out / "graph", g)
    np.savez_compressed(out / "extra.npz", **extra)
    back = gio.load_graph(out / "graph")       # validate round trip
    assert back["node_features"].shape[0] == N


_W: dict = {}


def _init_worker(net, T):
    _W.update(net=net, T=T, wd=tempfile.mkdtemp(prefix="fs_swmm_w_"))


def _run_one(r):
    return run_event(_W["net"], r, _W["T"], workdir=_W["wd"])


_KEYS = ("steps", "depth", "head", "flow", "flood_rate", "wall_s", "routing_cont_pct", "runoff_cont_pct")


def _run_spooled(job):
    """Run one storm (or load it from the spool if an earlier run finished it) and spool it atomically."""
    path, r = job
    if path and Path(path).exists():
        try:
            with np.load(path) as z:
                return {k: z[k] for k in _KEYS}
        except Exception:  # noqa: BLE001 - half-written/corrupt file: recompute
            Path(path).unlink(missing_ok=True)
    res = _run_one(r)
    if path:
        tmp = path + ".tmp.npz"
        np.savez(tmp, **{k: np.asarray(res[k]) for k in _KEYS})
        Path(tmp).replace(path)
    return res


def assign_splits(rng, total_mm, S, frac=(0.70, 0.15, 0.15), n_extrap_frac=0.07):
    """Per-event split. The heaviest ~7% of storms are forced into test (extrapolation set):
    guarantees test contains storms heavier than every train storm."""
    order = np.argsort(-total_mm)
    k = max(3, int(round(n_extrap_frac * S)))
    heavy = order[:k]
    rest = np.array([i for i in range(S) if i not in set(heavy.tolist())])
    rng.shuffle(rest)
    n_tr = int(round(frac[0] * S)); n_va = int(round(frac[1] * S))
    split = np.zeros(S, np.int8)
    split[rest[:n_tr]] = 0
    split[rest[n_tr:n_tr + n_va]] = 1
    split[rest[n_tr + n_va:]] = 2
    split[heavy] = 2
    max_train = total_mm[split == 0].max()
    extrap = (split == 2) & (total_mm > max_train)
    return split, extrap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=400)
    ap.add_argument("--name", default="synthnet")
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--net-seed", type=int, default=7)
    ap.add_argument("--design-mm-hr", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--T", type=int, default=96, help="time steps (5 min each)")
    ap.add_argument("--origin-lat", type=float, default=0.0)
    ap.add_argument("--origin-lon", type=float, default=0.0)
    ap.add_argument("--out", default=str(ROOT / "data" / "swmm"))
    ap.add_argument("--results", default=str(ROOT / "results" / "swmm_dataset.json"))
    ap.add_argument("--graph-only", action="store_true", help="only (re)write graph.npz/json + extra.npz")
    ap.add_argument("--no-write", action="store_true", help="pilot: run + check, write nothing")
    ap.add_argument("--network", choices=("synth", "osm"), default="synth")
    ap.add_argument("--display-name", default="Navi Mumbai (Vashi to Nerul)")
    ap.add_argument("--citytwin", default=str(ROOT.parent / "citytwin" / "out" / "navi_mumbai"), help="CityTwin build dir")
    ap.add_argument("--osm-json", default=str(ROOT / "data" / "osm" / "navi_mumbai_drainage.json"))
    ap.add_argument("--buildings", default=str(ROOT.parent / "citytwin" / "cache" / "navi_mumbai" / "overture_buildings.parquet"))
    ap.add_argument("--workers", type=int, default=1, help="parallel SWMM processes (same results, storms drawn first)")
    a = ap.parse_args()
    if a.network == "osm":
        from swmm.osm_network import build_osm_network
        if a.design_mm_hr == 60.0:
            a.design_mm_hr = 50.0
        if a.results == str(ROOT / "results" / "swmm_dataset.json"):
            a.results = str(ROOT / "results" / f"swmm_dataset_{a.name}.json")
        net = build_osm_network(Path(a.citytwin), Path(a.osm_json), Path(a.buildings), design_mm_hr=a.design_mm_hr,
                                min_slope=0.0005)
    else:
        net = build_network(grid=a.grid, seed=a.net_seed, design_mm_hr=a.design_mm_hr)
    N, E, T, S = len(net.node_ids), len(net.links), a.T, a.events
    print(f"network: {N} nodes, {E} conduits ({net.meta['n_loops']} loop conduits); events={S}, T={T}x{STEP_MIN}min")
    if a.graph_only:
        out = Path(a.out) / a.name
        out.mkdir(parents=True, exist_ok=True)
        write_graph(net, out, a)
        print(f"wrote graph to {out}")
        return
    rng = np.random.default_rng(a.seed)

    rain = np.zeros((S, T), np.float32)
    head = np.zeros((S, T, N), np.float32)
    flow = np.zeros((S, T, E), np.float32)
    fdepth = np.zeros((S, T, N), np.float32)
    frate = np.zeros((S, T, N), np.float32)
    wall = np.zeros(S)
    cont_f = np.zeros(S); cont_r = np.zeros(S)
    kinds, tot, peak, dur = [], np.zeros(S), np.zeros(S), np.zeros(S)
    nonout = ~net.is_outfall

    t_start = time.perf_counter()
    storms = [sample_storm(rng, T) for _ in range(S)]       # same rng stream as the old serial loop
    # Every finished storm is saved to a spool folder, so a crash costs minutes, not hours: rerun the same command
    # and finished storms are reused. The spool is tied to a fingerprint of the network + storms (stale = cleared).
    import hashlib
    import shutil
    fp = hashlib.sha256(np.concatenate([np.stack([r for r, _ in storms]).ravel(), net.invert, net.max_depth]).tobytes()).hexdigest()[:16]
    spool = Path(a.out) / a.name / "_spool"
    if not a.no_write:
        stale = spool.exists() and (not (spool / "fingerprint").exists() or (spool / "fingerprint").read_text() != fp)
        if stale:
            shutil.rmtree(spool)
        spool.mkdir(parents=True, exist_ok=True); (spool / "fingerprint").write_text(fp)
    jobs = [(str(spool / f"ev{s:04d}.npz") if not a.no_write else "", r) for s, (r, _) in enumerate(storms)]
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(net, T))
        results = pool.map(_run_spooled, jobs, chunksize=1)
    else:
        _init_worker(net, T)
        results = map(_run_spooled, jobs)
    with tempfile.TemporaryDirectory(prefix="fs_swmm_") as wd:  # kept for the serial path's old behaviour
        for s, ((r, meta), res) in enumerate(zip(storms, results)):
            if res["steps"] < T:
                raise RuntimeError(f"event {s}: solver produced {res['steps']} < {T} steps")
            fd = np.maximum(res["depth"] - net.max_depth[None, :], 0.0)
            fd[:, ~nonout] = 0.0      # outfall cannot flood
            rain[s] = r; head[s] = res["head"]; flow[s] = res["flow"]; fdepth[s] = fd
            frate[s] = res["flood_rate"]; wall[s] = res["wall_s"]
            cont_f[s] = res["routing_cont_pct"]; cont_r[s] = res["runoff_cont_pct"]
            kinds.append(meta["kind"]); tot[s] = meta["total_mm"]; peak[s] = meta["peak_mm_hr"]; dur[s] = meta["duration_h"]
            if s % 10 == 0 or s == S - 1:
                ff = float((fd[:, nonout] > FLOOD_EPS_M).mean())
                print(f"[{s+1:4d}/{S}] {meta['kind']:10s} {meta['total_mm']:6.1f}mm peak {meta['peak_mm_hr']:5.1f} "
                      f"wall {res['wall_s']:.2f}s cont {res['routing_cont_pct']:+.2f}% flooded_frac {ff:.3f}", flush=True)
    total_s = time.perf_counter() - t_start

    # ---------------- sanity checks: fail loudly ----------------
    errs = []
    for nm, arr in (("rain", rain), ("head", head), ("flow", flow), ("flood_depth", fdepth)):
        if not np.isfinite(arr).all():
            errs.append(f"NaN/inf in {nm}")
    flooded = fdepth[:, :, nonout] > FLOOD_EPS_M
    flooded_frac = float(flooded.mean())
    if not (0.01 < flooded_frac < 0.99):
        errs.append(f"flooded fraction {flooded_frac:.4f} not strictly in (1%, 99%)")
    abs_cont = np.abs(cont_f)
    if abs_cont.max() >= 5.0:
        errs.append(f"routing continuity error max {abs_cont.max():.2f}% >= 5%")
    if np.abs(cont_r).max() >= 5.0:
        errs.append(f"runoff continuity error max {np.abs(cont_r).max():.2f}% >= 5%")
    below = (net.invert[None, None, :] - head).max()
    if below > 1e-3:
        errs.append(f"head below invert by up to {below:.4f} m")
    if (fdepth < 0).any():
        errs.append("negative flood depth")
    if errs:
        print("SANITY CHECKS FAILED:\n  " + "\n  ".join(errs))
        sys.exit(2)
    ev_flooded = flooded.any(axis=(1, 2))
    print(f"sanity OK: flooded_frac={flooded_frac:.4f}, events_with_flooding={int(ev_flooded.sum())}/{S}, "
          f"max|routing cont|={abs_cont.max():.3f}%")

    split, extrap = assign_splits(rng, tot, S)
    if a.no_write:
        print("pilot mode: nothing written")
        return

    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    write_graph(net, out, a)
    np.savez_compressed(
        out / "events.npz", rain=rain, head=head, flow=flow, flood_depth=fdepth,
        split=split, swmm_wall_s=wall, extrap=extrap,
        flood_rate_m3s=frate, rain_total_mm=tot.astype(np.float32), rain_peak_mm_hr=peak.astype(np.float32),
        rain_duration_h=dur.astype(np.float32), storm_type=np.array(kinds),
        step_min=np.int32(STEP_MIN), routing_cont_pct=cont_f, runoff_cont_pct=cont_r)
    date = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    hw = hardware()
    g = np.load(out / "graph.npz")
    N, E = len(g["node_ids"]), g["edge_index"].shape[1]

    def q(x): return dict(mean=float(np.mean(x)), median=float(np.median(x)), p95=float(np.percentile(x, 95)),
                          min=float(np.min(x)), max=float(np.max(x)))
    res = dict(
        n_events=S, n_nodes=N, n_edges=E, n_loop_conduits=net.meta["n_loops"], T_steps=T, step_min=STEP_MIN,
        network_source=(("APPROXIMATE network for a real area, inferred by swmm/osm_network.py: drains along OSM main "
                         "roads and waterways, levels from the Copernicus DEM (CityTwin), %d outfalls at the creek / low "
                         "ground, pipes and open channels sized for an assumed %g mm/h design storm. NOT the real "
                         "drainage system; no tide, ponds, pumps or real pipe data." % (net.meta["n_outfalls"], a.design_mm_hr))
                        if a.network == "osm" else
                        "SYNTHETIC: generated by swmm/network.py (jittered 16x16 grid, dendritic collector tree + "
                        "loop conduits, circular pipes sized with Manning for a ~%g mm/h rational-method design "
                        "storm, 1 free outfall). No EPA example or real city network was used: the EPA/pyswmm "
                        "example .inp files available offline have <=~20 nodes." % a.design_mm_hr),
        flood_definition=(f"node flood depth (ponded depth above rim, SWMM ALLOW_PONDING; ponded area "
                          f"{'3% of the node catchment, 400-5000 m2' if a.network == 'osm' else '400 m2'}) > {FLOOD_EPS_M} m; outfall excluded"),
        flooded_fraction_node_timesteps=flooded_frac,
        events_with_any_flooding=int(ev_flooded.sum()),
        max_flood_depth_m=float(fdepth.max()),
        continuity_error_routing_pct=dict(mean_abs=float(abs_cont.mean()), max_abs=float(abs_cont.max()), mean_signed=float(cont_f.mean())),
        continuity_error_runoff_pct=dict(mean_abs=float(np.abs(cont_r).mean()), max_abs=float(np.abs(cont_r).max())),
        solver_wall_s_per_event=q(wall),
        solver_wall_definition="perf_counter: model open/parse/init + all solver steps + close; excludes .inp writing, Python result extraction, report/continuity parsing; single-threaded per event; workers=%d parallel processes" % a.workers,
        total_generation_wall_s=total_s,
        split_counts=dict(train=int((split == 0).sum()), val=int((split == 1).sum()), test=int((split == 2).sum()),
                          test_extrapolation=int(extrap.sum())),
        storm_total_mm=q(tot), storm_peak_mm_hr=q(peak),
        storm_types={k: int(v) for k, v in zip(*np.unique(kinds, return_counts=True))},
        max_train_total_mm=float(tot[split == 0].max()),
        extrap_min_total_mm=float(tot[extrap].min()) if extrap.any() else None,
        hardware=hw, date=date, seed=a.seed)
    Path(a.results).parent.mkdir(parents=True, exist_ok=True)
    Path(a.results).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("n_events", "n_nodes", "n_edges", "flooded_fraction_node_timesteps",
                                           "solver_wall_s_per_event", "continuity_error_routing_pct", "split_counts")}, indent=2))
    shutil.rmtree(spool, ignore_errors=True)
    print(f"wrote {out} and {a.results}")


if __name__ == "__main__":
    main()
