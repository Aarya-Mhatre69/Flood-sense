"""Synthetic (but hydraulically valid) storm-drain network written as a SWMM .inp.

THIS NETWORK IS SYNTHETIC. It is not any real city's drainage system. Geometry
is a jittered square grid; a dendritic collector tree drains to one free outfall,
with extra "loop" conduits between neighbouring nodes. Pipes are sized for a
modest design storm so that heavier storms genuinely surcharge and flood.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

CELL_M = 80.0


@dataclass
class SynthNetwork:
    node_ids: list
    node_xy: np.ndarray          # (N,2) metres, planar
    invert: np.ndarray           # (N,)
    max_depth: np.ndarray        # (N,)  0 for outfall
    is_outfall: np.ndarray       # (N,) bool
    sub_area_ha: np.ndarray      # (N,)
    sub_imperv: np.ndarray       # (N,) percent
    sub_slope: np.ndarray        # (N,) percent
    links: list = field(default_factory=list)  # dicts: id, frm, to, length, n, diam
    meta: dict = field(default_factory=dict)


def build_network(grid: int = 16, seed: int = 7, design_mm_hr: float = 30.0,
                  loop_frac: float = 0.12) -> SynthNetwork:
    rng = np.random.default_rng(seed)
    gi = [(i, j) for i in range(grid) for j in range(grid)]
    idx = {c: k for k, c in enumerate(gi)}
    out_cell = (0, 0)
    N = len(gi)
    xy = np.array([(i * CELL_M + rng.uniform(-12, 12), j * CELL_M + rng.uniform(-12, 12))
                   for i, j in gi])

    def dist(c):
        return abs(c[0] - out_cell[0]) + abs(c[1] - out_cell[1])

    order = sorted(gi, key=lambda c: (dist(c), rng.random()))
    parent = {}
    for c in order:
        if c == out_cell:
            continue
        cands = [(c[0] + di, c[1] + dj) for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1))
                 if (c[0] + di, c[1] + dj) in idx and dist((c[0] + di, c[1] + dj)) < dist(c)]
        parent[c] = cands[rng.integers(len(cands))]
    invert = np.zeros(N)
    for c in order:
        if c == out_cell:
            continue
        p = parent[c]
        L = float(np.hypot(*(xy[idx[c]] - xy[idx[p]])))
        invert[idx[c]] = invert[idx[p]] + L * rng.uniform(0.004, 0.010)
    max_depth = rng.uniform(1.8, 3.2, N)
    is_out = np.zeros(N, bool)
    sub_area = rng.uniform(0.4, 1.6, N)
    sub_imp = rng.uniform(45, 92, N)
    sub_slope = rng.uniform(0.5, 3.0, N)

    cum = sub_area.copy()
    for c in reversed(order):
        if c == out_cell:
            continue
        cum[idx[parent[c]]] += cum[idx[c]]

    def size(Qd, S, n):
        # full-flow circular Manning: Q = (1/n)(pi/4)D^2 (D/4)^(2/3) S^(1/2), solve D
        S = max(S, 1e-4)
        D = (Qd * n * 4 ** (2 / 3) / (math.pi / 4 * math.sqrt(S))) ** (3 / 8)
        return max(0.3, min(2.4, math.ceil(D / 0.05) * 0.05))

    links = []
    k = 0
    tree_pairs = set()
    for c in order:
        if c == out_cell:
            continue
        a, b = idx[c], idx[parent[c]]
        L = float(np.hypot(*(xy[a] - xy[b])))
        n = float(rng.choice([0.012, 0.013, 0.015]))
        Qd = 0.75 * design_mm_hr * cum[a] / 360.0
        D = size(Qd, (invert[a] - invert[b]) / L, n)
        links.append(dict(id=f"C{k}", frm=a, to=b, length=L, n=n, diam=D))
        k += 1
        tree_pairs.add(frozenset((a, b)))
    cand = []
    for c in gi:
        for di, dj in ((1, 0), (0, 1)):
            d = (c[0] + di, c[1] + dj)
            if d in idx and frozenset((idx[c], idx[d])) not in tree_pairs:
                cand.append((idx[c], idx[d]))
    rng.shuffle(cand)
    nloops = int(loop_frac * len(links))
    added = 0
    for a, b in cand:
        if added >= nloops:
            break
        if invert[a] < invert[b]:
            a, b = b, a
        if invert[a] - invert[b] < 0.08:
            continue
        L = float(np.hypot(*(xy[a] - xy[b])))
        n = float(rng.choice([0.013, 0.015]))
        Qd = 0.25 * design_mm_hr * max(cum[a], 1.0) / 360.0
        D = size(Qd, (invert[a] - invert[b]) / L, n)
        links.append(dict(id=f"C{k}", frm=a, to=b, length=L, n=n, diam=D))
        k += 1
        added += 1
    # Dedicated outfall node (SWMM dynamic wave wants exactly one link on an outfall):
    # the (0,0) grid junction drains through one short pipe into node OUT.
    root = idx[out_cell]
    is_out[root] = False
    max_depth[root] = rng.uniform(2.4, 3.0)
    sub_area[root] = rng.uniform(0.4, 1.6)
    ids = [f"J{i}" for i in range(N)] + ["OUT"]
    xy = np.vstack([xy, [xy[root][0] - 40.0, xy[root][1] - 40.0]])
    invert = np.append(invert, invert[root] - 0.4)
    max_depth = np.append(max_depth, 0.0)
    is_out = np.append(is_out, True)
    sub_area = np.append(sub_area, 0.0)
    sub_imp = np.append(sub_imp, 0.0)
    sub_slope = np.append(sub_slope, 0.0)
    cum[root] += 0  # root cum already includes the whole tree (children + own area)
    n_out = 0.013
    Qd = 0.75 * design_mm_hr * cum[root] / 360.0
    links.append(dict(id=f"C{k}", frm=root, to=N, length=56.6, n=n_out,
                      diam=size(Qd, 0.4 / 56.6, n_out)))
    return SynthNetwork(ids, xy, invert, max_depth, is_out, sub_area, sub_imp, sub_slope, links,
                        meta=dict(grid=grid, seed=seed, design_mm_hr=design_mm_hr,
                                  n_loops=added, source="synthetic (swmm/network.py)"))


def write_inp(net: SynthNetwork, path, rain_mm_hr: np.ndarray, step_min: int = 5,
              sim_minutes: int = 480, routing_step_s: int = 10, ponded_area: float = 400.0):
    """Write a complete SWMM 5 .inp (CMS units, dynamic wave) with an inline rain series."""
    T = len(rain_mm_hr)
    L = ["[TITLE]", net.meta.get("title", "FloodSense synthetic drainage network"), "",
         "[OPTIONS]", "FLOW_UNITS CMS", "INFILTRATION HORTON", "FLOW_ROUTING DYNWAVE",
         "LINK_OFFSETS DEPTH", "START_DATE 01/01/2020", "START_TIME 00:00:00",
         "REPORT_START_DATE 01/01/2020", "REPORT_START_TIME 00:00:00",
         "END_DATE 01/01/2020", f"END_TIME {sim_minutes // 60:02d}:{sim_minutes % 60:02d}:00",
         "SWEEP_START 01/01", "SWEEP_END 12/31", "DRY_DAYS 0",
         f"REPORT_STEP 00:{step_min:02d}:00", "WET_STEP 00:01:00", "DRY_STEP 00:05:00",
         f"ROUTING_STEP 00:00:{routing_step_s:02d}", "ALLOW_PONDING YES",
         "INERTIAL_DAMPING PARTIAL", "NORMAL_FLOW_LIMITED BOTH", "SKIP_STEADY_STATE NO",
         "FORCE_MAIN_EQUATION H-W", "VARIABLE_STEP 0.75", "LENGTHENING_STEP 0",
         "MIN_SURFAREA 1.14", "MAX_TRIALS 8", "HEAD_TOLERANCE 0.0015", "THREADS 1", ""]
    L += ["[RAINGAGES]", ";;Name Format Interval SCF Source",
          f"RG1 INTENSITY 0:{step_min:02d} 1.0 TIMESERIES TS1", ""]
    L += ["[SUBCATCHMENTS]", ";;Name Raingage Outlet Area %Imp Width Slope CurbLen"]
    for i, nid in enumerate(net.node_ids):
        if net.is_outfall[i]:
            continue
        a = net.sub_area_ha[i]
        width = 10000 * a / 60.0  # ~60 m overland flow length
        L.append(f"S{i} RG1 {nid} {a:.4f} {net.sub_imperv[i]:.2f} {width:.2f} {net.sub_slope[i]:.3f} 0")
    L += ["", "[SUBAREAS]", ";;Sub Nimp Nperv Simp Sperv %Zero RouteTo"]
    for i in range(len(net.node_ids)):
        if not net.is_outfall[i]:
            L.append(f"S{i} 0.013 0.2 1.5 4.0 25 OUTLET")
    L += ["", "[INFILTRATION]", ";;Sub MaxRate MinRate Decay DryTime MaxInfil"]
    for i in range(len(net.node_ids)):
        if not net.is_outfall[i]:
            L.append(f"S{i} 50 5 4 7 0")
    L += ["", "[JUNCTIONS]", ";;Name Invert MaxDepth InitDepth SurDepth Aponded"]
    for i, nid in enumerate(net.node_ids):
        if not net.is_outfall[i]:
            pa = net.meta["ponded_area_m2"][i] if "ponded_area_m2" in net.meta else ponded_area
            L.append(f"{nid} {net.invert[i]:.4f} {net.max_depth[i]:.4f} 0 0 {pa:.1f}")
    L += ["", "[OUTFALLS]", ";;Name Invert Type Gate"]
    for i, nid in enumerate(net.node_ids):
        if net.is_outfall[i]:
            L.append(f"{nid} {net.invert[i]:.4f} FREE NO")
    L += ["", "[CONDUITS]", ";;Name From To Length N InOff OutOff InitFlow MaxFlow"]
    for k in net.links:
        L.append(f"{k['id']} {net.node_ids[k['frm']]} {net.node_ids[k['to']]} {k['length']:.3f} {k['n']} 0 0 0 0")
    L += ["", "[XSECTIONS]", ";;Link Shape Geom1 Geom2 Geom3 Geom4 Barrels"]
    for k in net.links:
        if k.get("shape") == "RECT_OPEN":
            L.append(f"{k['id']} RECT_OPEN {k['geom1']:.2f} {k['geom2']:.2f} 0 0 1")
        else:
            L.append(f"{k['id']} CIRCULAR {k['diam']:.2f} 0 0 0 1")
    L += ["", "[TIMESERIES]"]
    for t in range(T):
        tm = t * step_min
        L.append(f"TS1 {tm // 60}:{tm % 60:02d} {float(rain_mm_hr[t]):.4f}")
    tm = T * step_min
    L.append(f"TS1 {tm // 60}:{tm % 60:02d} 0")
    L += ["", "[REPORT]", "INPUT NO", "CONTROLS NO", "SUBCATCHMENTS NONE", "NODES NONE", "LINKS NONE", ""]
    L += ["[COORDINATES]", ";;Node X Y"]
    for i, nid in enumerate(net.node_ids):
        L.append(f"{nid} {net.node_xy[i, 0]:.2f} {net.node_xy[i, 1]:.2f}")
    L += ["", "[MAP]", "DIMENSIONS 0 0 1300 1300", "Units Meters", ""]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
