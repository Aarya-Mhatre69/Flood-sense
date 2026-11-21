"""Run one storm event through the real EPA SWMM 5 solver (via pyswmm / swmm-toolkit).

Timing definition (swmm_wall_s): perf_counter wall-clock of
    model open + parse + initialisation  (Simulation() / __enter__ / first step setup)
  + every solver step (hydrology + dynamic-wave hydraulics)
  + model end/close
and EXCLUDES: writing the .inp, Python-side result extraction, and report-file
generation / continuity-error parsing. It is a single-threaded solver run.
"""
from __future__ import annotations

import os
import re
import tempfile
import time

import numpy as np
from pyswmm import Simulation

from swmm.toolkit import solver
from swmm.toolkit.shared_enum import LinkResult, NodeResult, ObjectType

from .network import SynthNetwork, write_inp

STEP_S = 300
_CONT = re.compile(r"Continuity Error \(%\) \.+\s+(-?[\d.]+)")


def run_event(net: SynthNetwork, rain_mm_hr: np.ndarray, T: int, workdir: str | None = None,
              step_min: int = 5, sim_minutes: int | None = None) -> dict:
    sim_minutes = sim_minutes if sim_minutes is not None else T * step_min + 1
    wd = workdir or tempfile.mkdtemp(prefix="swmm_")
    inp = os.path.join(wd, "event.inp")
    write_inp(net, inp, rain_mm_hr, step_min=step_min, sim_minutes=sim_minutes)

    N, E = len(net.node_ids), len(net.links)
    head = np.full((T, N), np.nan, np.float32)
    depth = np.full((T, N), np.nan, np.float32)
    flood_rate = np.zeros((T, N), np.float32)
    flow = np.full((T, E), np.nan, np.float32)

    wall = 0.0
    t0 = time.perf_counter()
    sim = Simulation(inp)
    sim.__enter__()
    sim.step_advance(STEP_S)
    wall += time.perf_counter() - t0
    nidx = [solver.project_get_index(ObjectType.NODE, n) for n in net.node_ids]
    lidx = [solver.project_get_index(ObjectType.LINK, k["id"]) for k in net.links]
    it = iter(sim)
    k = 0
    try:
        while True:
            t0 = time.perf_counter()
            try:
                next(it)
            except StopIteration:
                wall += time.perf_counter() - t0
                break
            wall += time.perf_counter() - t0
            if k < T:   # extraction (not timed)
                head[k] = [solver.node_get_result(i, NodeResult.HEAD) for i in nidx]
                depth[k] = [solver.node_get_result(i, NodeResult.DEPTH) for i in nidx]
                flood_rate[k] = [solver.node_get_result(i, NodeResult.FLOOD) for i in nidx]
                flow[k] = [solver.link_get_result(i, LinkResult.FLOW) for i in lidx]
            k += 1
        sim.report()                                   # untimed: writes .rpt for continuity
        t0 = time.perf_counter()
    finally:
        pass
    sim.__exit__(None, None, None)                     # end + close (timed)
    wall += time.perf_counter() - t0
    steps = k
    rpt = inp.replace(".inp", ".rpt")
    cont = [float(x) for x in _CONT.findall(open(rpt).read())]
    for f in (inp, rpt, inp.replace(".inp", ".out")):
        try:
            os.remove(f)
        except OSError:
            pass
    if len(cont) != 2:
        raise RuntimeError(f"could not parse continuity errors from SWMM report: {cont}")
    return dict(head=head, depth=depth, flood_rate=flood_rate, flow=flow, wall_s=wall,
                steps=steps, runoff_cont_pct=cont[0], routing_cont_pct=cont[1])


def time_only(net: SynthNetwork, rain_mm_hr: np.ndarray, T: int, workdir: str,
              step_min: int = 5) -> float:
    """Solver-only wall-clock (same boundaries as run_event but no extraction/report)."""
    inp = os.path.join(workdir, "bench.inp")
    write_inp(net, inp, rain_mm_hr, step_min=step_min, sim_minutes=T * step_min + 1)
    t0 = time.perf_counter()
    sim = Simulation(inp)
    sim.__enter__()
    sim.step_advance(STEP_S)
    for _ in sim:
        pass
    sim.__exit__(None, None, None)
    w = time.perf_counter() - t0
    for ext in (".inp", ".rpt", ".out"):
        try:
            os.remove(inp.replace(".inp", ext))
        except OSError:
            pass
    return w
