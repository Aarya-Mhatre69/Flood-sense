"""
Generate the static demo dataset for the FloodSense cinematic twin (twin/).

IMPORTANT — honesty note
------------------------
This is NOT SWMM output and NOT output of the trained GNN (no trained model
exists in this repo yet). It is a *procedural stand-in*:

  * terrain  : synthetic heightfield loosely modelled on Navi Mumbai's geography
               (Thane Creek coast in the west, mangrove flats, Belapur / Panvel
               creeks, Parsik hills in the east). Not a real DEM.
  * nodes    : synthetic drainage nodes on the plain.
  * heads    : a simple capacity-vs-runoff surcharge heuristic per node.

The output schema deliberately mirrors the API's NodePrediction
(hydraulic_head_m, flowrate_ls, flood_risk, elevation_m) so real model
predictions can replace this file without touching the frontend.

Usage:  python scripts/gen_navi_mumbai_demo.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

G = 256                                    # heightmap resolution (G x G)
LAT0, LAT1 = 18.98, 19.14
LON0, LON1 = 72.97, 73.12
RAINS = [0, 25, 50, 75, 100, 150, 200, 250]   # mm/hr scenarios
SEED = 7
OUT = Path(__file__).resolve().parent.parent / "twin" / "public" / "data"


def uv(lat: float, lon: float) -> tuple[float, float]:
    return (lon - LON0) / (LON1 - LON0), (lat - LAT0) / (LAT1 - LAT0)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def vnoise(U, V, freq, rng):
    lat = rng.random((freq + 2, freq + 2))
    x, y = U * freq, V * freq
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    xf, yf = x - xi, y - yi
    xf, yf = xf * xf * (3 - 2 * xf), yf * yf * (3 - 2 * yf)
    a, b = lat[yi, xi], lat[yi, xi + 1]
    c, d = lat[yi + 1, xi], lat[yi + 1, xi + 1]
    return (a * (1 - xf) + b * xf) * (1 - yf) + (c * (1 - xf) + d * xf) * yf


def fbm(U, V, base, rng, octaves=5):
    out, amp, tot = 0.0, 1.0, 0.0
    for o in range(octaves):
        out = out + amp * vnoise(U, V, base * 2**o, rng)
        tot += amp
        amp *= 0.5
    return out / tot


def box_blur(a, r):
    k = 2 * r + 1
    p = np.pad(a, r, mode="edge")
    c = np.cumsum(np.cumsum(p, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def build_terrain(rng):
    lin = np.linspace(0.0, 1.0, G)
    U, V = np.meshgrid(lin, lin)           # row j <-> V (south -> north)

    coast = np.interp(V, [0, 0.3, 0.5, 0.75, 1], [0.40, 0.28, 0.19, 0.12, 0.08])
    coast += 0.035 * (fbm(U, V, 4, rng, 3) - 0.5)
    d = U - coast                          # >0 inland

    plain = (0.2 + 1.5 * smoothstep(0, 0.05, d)
             + 14.0 * smoothstep(0.02, 0.6, d) ** 1.3)
    hill_n = fbm(U, V, 5, rng, 5)
    ridge = smoothstep(0.60, 0.95, U + 0.06 * (hill_n - 0.5))
    elev = plain + 115.0 * ridge * (0.45 + 0.9 * hill_n)
    elev += 1.4 * (fbm(U, V, 14, rng, 3) - 0.5)       # micro relief

    # low-lying wetlands / lakes (names are approximate, for flavour)
    lows = [
        (19.115, 73.003, 0.040, -2.4),   # Ghansoli flats
        (19.077, 73.004, 0.030, -2.0),   # Vashi creek flats
        (19.033, 73.022, 0.034, -2.3),   # Nerul wetlands / DPS lake
        (19.012, 73.030, 0.030, -1.8),   # Seawoods
        (19.050, 73.050, 0.028, -1.5),   # Kharghar lowland
        (19.100, 73.020, 0.026, -1.6),
    ]
    for lat, lon, r, depth in lows:
        cu, cv = uv(lat, lon)
        g = np.exp(-(((U - cu) ** 2 + (V - cv) ** 2) / (r * r)))
        elev += depth * g * (d > 0)

    sea = d <= 0
    elev = np.where(sea, -np.minimum(-d * 60.0, 8.0), elev)

    # creeks: Belapur (east-west inlet) and Panvel (south)
    vc = 0.27 + 0.012 * np.sin(U * 28)
    carve = (1 - smoothstep(0.55, 1.4, np.abs(V - vc) / 0.010)) * smoothstep(0.0, 0.05, U - coast) \
        * (1 - smoothstep(0.38, 0.48, U))
    vp = 0.040 + 0.022 * np.sin(U * 11)
    carve = np.maximum(carve, (1 - smoothstep(0.55, 1.4, np.abs(V - vp) / 0.020)) * smoothstep(0.30, 0.42, U))
    elev = elev * (1 - carve) + (-1.8) * carve

    # island-diorama edge falloff into the sea
    e = np.minimum.reduce([U, 1 - U, V, 1 - V])
    edge = 1 - smoothstep(0.0, 0.07, e)
    elev = elev * (1 - edge) + (-6.0) * edge

    # wetness (0..1): relative lows + proximity to the coast
    mean = box_blur(elev, 14)
    low = np.clip((mean - elev) / 3.0, 0, 1)
    coastal = np.clip(1 - d / 0.16, 0, 1)
    wet = np.clip(0.65 * low + 0.45 * coastal, 0, 1)
    return U, V, elev.astype(np.float32), wet.astype(np.float32), d


def bilinear(field, u, v):
    x, y = u * (G - 1), v * (G - 1)
    x0, y0 = np.clip(np.floor(x).astype(int), 0, G - 2), np.clip(np.floor(y).astype(int), 0, G - 2)
    fx, fy = x - x0, y - y0
    return ((field[y0, x0] * (1 - fx) + field[y0, x0 + 1] * fx) * (1 - fy)
            + (field[y0 + 1, x0] * (1 - fx) + field[y0 + 1, x0 + 1] * fx) * fy)


def build_nodes(elev, wet, d, rng):
    step = 0.017
    gu, gv = np.meshgrid(np.arange(0.02, 0.98, step), np.arange(0.02, 0.98, step))
    nu = (gu + rng.uniform(-0.45, 0.45, gu.shape) * step).ravel()
    nv = (gv + rng.uniform(-0.45, 0.45, gv.shape) * step).ravel()
    ne = bilinear(elev, nu, nv)
    nw = bilinear(wet, nu, nv)
    keep = (ne > 0.5) & (ne < 40.0) & (rng.random(nu.shape) < np.where(ne > 22, 0.35, 1.0))
    nu, nv, ne, nw = nu[keep], nv[keep], ne[keep], nw[keep]
    cap = np.clip(rng.normal(48, 9, nu.shape) * (1 - 0.45 * nw), 18, 80)   # design capacity mm/hr

    # edges: each node drains to up to 2 nearby lower neighbours
    n = len(nu)
    P = np.stack([nu, nv], 1)
    edges = set()
    for i in range(n):
        dist = np.hypot(P[:, 0] - P[i, 0], P[:, 1] - P[i, 1])
        order = np.argsort(dist)[1:8]
        lower = [j for j in order if ne[j] < ne[i] - 0.02 and dist[j] < 0.05][:2]
        for j in lower:
            edges.add((min(i, int(j)), max(i, int(j))))
    return nu, nv, ne, nw, cap, sorted(edges)


def scenarios(ne, nw, cap):
    heads, risks, flows = [], [], []
    for R in RAINS:
        runoff = R * (0.25 + 1.2 * nw)
        depth = np.maximum(0.0, runoff - cap) / 90.0          # surcharge depth (m)
        head = ne + depth
        risk = 1 / (1 + np.exp(-(depth - 0.12) / 0.10))
        risk = np.where(depth <= 0, np.minimum(risk, 0.05 + 0.4 * runoff / np.maximum(cap, 1) * 0.1), risk)
        flow = np.minimum(runoff, cap) * (1 + 3 * nw)
        heads.append(np.round(head, 3).tolist())
        risks.append(np.round(risk, 3).tolist())
        flows.append(np.round(flow, 1).tolist())
    return heads, risks, flows


def main():
    rng = np.random.default_rng(SEED)
    U, V, elev, wet, d = build_terrain(rng)
    nu, nv, ne, nw, cap, edges = build_nodes(elev, wet, d, rng)
    heads, risks, flows = scenarios(ne, nw, cap)

    OUT.mkdir(parents=True, exist_ok=True)
    # heightmap: uint16, (h + 20) * 100  (1 cm resolution)
    hm = np.clip((elev + 20.0) * 100.0, 0, 65535).astype("<u2")
    (OUT / "heightmap.bin").write_bytes(hm.tobytes())

    mid_lat = (LAT0 + LAT1) / 2
    w_km = (LON1 - LON0) * 111.32 * np.cos(np.radians(mid_lat))
    h_km = (LAT1 - LAT0) * 110.57
    districts = [
        ("Vashi", 19.077, 73.000), ("Koparkhairane", 19.103, 73.010),
        ("Ghansoli", 19.120, 73.005), ("Nerul", 19.033, 73.019),
        ("Belapur CBD", 19.019, 73.038), ("Kharghar", 19.048, 73.066),
        ("Sanpada", 19.066, 73.012), ("Seawoods", 19.000, 73.020),
    ]
    doc = {
        "meta": {
            "city": "Navi Mumbai",
            "source": "surrogate-standin",
            "note": ("Procedural terrain + heuristic surcharge model. NOT SWMM and NOT trained-GNN "
                     "output. Replace with a real export (same schema) when available."),
            "bounds": {"lat0": LAT0, "lat1": LAT1, "lon0": LON0, "lon1": LON1},
            "grid": G, "size_km": [round(float(w_km), 2), round(float(h_km), 2)],
            "height_encoding": {"offset_m": 20.0, "scale": 100.0},
            "inference_ms": None,
        },
        "districts": [{"name": n, "u": round(uv(a, b)[0], 4), "v": round(uv(a, b)[1], 4)}
                      for n, a, b in districts],
        "nodes": {"u": np.round(nu, 4).tolist(), "v": np.round(nv, 4).tolist(),
                  "elev": np.round(ne, 2).tolist(), "cap": np.round(cap, 1).tolist()},
        "edges": [x for e in edges for x in e],
        "rains": RAINS,
        "scenarios": {"head": heads, "risk": risks, "flow": flows},
    }
    (OUT / "navi-mumbai.json").write_text(json.dumps(doc, separators=(",", ":")))
    print(f"nodes={len(nu)} edges={len(edges)} scenarios={len(RAINS)}")
    print(f"elev range {elev.min():.1f}..{elev.max():.1f} m  -> {OUT}")


if __name__ == "__main__":
    main()
