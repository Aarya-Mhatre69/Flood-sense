"""Approximate storm-drain network for a REAL area, inferred from open data.

THIS IS NOT THE CITY'S REAL DRAINAGE SYSTEM. No drain map of Navi Mumbai is openly available, so we infer a plausible one:

  * where drains run : along main roads (OSM highway trunk..tertiary; Navi Mumbai's storm drains are roadside) and
                       along mapped nullahs / canals / streams (OSM waterway), which become open channels;
  * ground level     : CityTwin's ground-corrected Copernicus GLO-30 surface (same frame as the 3D twin); at drain
                       nodes its local 10th percentile, so embankments and flyovers do not force deep pipes;
  * where water goes : each drain node follows the least-cost path (length, heavily penalised uphill) to an outfall:
                       a node next to the sea / creek (low DEM cells connected to the map edge) or on ground <= 3 m
                       (creek edge, mangroves, holding ponds; Navi Mumbai's drains end in tidal holding ponds);
  * catchments       : every land cell drains to its nearest drain node; imperviousness from Overture building
                       footprints plus road area; slope from the DEM;
  * pipe sizes       : rational method for an ASSUMED design storm (default 50 mm/h), circular up to 1.8 m,
                       bigger flows and all OSM waterways as open rectangular channels.

Not modelled: tide at the outfalls (free outfalls), holding ponds and flap gates, pumps, culverts, real pipe sizes and
levels, blockage. Results on this network describe this approximation, not Navi Mumbai.
"""
from __future__ import annotations

import heapq
import json
import math
import struct
from pathlib import Path

import numpy as np

from swmm.network import SynthNetwork

PIPE_ROADS = ("motorway", "trunk", "primary", "secondary", "tertiary")
ROAD_WIDTH_M = {"motorway": 25, "trunk": 20, "primary": 16, "secondary": 12, "tertiary": 9, "unclassified": 6,
                "residential": 6, "living_street": 5}
CHANNELS = ("canal", "drain", "ditch", "stream", "river")
SNAP_M = 20.0          # vertices closer than this merge (road intersections)
SEG_M = 220.0          # target conduit length
CELL_M = 1000.0 / 64   # CityTwin terrain spacing (65 samples per 1 km chunk)


# ---------------------------------------------------------------- inputs

def load_terrain(citytwin_out: Path):
    """Stitch CityTwin CTT1 tiles into one heightfield Z[y, x] (metres, row 0 = south) + the manifest."""
    m = json.load(open(citytwin_out / "manifest.json"))
    t = m["terrain"]; n = t["grid_n"]; nx, ny = m["grid"]["nx"], m["grid"]["ny"]
    Z = np.zeros((ny * (n - 1) + 1, nx * (n - 1) + 1), np.float32)
    for c in t["chunks"]:
        b = (citytwin_out / c["file"]).read_bytes()
        if b[:4] != b"CTT1":
            raise ValueError(f"{c['file']}: not a CTT1 tile")
        tile = np.frombuffer(b, "<i2", n * n, 16).reshape(n, n).astype(np.float32) * 0.1
        y0, x0 = c["cy"] * (n - 1), c["cx"] * (n - 1)
        Z[y0:y0 + n, x0:x0 + n] = tile
    return Z, m


def sea_mask(Z: np.ndarray, level: float = 0.5) -> np.ndarray:
    """Low cells connected to the map edge (the creek / sea), as in CityTwin's flood scenario."""
    from scipy import ndimage
    low = Z <= level
    lab, _ = ndimage.label(low)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return np.isin(lab, edge[edge > 0])


def to_local(m: dict, lon, lat):
    (w, s), (mx, my) = m["projection"]["origin_lonlat"], m["projection"]["m_per_deg"]
    return (np.asarray(lon) - w) * mx, (np.asarray(lat) - s) * my


def to_lonlat(m: dict, x, y):
    (w, s), (mx, my) = m["projection"]["origin_lonlat"], m["projection"]["m_per_deg"]
    return w + np.asarray(x) / mx, s + np.asarray(y) / my


def _wkb_rings(b: bytes, o: int = 0):
    """Minimal WKB reader for (Multi)Polygon: yields exterior rings as (k,2) arrays of lon/lat."""
    bo = "<" if b[o] == 1 else ">"
    gt = struct.unpack_from(bo + "I", b, o + 1)[0]; o += 5
    if gt == 3:
        nr = struct.unpack_from(bo + "I", b, o)[0]; o += 4
        for r in range(nr):
            k = struct.unpack_from(bo + "I", b, o)[0]; o += 4
            pts = np.frombuffer(b, bo + "f8", 2 * k, o).reshape(k, 2); o += 16 * k
            if r == 0:
                yield pts
    elif gt == 6:
        npoly = struct.unpack_from(bo + "I", b, o)[0]; o += 4
        for _ in range(npoly):
            sub = b[o:]
            yield from _wkb_rings(sub)
            # advance past this polygon
            bo2 = "<" if sub[0] == 1 else ">"
            p = 5; nr = struct.unpack_from(bo2 + "I", sub, p)[0]; p += 4
            for _ in range(nr):
                k = struct.unpack_from(bo2 + "I", sub, p)[0]; p += 4 + 16 * k
            o += p


def building_fraction(parquet: Path, m: dict, shape) -> np.ndarray:
    """Share of each terrain cell covered by building footprints (area binned at the footprint centroid)."""
    import pyarrow.parquet as pq
    acc = np.zeros(shape)
    for wkb in pq.read_table(parquet, columns=["geometry"]).column("geometry").to_pylist():
        for ring in _wkb_rings(wkb):
            x, y = to_local(m, ring[:, 0], ring[:, 1])
            a = 0.5 * abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))
            i, j = int(round(y.mean() / CELL_M)), int(round(x.mean() / CELL_M))
            if 0 <= i < shape[0] and 0 <= j < shape[1]:
                acc[i, j] += a
    return np.clip(acc / CELL_M ** 2, 0, 1)


# ---------------------------------------------------------------- graph

def _polyline_local(m, way):
    g = way["geometry"]
    return np.stack(to_local(m, [p["lon"] for p in g], [p["lat"] for p in g]), 1)


def road_fraction(osm: dict, m: dict, shape) -> np.ndarray:
    acc = np.zeros(shape)
    for w in osm["elements"]:
        hw = w.get("tags", {}).get("highway")
        if hw not in ROAD_WIDTH_M or "geometry" not in w:
            continue
        p = _polyline_local(m, w)
        for a, b in zip(p[:-1], p[1:]):
            L = float(np.hypot(*(b - a))); k = max(1, int(L / 10))
            for t in (np.arange(k) + 0.5) / k:
                x, y = a + (b - a) * t
                i, j = int(round(y / CELL_M)), int(round(x / CELL_M))
                if 0 <= i < shape[0] and 0 <= j < shape[1]:
                    acc[i, j] += ROAD_WIDTH_M[hw] * L / k
    return np.clip(acc / CELL_M ** 2, 0, 1)


def drain_lines(osm: dict, m: dict):
    """(polyline, kind) for every way that carries drainage: main roads (pipe) and waterways (channel)."""
    out = []
    for w in osm["elements"]:
        tg = w.get("tags", {})
        if "geometry" not in w:
            continue
        if tg.get("highway") in PIPE_ROADS:
            out.append((_polyline_local(m, w), "pipe"))
        elif tg.get("waterway") in CHANNELS:
            out.append((_polyline_local(m, w), "channel"))
    return out


def build_graph(lines, land, bounds):
    """Snap vertices, merge, then cut every junction-to-junction chain into ~SEG_M pieces. Returns xy, edges."""
    key = lambda p: (int(round(p[0] / SNAP_M)), int(round(p[1] / SNAP_M)))  # noqa: E731
    vid, vxy, adj, ekind = {}, [], {}, {}

    def vert(p):
        k = key(p)
        if k not in vid:
            vid[k] = len(vxy); vxy.append(np.asarray(p, float)); adj[vid[k]] = set()
        return vid[k]
    for poly, kind in lines:
        # densify to <= SNAP_M*2 so long straight segments still meet crossing roads near the crossing
        pts = [poly[0]]
        for a, b in zip(poly[:-1], poly[1:]):
            L = float(np.hypot(*(b - a))); k = max(1, int(math.ceil(L / (2 * SNAP_M))))
            pts += [a + (b - a) * (t / k) for t in range(1, k + 1)]
        ids = [vert(p) for p in pts]
        for u, v in zip(ids[:-1], ids[1:]):
            if u != v:
                adj[u].add(v); adj[v].add(u)
                e = frozenset((u, v)); ekind[e] = "channel" if kind == "channel" or ekind.get(e) == "channel" else "pipe"
    vxy = np.array(vxy)
    keep = np.array([land(p) and bounds(p) for p in vxy])
    for u in list(adj):
        if not keep[u]:
            for v in adj.pop(u):
                adj.get(v, set()).discard(u)
    # chains between "junction" vertices (degree != 2) -> segments of ~SEG_M
    junction = {u for u, nb in adj.items() if len(nb) != 2}
    nodes, edges, seen = {}, [], set()

    def node(p):
        k = (round(p[0], 1), round(p[1], 1))
        if k not in nodes:
            nodes[k] = len(nodes)
        return nodes[k]
    starts = list(junction) or list(adj)[:1]
    for s in starts:
        for nb in adj[s]:
            if frozenset((s, nb)) in seen:
                continue
            chain = [s, nb]; seen.add(frozenset((s, nb)))
            while chain[-1] not in junction and chain[-1] != s:
                nxt = [w for w in adj[chain[-1]] if frozenset((chain[-1], w)) not in seen]
                if not nxt:
                    break
                seen.add(frozenset((chain[-1], nxt[0]))); chain.append(nxt[0])
            kind = "channel" if any(ekind.get(frozenset(e)) == "channel" for e in zip(chain[:-1], chain[1:])) else "pipe"
            P = vxy[chain]; d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
            if d[-1] < 1.0:
                continue
            k = max(1, int(round(d[-1] / SEG_M)))
            cuts = [np.array([np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])]) for t in np.linspace(0, d[-1], k + 1)]
            ids = [node(c) for c in cuts]
            for a, b in zip(ids[:-1], ids[1:]):
                if a != b:
                    edges.append((a, b, kind))
    xy = np.zeros((len(nodes), 2))
    for (x, y), i in nodes.items():
        xy[i] = (x, y)
    # merge duplicate edges, keep channel if any
    E = {}
    for a, b, k in edges:
        e = (min(a, b), max(a, b)); E[e] = "channel" if k == "channel" or E.get(e) == "channel" else "pipe"
    return xy, [(a, b, k) for (a, b), k in E.items()]


def _components(n, edges):
    par = list(range(n))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b, _ in edges:
        par[f(a)] = f(b)
    return np.array([f(i) for i in range(n)])


# ---------------------------------------------------------------- network

def build_osm_network(citytwin_out: Path, osm_json: Path, buildings_parquet: Path, design_mm_hr: float = 50.0,
                      min_cover_m: float = 1.0, min_slope: float = 0.001, outfall_spacing_m: float = 500.0,
                      outfall_max_ground_m: float = 3.0, min_component: int = 8,
                      design_margin: float = 1.3) -> SynthNetwork:
    from scipy import ndimage
    from scipy.spatial import cKDTree

    Z, m = load_terrain(citytwin_out)
    sea = sea_mask(Z)
    H, W = Z.shape
    ext = ((W - 1) * CELL_M, (H - 1) * CELL_M)
    bx0, by0 = to_local(m, m["bbox"][0], m["bbox"][1]); bx1, by1 = to_local(m, m["bbox"][2], m["bbox"][3])

    def cell(p):
        return min(H - 1, max(0, int(round(p[1] / CELL_M)))), min(W - 1, max(0, int(round(p[0] / CELL_M))))

    # drain levels follow the LOW ground around the road: road/rail embankments and flyovers are 10-25 m bumps in the
    # surface model that real drains pass under (culverts); the 10th percentile over ~265 m removes them
    Zlow = ndimage.percentile_filter(Z, 10, size=17)

    def z_at(p):
        x = np.clip(p[0] / CELL_M, 0, W - 1.001); y = np.clip(p[1] / CELL_M, 0, H - 1.001)
        i, j = int(y), int(x); fy, fx = y - i, x - j
        return float((Zlow[i, j] * (1 - fx) + Zlow[i, j + 1] * fx) * (1 - fy) + (Zlow[i + 1, j] * (1 - fx) + Zlow[i + 1, j + 1] * fx) * fy)
    osm = json.load(open(osm_json))
    xy, edges = build_graph(drain_lines(osm, m), land=lambda p: not sea[cell(p)],
                            bounds=lambda p: bx0 <= p[0] <= bx1 and by0 <= p[1] <= by1)
    # drop tiny disconnected pieces
    comp = _components(len(xy), edges)
    sizes = np.bincount(comp)
    keep = sizes[comp] >= min_component
    remap = -np.ones(len(xy), int); remap[keep] = np.arange(keep.sum())
    xy = xy[keep]; edges = [(remap[a], remap[b], k) for a, b, k in edges if keep[a] and keep[b]]
    N = len(xy)
    ground = np.array([z_at(p) for p in xy])

    # outfalls: nodes next to the sea, or on low ground (<= outfall_max_ground_m: creek edge, mangrove, holding pond),
    # at most one per outfall_spacing_m, at least one per component
    dist_sea = ndimage.distance_transform_edt(~sea) * CELL_M
    ds = np.array([dist_sea[cell(p)] for p in xy])
    comp = _components(N, edges)
    cand = sorted(np.where((ds < 300.0) | (ground <= outfall_max_ground_m))[0], key=lambda i: (ground[i], ds[i]))
    outs = []
    for i in cand:
        if all(np.hypot(*(xy[i] - xy[o])) >= outfall_spacing_m for o in outs):
            outs.append(i)
    for c in np.unique(comp):
        members = np.where(comp == c)[0]
        if not any(comp[o] == c for o in outs):
            outs.append(int(members[np.argmin(ds[members] + 5.0 * ground[members])]))  # lowest / nearest the sea

    # drainage tree: multi-source Dijkstra from the outfalls; uphill flow is heavily penalised
    nb = {i: [] for i in range(N)}
    for a, b, k in edges:
        L = float(np.hypot(*(xy[a] - xy[b]))); nb[a].append((b, L)); nb[b].append((a, L))
    cost = np.full(N, np.inf); parent = -np.ones(N, int); pq = []
    for o in outs:
        cost[o] = 0.0; heapq.heappush(pq, (0.0, o))
    while pq:
        c, p = heapq.heappop(pq)
        if c > cost[p]:
            continue
        for ch, L in nb[p]:
            adverse = max(0.0, ground[p] - ground[ch]) / L      # water would have to flow uphill from ch to p
            nc = c + L * (1.0 + 200.0 * adverse)
            if nc < cost[ch]:
                cost[ch] = nc; parent[ch] = p; heapq.heappush(pq, (nc, ch))
    reach = np.isfinite(cost)
    order = np.argsort(-cost)                                    # leaves first

    # catchments: each land cell drains to its nearest node
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    land = ~sea & (jj * CELL_M >= bx0) & (jj * CELL_M <= bx1) & (ii * CELL_M >= by0) & (ii * CELL_M <= by1)
    pts = np.stack([jj[land] * CELL_M, ii[land] * CELL_M], 1)
    rx = np.where(reach)[0]
    _, near = cKDTree(xy[rx]).query(pts)
    owner = rx[near]
    bfrac = building_fraction(buildings_parquet, m, Z.shape)
    rfrac = road_fraction(osm, m, Z.shape)
    built = np.clip(bfrac + rfrac, 0, 1)
    imp_cell = np.clip(0.05 + 1.15 * built, 0.05, 0.95)[land]   # +15%: yards, parking, footpaths around buildings
    gy, gx = np.gradient(Z, CELL_M)
    slope_cell = (np.hypot(gx, gy) * 100.0)[land]
    cell_ha = CELL_M ** 2 / 1e4
    area = np.bincount(owner, minlength=N) * cell_ha
    imperv = np.bincount(owner, imp_cell, minlength=N) / np.maximum(np.bincount(owner, minlength=N), 1) * 100
    slope = np.bincount(owner, slope_cell, minlength=N) / np.maximum(np.bincount(owner, minlength=N), 1)
    slope = np.clip(slope, 0.3, 20.0)

    # cumulative catchment along the tree (runoff coefficient from imperviousness)
    Cr = 0.55 + 0.4 * imperv / 100.0              # matches SWMM runoff here under sustained rain (0.3+0.6*imp gave 1.5x less)
    cum = area * Cr
    for c in order:
        if reach[c] and parent[c] >= 0:
            cum[parent[c]] += cum[c]
    kind = {frozenset((a, b)): k for a, b, k in edges}
    tree = [(c, parent[c]) for c in range(N) if reach[c] and parent[c] >= 0]
    tree_set = {frozenset(e) for e in tree}
    extra = []
    for a, b, _ in edges:                          # other street segments become cross-connections
        if frozenset((a, b)) not in tree_set and reach[a] and reach[b]:
            extra.append((a, b))

    def section(a, b, share, S):
        """Rational-method size for link a->b. Returns (shape, depth_needed_m, link dict fields)."""
        Q = max(share * design_margin * design_mm_hr * cum[a] / 360.0, 0.02)
        D = (Q * 0.013 * 4 ** (2 / 3) / (math.pi / 4 * math.sqrt(S))) ** (3 / 8)
        if kind.get(frozenset((a, b))) == "channel" or D > 1.8:   # open rectangular channel (nullah)
            n = 0.025; h = float(np.clip(0.6 * Q ** 0.4, 0.8, 3.0)); w = 1.0
            cap = lambda w: (h * w) * ((h * w) / (w + 2 * h)) ** (2 / 3) * math.sqrt(S) / n  # noqa: E731
            while w < 60 and cap(w) < Q:
                w += 0.25
            De = (cap(w) * n * 4 ** (2 / 3) / (math.pi / 4 * math.sqrt(S))) ** (3 / 8)  # same capacity, circular
            return h + 0.3, dict(n=n, diam=round(De, 3), shape="RECT_OPEN", geom1=round(h, 2), geom2=round(w, 2))
        D = max(0.3, math.ceil(D / 0.05) * 0.05)
        return D + min_cover_m, dict(n=0.013, diam=D)

    # size -> set levels (cover over the pipe crown, min slope downstream) -> size again with the final slopes
    need = np.full(N, min_cover_m + 0.3)
    invert = ground - need
    for _ in range(3):
        for c in order:                            # leaves first: downstream end deep enough for every upstream pipe
            if reach[c] and parent[c] >= 0:
                p = parent[c]; L = float(np.hypot(*(xy[c] - xy[p])))
                invert[p] = min(invert[p], invert[c] - L * min_slope)
        need_new = np.full(N, min_cover_m + 0.3)
        for a, b in tree:
            L = float(np.hypot(*(xy[a] - xy[b])))
            d, _ = section(a, b, 1.0, max((invert[a] - invert[b]) / L, min_slope))
            need_new[a] = max(need_new[a], d); need_new[b] = max(need_new[b], d)
        need = need_new
        invert = np.minimum(invert, ground - need)
    max_depth = ground - invert

    links = []

    def add_link(a, b, share):
        L = max(10.0, float(np.hypot(*(xy[a] - xy[b]))))
        _, f = section(a, b, share, max((invert[a] - invert[b]) / L, min_slope))
        links.append(dict(id=f"C{len(links)}", frm=int(a), to=int(b), length=L, **f))
    for a, b in tree:
        add_link(a, b, 1.0)
    n_loops = 0
    for a, b in extra:
        if invert[a] < invert[b]:
            a, b = b, a
        if invert[a] - invert[b] >= 0.05:
            add_link(a, b, 0.25); n_loops += 1

    # outfall nodes: one short link from each outfall junction to a free outfall at the sea
    ids = [f"J{i}" for i in range(N)]
    is_out = np.zeros(N, bool)
    ox, oinv = [], []
    for o in outs:
        ids.append(f"OUT{len(ox)}")
        ox.append(xy[o] + np.array([-15.0, 0.0])); oinv.append(invert[o] - 0.3)
        _, f = section(o, o, 1.0, 0.3 / 20.0)
        links.append(dict(id=f"C{len(links)}", frm=int(o), to=len(ids) - 1, length=20.0, **f))
    k = len(outs)
    node_xy = np.vstack([xy, np.array(ox)])
    lon, lat = to_lonlat(m, node_xy[:, 0], node_xy[:, 1])
    net = SynthNetwork(
        ids, node_xy, np.append(invert, oinv), np.append(max_depth, np.zeros(k)), np.append(is_out, np.ones(k, bool)),
        np.append(area, np.zeros(k)), np.append(imperv, np.zeros(k)), np.append(slope, np.zeros(k)), links,
        meta=dict(source="approximate network inferred from OpenStreetMap roads/waterways + Copernicus DEM (swmm/osm_network.py)",
                  design_mm_hr=design_mm_hr, n_loops=n_loops, n_outfalls=k, unreached_nodes=int((~reach).sum()),
                  lon=lon.tolist(), lat=lat.tolist(), city=m["name"], origin_lonlat=m["projection"]["origin_lonlat"],
                  m_per_deg=m["projection"]["m_per_deg"], catchment_ha=float(area.sum()),
                  title="FloodSense APPROXIMATE drainage network for " + m["title"] + " (inferred from open data, not the real system)",
                  # street surface that floods around a node: 3% of its catchment, 400..5000 m2 (synthnet uses 400)
                  ponded_area_m2=np.append(np.clip(0.03 * area * 1e4, 400.0, 5000.0), np.full(k, 400.0)).tolist(),
                  terrain_extent_m=[float(e) for e in ext]))
    return net
