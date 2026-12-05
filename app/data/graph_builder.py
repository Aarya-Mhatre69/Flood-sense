"""
Graph builder for FloodSense.

Turns either a parsed SWMM network or an OpenStreetMap road graph into the
pickle-free graph dict defined in app.data.graph_io, and saves it.

  SWMM mode    real drainage network: real invert elevations, depths, pipe sizes.
  OSM fallback ROAD network used as a stand-in topology.  It is NOT a drainage
               network, so the result is always marked topology_only=True and
               max_depth_m / capacity are assumptions (max_depth_assumed=True).
               Elevation comes from a free DEM (Open-Meteo elevation API,
               ~90 m resolution) when reachable; otherwise elevation is 0 and
               metadata.elevation_source == "none".

Directionality: graphs are directed (SWMM flow direction matters).  Pass
`bidirectional=True` to add the reverse of every edge that has no reverse yet
(same attributes), so message passing can flow both ways.  OSM defaults to
bidirectional (roads are not flow-directed); SWMM defaults to False.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

import networkx as nx
import numpy as np

from app.config import CAPACITY_EPSILON, GRAPH_DIR, MUMBAI_FLOOD_HOTSPOTS, RAW_DIR
from app.data import feature_engine as fe
from app.data.graph_io import save_graph
from app.data.swmm_parser import SWMMNetwork
from app.utils.logger import logger

try:
    import osmnx as ox  # optional, ingest-time only
    _OSMNX_AVAILABLE = True
except ImportError:
    ox = None
    _OSMNX_AVAILABLE = False

HOTSPOT_RADIUS_M = 500.0
BETWEENNESS_EXACT_MAX_NODES = 1500   # above this use k-sampled approximation
BETWEENNESS_SAMPLES = 200
OSM_DEFAULT_MAX_DEPTH_M = 2.0        # assumption, flagged in metadata
OSM_DEFAULT_ROUGHNESS = 0.013
MIN_SLOPE = 1e-4
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
ELEVATION_BATCH = 100

ElevationFn = Callable[[Sequence[float], Sequence[float]], Sequence[float]]


# ── geometry ──────────────────────────────────────────────────────────────────

def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(a))


def _nearest_hotspot(lat: float, lon: float, hotspots: Optional[Sequence[dict]] = None,
                     radius_m: float = HOTSPOT_RADIUS_M) -> Optional[str]:
    """Name of the NEAREST hotspot within radius_m, else None."""
    best, best_d = None, radius_m
    for hs in (MUMBAI_FLOOD_HOTSPOTS if hotspots is None else hotspots):
        d = _haversine_m(lat, lon, hs["lat"], hs["lon"])
        if d < best_d:
            best, best_d = hs["name"], d
    return best


# ── elevation (free DEM) ──────────────────────────────────────────────────────

def fetch_elevations(lats: Sequence[float], lons: Sequence[float],
                     cache_path: Optional[Path] = None, timeout: float = 30.0) -> list[float]:
    """Elevation (m) per point from the Open-Meteo elevation API, batched (100/request)
    and cached on disk by rounded coordinate.  Raises on network/format failure.
    Tests inject their own `elevation_fn` instead of calling this."""
    import requests  # local: keep import-time light

    cache: dict[str, float] = {}
    if cache_path and Path(cache_path).exists():
        try:
            cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cache = {}
    keys = [f"{la:.5f},{lo:.5f}" for la, lo in zip(lats, lons)]
    todo = [i for i, k in enumerate(keys) if k not in cache]
    for s in range(0, len(todo), ELEVATION_BATCH):
        idx = todo[s:s + ELEVATION_BATCH]
        resp = requests.get(ELEVATION_URL, timeout=timeout, params={
            "latitude": ",".join(f"{lats[i]:.5f}" for i in idx),
            "longitude": ",".join(f"{lons[i]:.5f}" for i in idx),
        })
        resp.raise_for_status()
        vals = resp.json().get("elevation")
        if not isinstance(vals, list) or len(vals) != len(idx):
            raise ValueError("unexpected response from elevation API")
        for i, v in zip(idx, vals):
            cache[keys[i]] = float(v)
    if cache_path and todo:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_text(json.dumps(cache), encoding="utf-8")
    return [cache[k] for k in keys]


# ── SWMM -> nx ────────────────────────────────────────────────────────────────

def _build_swmm_graph(network: SWMMNetwork) -> nx.DiGraph:
    G = nx.DiGraph()
    for r in network.nodes.itertuples(index=False):
        G.add_node(r.node_id, elevation_m=float(r.elevation_m), max_depth_m=float(r.max_depth_m),
                   area_m2=float(r.area_m2), lat=float(r.lat), lon=float(r.lon),
                   node_type=str(r.node_type))
    for r in network.edges.itertuples(index=False):
        if r.from_node not in G or r.to_node not in G:
            raise ValueError(f"conduit {r.link_id} references a node that is not in the node table")
        G.add_edge(r.from_node, r.to_node, length_m=float(r.length_m),
                   roughness=float(r.roughness), capacity_proxy=float(r.capacity_proxy))
    logger.info(f"SWMM graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


# ── OSM -> nx ─────────────────────────────────────────────────────────────────

def _download_osm(center_lat: float, center_lon: float, radius_m: float):
    if not _OSMNX_AVAILABLE:
        raise ImportError("osmnx is required for the OSM fallback (pip install -r requirements-train.txt)")
    logger.info(f"Downloading OSM road graph within {radius_m:.0f} m of ({center_lat}, {center_lon})")
    return ox.graph_from_point((center_lat, center_lon), dist=radius_m,
                               network_type="drive", simplify=True)


def _osm_to_digraph(osm_graph: nx.Graph, elevations: Optional[Sequence[float]] = None) -> nx.DiGraph:
    """Collapse an osmnx (Multi)DiGraph to a simple DiGraph with standard attributes.
    `elevations` aligns with osm_graph.nodes order; None means elevation 0 (unknown)."""
    nodes = list(osm_graph.nodes(data=True))
    elev = [0.0] * len(nodes) if elevations is None else [float(e) for e in elevations]
    G = nx.DiGraph()
    for (nid, d), z in zip(nodes, elev):
        G.add_node(str(nid), elevation_m=z, max_depth_m=OSM_DEFAULT_MAX_DEPTH_M, area_m2=0.0,
                   lat=float(d["y"]), lon=float(d["x"]), node_type="road_node")
    for u, v, d in osm_graph.edges(data=True):
        if str(u) == str(v):
            continue
        length = float(d.get("length", 50.0))
        if length <= 0:
            continue
        if G.has_edge(str(u), str(v)):   # parallel edge: keep the shorter one
            if G[str(u)][str(v)]["length_m"] <= length:
                continue
        dz = abs(G.nodes[str(u)]["elevation_m"] - G.nodes[str(v)]["elevation_m"])
        slope = max(dz / max(length, CAPACITY_EPSILON), MIN_SLOPE)
        G.add_edge(str(u), str(v), length_m=length, roughness=OSM_DEFAULT_ROUGHNESS,
                   capacity_proxy=(1.0 / OSM_DEFAULT_ROUGHNESS) * math.sqrt(slope))
    return G


def _add_reverse_edges(G: nx.DiGraph) -> nx.DiGraph:
    for u, v, d in list(G.edges(data=True)):
        if not G.has_edge(v, u):
            G.add_edge(v, u, **d)
    return G


# ── post-processing ───────────────────────────────────────────────────────────

def _post_process(G: nx.DiGraph, *, apply_hotspots: bool, seed: int = 0) -> tuple[nx.DiGraph, Optional[int]]:
    """Add centrality, degree and hotspot features. Returns (G, betweenness_k or None if exact)."""
    n = G.number_of_nodes()
    k = None if n <= BETWEENNESS_EXACT_MAX_NODES else BETWEENNESS_SAMPLES
    logger.info(f"Betweenness centrality ({'exact' if k is None else f'approx, k={k}'}) on {n} nodes")
    centrality = nx.betweenness_centrality(G, k=k, normalized=True, seed=seed if k else None)
    for nid in G.nodes:
        hs = _nearest_hotspot(G.nodes[nid]["lat"], G.nodes[nid]["lon"]) if apply_hotspots else None
        i, o = G.in_degree(nid), G.out_degree(nid)
        G.nodes[nid].update(flood_prone=1.0 if hs else 0.0, hotspot_name=hs or "",
                            betweenness=float(centrality.get(nid, 0.0)),
                            in_degree=float(i), out_degree=float(o), degree=float(i + o))
    return G, k


# ── nx -> graph dict ──────────────────────────────────────────────────────────

def _to_graph_dict(G: nx.DiGraph) -> dict:
    ids = list(G.nodes())
    idx = {n: i for i, n in enumerate(ids)}
    col = lambda key: np.array([G.nodes[n][key] for n in ids])  # noqa: E731

    node_features = fe.assemble_node_features({name: col(name) for name in fe.NODE_FEATURE_NAMES})
    edges = list(G.edges())
    if not edges:
        raise ValueError("graph has no edges")
    edge_index = np.array([[idx[u] for u, _ in edges], [idx[v] for _, v in edges]], dtype=np.int64)
    edge_attr = fe.assemble_edge_features({
        name: np.array([G.edges[u, v][name] for u, v in edges]) for name in fe.EDGE_FEATURE_NAMES
    })
    ns, es = fe.compute_stats(node_features), fe.compute_stats(edge_attr)
    g = {
        "node_features": node_features, "edge_index": edge_index, "edge_attr": edge_attr,
        "node_ids": np.array(ids, dtype=str),
        "lat": col("lat").astype(np.float64), "lon": col("lon").astype(np.float64),
        "elevation_m": col("elevation_m").astype(np.float32),
        "max_depth_m": col("max_depth_m").astype(np.float32),
        "flood_prone": col("flood_prone") > 0,
        "hotspot_name": np.array([G.nodes[n]["hotspot_name"] for n in ids], dtype=str),
        "node_type": np.array([G.nodes[n]["node_type"] for n in ids], dtype=str),
    }
    for k, v in ns.items():
        g[f"node_feat_{k}"] = v
    for k, v in es.items():
        g[f"edge_feat_{k}"] = v
    return g


# ── public API ────────────────────────────────────────────────────────────────

def build_graph(
    network: Optional[SWMMNetwork] = None,
    use_osm_fallback: bool = False,
    city_name: str = "mumbai",
    *,
    display_name: Optional[str] = None,
    center_lat: float = 19.076,
    center_lon: float = 72.877,
    radius_m: float = 4000.0,
    bidirectional: Optional[bool] = None,
    fetch_elevation: bool = True,
    elevation_fn: Optional[ElevationFn] = None,
    osm_graph: Optional[nx.Graph] = None,
    save: bool = True,
    graph_dir: Optional[Path] = None,
) -> dict:
    """
    Build (and by default save to <graph_dir>/<city_name>.npz/.json) a graph dict.

    elevation_fn(lats, lons) -> elevations  injects the DEM source (tests mock this).
    osm_graph lets callers/tests supply an already-downloaded osmnx graph.
    """
    flags: dict = {}
    if network is not None:
        G = _build_swmm_graph(network)
        data_source = "swmm"
        bidirectional = bool(bidirectional)
        flags.update(topology_only=False, coords_are_local=network.coords_are_local,
                     flow_units=network.flow_units, source_unit_system=network.unit_system,
                     elevation_source="swmm_inp", max_depth_assumed=False,
                     skipped_links=network.skipped_links)
        apply_hotspots = not network.coords_are_local
    elif use_osm_fallback or osm_graph is not None:
        raw = osm_graph if osm_graph is not None else _download_osm(center_lat, center_lon, radius_m)
        node_list = list(raw.nodes(data=True))
        elevations, elev_source = None, "none"
        if fetch_elevation:
            fn = elevation_fn or (lambda la, lo: fetch_elevations(la, lo, RAW_DIR / "elevation_cache.json"))
            try:
                elevations = list(fn([d["y"] for _, d in node_list], [d["x"] for _, d in node_list]))
                if len(elevations) != len(node_list):
                    raise ValueError("elevation source returned the wrong number of values")
                elev_source = "open-meteo-dem" if elevation_fn is None else "injected"
            except Exception as exc:  # noqa: BLE001 - degrade visibly, never silently
                logger.warning(f"Elevation unavailable ({exc}); elevation_m=0 and topology_only stays True")
                elevations = None
        G = _osm_to_digraph(raw, elevations)
        data_source = "osm"
        bidirectional = True if bidirectional is None else bidirectional
        flags.update(topology_only=True, coords_are_local=False, elevation_source=elev_source,
                     max_depth_assumed=True, osm_radius_m=radius_m,
                     note="OSM road network used as topology stand-in; not a drainage network")
        apply_hotspots = True
    else:
        raise ValueError("Either a SWMMNetwork or use_osm_fallback=True is required.")

    if bidirectional:
        _add_reverse_edges(G)
    G, k = _post_process(G, apply_hotspots=apply_hotspots)
    graph = _to_graph_dict(G)
    graph["metadata"] = {
        "display_name": display_name or city_name.title(),
        "center_lat": float(center_lat), "center_lon": float(center_lon),
        "data_source": data_source,
        "n_nodes": int(len(graph["node_ids"])), "n_edges": int(graph["edge_index"].shape[1]),
        "created": datetime.now(timezone.utc).isoformat(),
        "node_feature_names": list(fe.NODE_FEATURE_NAMES),
        "edge_feature_names": list(fe.EDGE_FEATURE_NAMES),
        "bidirectional": bool(bidirectional),
        "betweenness_samples": k,   # null = exact
        "hotspots_applied": apply_hotspots,
        **flags,
    }

    if save:
        stem = (graph_dir or GRAPH_DIR) / city_name
        npz, _ = save_graph(stem, graph)
        logger.info(f"Graph saved to {npz} ({graph['metadata']['n_nodes']} nodes, "
                    f"{graph['metadata']['n_edges']} edges, "
                    f"{int(graph['flood_prone'].sum())} flood-prone, topology_only={flags['topology_only']})")
    return graph
