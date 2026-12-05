"""
SWMM .inp parser for FloodSense.

Why a hand-written parser instead of swmm-api?  swmm-api 0.4.0 imports
`numpy.NaN` (removed in NumPy 2) and its package name is `swmm_api`, not
`swmm.api` as the old code assumed, so the previous parser could never run.
The sections we need are plain whitespace-separated tables with a documented
column order (EPA SWMM 5 manual, Appendix D), so reading them directly is
smaller, has no heavy dependency and is fully testable.

Sections read
-------------
[OPTIONS]       FLOW_UNITS (unit system), LINK_OFFSETS
[JUNCTIONS] [OUTFALLS] [STORAGE] [DIVIDERS]   -> nodes
[CONDUITS] [XSECTIONS]                        -> edges (+ full-pipe Manning capacity)
[SUBCATCHMENTS]                               -> contributing area per node
[COORDINATES]                                 -> node positions
[RAINGAGES]                                   -> gage names / intervals (no position)

Units: everything is converted to SI.  FLOW_UNITS in {CFS, GPM, MGD} means the
US system (lengths/elevations/depths in ft, subcatchment area in acres);
{CMS, LPS, MLD} means SI (m, hectares).

Coordinates: if a CRS is supplied they are transformed to WGS84 with pyproj.
Otherwise the network is laid out in a *local planar frame* (metres, centred
on the given centre) and `coords_are_local=True` is set; such lat/lon are NOT
geographic and must not be matched against real-world hotspots or rainfall.

Not supported (counted in `skipped_links`, never silently dropped): pumps,
orifices, weirs, outlets.  Everything missing or malformed raises
SWMMParseError instead of defaulting to 0.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from app.utils.logger import logger

FT_TO_M = 0.3048
ACRE_TO_M2 = 4046.8564224
HA_TO_M2 = 10_000.0
MIN_SLOPE = 1e-4          # floor for Manning slope (flat pipes otherwise give 0 capacity)

_US_UNITS = {"CFS", "GPM", "MGD"}
_SI_UNITS = {"CMS", "LPS", "MLD"}
_TOKEN = re.compile(r'"[^"]*"|\S+')


class SWMMParseError(ValueError):
    """Raised for missing/malformed SWMM input; never replaced by silent defaults."""


@dataclass
class SWMMNetwork:
    """
    nodes columns : node_id, node_type, elevation_m, max_depth_m, init_depth_m,
                    area_m2, x_m, y_m, lat, lon, max_depth_inferred
    edges columns : link_id, from_node, to_node, length_m, roughness,
                    in_offset_m, out_offset_m, capacity_proxy (full-pipe Manning flow, m3/s)
    raingages     : list of {name, rain_interval_min, data_source}
    """
    nodes: pd.DataFrame = field(default_factory=pd.DataFrame)
    edges: pd.DataFrame = field(default_factory=pd.DataFrame)
    raingages: list[dict] = field(default_factory=list)
    source_file: str = ""
    flow_units: str = "CFS"
    unit_system: str = "US"
    coords_are_local: bool = True
    crs: Optional[str] = None
    skipped_links: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# ── low-level reading ─────────────────────────────────────────────────────────

def _split_sections(text: str) -> dict[str, list[list[str]]]:
    sections: dict[str, list[list[str]]] = {}
    current: Optional[str] = None
    for raw in text.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip().upper()
            sections.setdefault(current, [])
            continue
        if current is None:
            continue
        sections[current].append([t.strip('"') for t in _TOKEN.findall(line)])
    return sections


def _num(tok: str, what: str, where: str) -> float:
    try:
        v = float(tok)
    except (TypeError, ValueError):
        raise SWMMParseError(f"{where}: {what} {tok!r} is not a number") from None
    if not math.isfinite(v):
        raise SWMMParseError(f"{where}: {what} is not finite")
    return v


def _need(row: list[str], n: int, section: str) -> None:
    if len(row) < n:
        raise SWMMParseError(f"[{section}] row {' '.join(row)!r} has {len(row)} fields, needs >= {n}")


def _options(sections: dict) -> dict[str, str]:
    return {r[0].upper(): r[1] for r in sections.get("OPTIONS", []) if len(r) >= 2}


def _hhmm_to_min(tok: str, where: str) -> float:
    parts = tok.split(":")
    try:
        if len(parts) == 1:
            return float(parts[0])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        return int(parts[0]) * 60 + int(parts[1]) + float(parts[2]) / 60
    except ValueError:
        raise SWMMParseError(f"{where}: bad time interval {tok!r}") from None


# ── hydraulics ────────────────────────────────────────────────────────────────

def _full_pipe_flow(shape: str, g1: float, g2: float, n: float, slope: float, barrels: int) -> tuple[float, bool]:
    """Manning full-flow Q (m3/s). Returns (Q, shape_was_approximated)."""
    shape = shape.upper()
    approx = False
    if shape in ("RECT_CLOSED", "RECT_OPEN") and g1 > 0 and g2 > 0:
        area = g1 * g2
        perim = 2 * (g1 + g2) if shape == "RECT_CLOSED" else g2 + 2 * g1
    else:
        approx = shape != "CIRCULAR"
        if g1 <= 0:
            raise SWMMParseError(f"cross-section {shape} has non-positive Geom1={g1}")
        area = math.pi * g1 ** 2 / 4
        perim = math.pi * g1
    radius = area / perim
    return barrels * (1.0 / n) * area * radius ** (2 / 3) * math.sqrt(slope), approx


# ── coordinates ───────────────────────────────────────────────────────────────

def _layout(nodes: pd.DataFrame, to_m: float, crs: Optional[str],
            center_lat: float, center_lon: float) -> bool:
    """Fill x_m, y_m, lat, lon in place. Returns coords_are_local."""
    x = nodes["x_raw"].to_numpy() * to_m
    y = nodes["y_raw"].to_numpy() * to_m
    nodes["x_m"] = x - x.mean()
    nodes["y_m"] = y - y.mean()
    if crs:
        try:
            from pyproj import Transformer
        except ImportError as exc:
            raise ImportError("pyproj is required to reproject SWMM coordinates (pip install pyproj)") from exc
        tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = tr.transform(nodes["x_raw"].to_numpy(), nodes["y_raw"].to_numpy())
        lat, lon = np.asarray(lat), np.asarray(lon)
        if not (np.isfinite(lat).all() and np.isfinite(lon).all()
                and (np.abs(lat) <= 90).all() and (np.abs(lon) <= 180).all()):
            raise SWMMParseError(f"coordinates are not valid in CRS {crs!r}; check the CRS")
        nodes["lat"], nodes["lon"] = lat, lon
        return False
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * max(math.cos(math.radians(center_lat)), 1e-6)
    nodes["lat"] = center_lat + nodes["y_m"] / m_per_deg_lat
    nodes["lon"] = center_lon + nodes["x_m"] / m_per_deg_lon
    return True


# ── main entry points ─────────────────────────────────────────────────────────

def parse_swmm_text(text: str, *, crs: Optional[str] = None,
                    center_lat: float = 0.0, center_lon: float = 0.0,
                    source_file: str = "") -> SWMMNetwork:
    sec = _split_sections(text)
    warnings: list[str] = []

    # units
    opts = _options(sec)
    flow_units = opts.get("FLOW_UNITS", "").upper()
    if not flow_units:
        flow_units = "CFS"
        warnings.append("FLOW_UNITS missing in [OPTIONS]; SWMM default CFS (US units) assumed")
    if flow_units in _US_UNITS:
        unit_system, L, A = "US", FT_TO_M, ACRE_TO_M2
    elif flow_units in _SI_UNITS:
        unit_system, L, A = "SI", 1.0, HA_TO_M2
    else:
        raise SWMMParseError(f"unknown FLOW_UNITS {flow_units!r}")
    offsets_are_elev = opts.get("LINK_OFFSETS", "DEPTH").upper() == "ELEVATION"

    # nodes
    nodes: dict[str, dict] = {}

    def add(nid: str, ntype: str, elev: float, depth: float, init: float):
        if nid in nodes:
            raise SWMMParseError(f"duplicate node id {nid!r}")
        nodes[nid] = dict(node_id=nid, node_type=ntype, elevation_m=elev * L,
                          max_depth_m=depth * L, init_depth_m=init * L)

    for r in sec.get("JUNCTIONS", []):
        _need(r, 3, "JUNCTIONS")
        w = f"[JUNCTIONS] {r[0]}"
        add(r[0], "junction", _num(r[1], "elevation", w), _num(r[2], "max depth", w),
            _num(r[3], "init depth", w) if len(r) > 3 else 0.0)
    for r in sec.get("OUTFALLS", []):
        _need(r, 3, "OUTFALLS")
        add(r[0], "outfall", _num(r[1], "elevation", f"[OUTFALLS] {r[0]}"), 0.0, 0.0)
    for r in sec.get("STORAGE", []):
        _need(r, 3, "STORAGE")
        w = f"[STORAGE] {r[0]}"
        add(r[0], "storage", _num(r[1], "elevation", w), _num(r[2], "max depth", w),
            _num(r[3], "init depth", w) if len(r) > 3 else 0.0)
    for r in sec.get("DIVIDERS", []):
        _need(r, 2, "DIVIDERS")
        add(r[0], "divider", _num(r[1], "elevation", f"[DIVIDERS] {r[0]}"), 0.0, 0.0)
    if not nodes:
        raise SWMMParseError("no nodes found ([JUNCTIONS]/[OUTFALLS]/[STORAGE]/[DIVIDERS] empty)")

    # cross sections
    xs: dict[str, tuple[str, float, float, int]] = {}
    for r in sec.get("XSECTIONS", []):
        _need(r, 3, "XSECTIONS")
        w = f"[XSECTIONS] {r[0]}"
        g1 = _num(r[2], "Geom1", w)
        g2 = _num(r[3], "Geom2", w) if len(r) > 3 else 0.0
        barrels = int(_num(r[6], "barrels", w)) if len(r) > 6 else 1
        xs[r[0]] = (r[1].upper(), g1 * L, g2 * L, max(barrels, 1))

    # conduits
    edge_rows, approx_shapes = [], 0
    for r in sec.get("CONDUITS", []):
        _need(r, 7, "CONDUITS")
        lid, u, v = r[0], r[1], r[2]
        w = f"[CONDUITS] {lid}"
        for end in (u, v):
            if end not in nodes:
                raise SWMMParseError(f"{w}: references unknown node {end!r}")
        length = _num(r[3], "length", w) * L
        n = _num(r[4], "roughness", w)
        if length <= 0 or n <= 0:
            raise SWMMParseError(f"{w}: length and roughness must be > 0")
        in_off = _num(r[5], "in offset", w) * L
        out_off = _num(r[6], "out offset", w) * L
        if lid not in xs:
            raise SWMMParseError(f"{w}: no [XSECTIONS] entry")
        edge_rows.append(dict(link_id=lid, from_node=u, to_node=v, length_m=length, roughness=n,
                              in_offset_m=in_off, out_offset_m=out_off))
    if not edge_rows:
        raise SWMMParseError("no conduits found in [CONDUITS]")

    # infer max depth where SWMM leaves it 0 (junction MaxDepth=0, outfalls, dividers):
    # SWMM uses the highest connected conduit crown above the node invert.
    crown: dict[str, float] = {}
    for e in edge_rows:
        _, g1, _, _ = xs[e["link_id"]]
        for end, off in ((e["from_node"], e["in_offset_m"]), (e["to_node"], e["out_offset_m"])):
            inv_off = (off - nodes[end]["elevation_m"]) if offsets_are_elev else off
            crown[end] = max(crown.get(end, 0.0), max(inv_off, 0.0) + g1)
    for nid, nd in nodes.items():
        nd["max_depth_inferred"] = False
        if nd["max_depth_m"] <= 0:
            if nid not in crown:
                raise SWMMParseError(f"node {nid!r} has max depth 0 and no connected conduit to infer it from")
            nd["max_depth_m"] = crown[nid]
            nd["max_depth_inferred"] = True

    # capacity
    for e in edge_rows:
        shape, g1, g2, barrels = xs[e["link_id"]]
        zu = nodes[e["from_node"]]["elevation_m"] + (
            e["in_offset_m"] - nodes[e["from_node"]]["elevation_m"] if offsets_are_elev else e["in_offset_m"])
        zd = nodes[e["to_node"]]["elevation_m"] + (
            e["out_offset_m"] - nodes[e["to_node"]]["elevation_m"] if offsets_are_elev else e["out_offset_m"])
        slope = max(abs(zu - zd) / e["length_m"], MIN_SLOPE)
        q, approx = _full_pipe_flow(shape, g1, g2, e["roughness"], slope, barrels)
        approx_shapes += int(approx)
        e["capacity_proxy"] = q
    if approx_shapes:
        warnings.append(f"{approx_shapes} conduits have non-circular/rectangular shapes; "
                        "capacity approximated as a circular pipe of diameter Geom1")

    # contributing area
    area_by_node: dict[str, float] = {}
    for r in sec.get("SUBCATCHMENTS", []):
        _need(r, 4, "SUBCATCHMENTS")
        outlet = r[2]
        if outlet in nodes:
            area_by_node[outlet] = area_by_node.get(outlet, 0.0) + _num(r[3], "area", f"[SUBCATCHMENTS] {r[0]}") * A

    # coordinates
    coords: dict[str, tuple[float, float]] = {}
    for r in sec.get("COORDINATES", []):
        _need(r, 3, "COORDINATES")
        w = f"[COORDINATES] {r[0]}"
        coords[r[0]] = (_num(r[1], "x", w), _num(r[2], "y", w))
    absent = sorted(set(nodes) - set(coords))
    if absent:
        raise SWMMParseError(f"{len(absent)} nodes have no [COORDINATES] (first: {absent[:5]})")

    nodes_df = pd.DataFrame(list(nodes.values()))
    nodes_df["area_m2"] = nodes_df["node_id"].map(area_by_node).fillna(0.0)
    nodes_df["x_raw"] = nodes_df["node_id"].map(lambda k: coords[k][0])
    nodes_df["y_raw"] = nodes_df["node_id"].map(lambda k: coords[k][1])
    local = _layout(nodes_df, L, crs, center_lat, center_lon)
    nodes_df = nodes_df.drop(columns=["x_raw", "y_raw"])
    if local:
        warnings.append("no CRS given: coordinates laid out in a local planar frame (coords_are_local=True)")

    gages = []
    for r in sec.get("RAINGAGES", []):
        _need(r, 5, "RAINGAGES")
        gages.append({"name": r[0], "rain_interval_min": _hhmm_to_min(r[2], f"[RAINGAGES] {r[0]}"),
                      "data_source": r[4].upper()})

    skipped = {k: len(sec[k]) for k in ("PUMPS", "ORIFICES", "WEIRS", "OUTLETS") if sec.get(k)}
    if skipped:
        warnings.append(f"non-conduit links skipped (not modelled): {skipped}")
    for w_ in warnings:
        logger.warning(w_)

    return SWMMNetwork(
        nodes=nodes_df, edges=pd.DataFrame(edge_rows), raingages=gages,
        source_file=source_file, flow_units=flow_units, unit_system=unit_system,
        coords_are_local=local, crs=crs, skipped_links=skipped, warnings=warnings,
    )


def load_swmm_file(path: str, *, crs: Optional[str] = None,
                   center_lat: float = 0.0, center_lon: float = 0.0) -> SWMMNetwork:
    """Parse a SWMM .inp file. See module docstring for units/CRS behaviour."""
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"SWMM .inp file not found: {p}")
    logger.info(f"Parsing SWMM file: {p}")
    text = p.read_text(encoding="utf-8", errors="replace")
    net = parse_swmm_text(text, crs=crs, center_lat=center_lat, center_lon=center_lon, source_file=str(p))
    logger.info(f"Parsed SWMM file: {len(net.nodes)} nodes, {len(net.edges)} conduits, "
                f"{len(net.raingages)} raingages ({net.flow_units})")
    return net
