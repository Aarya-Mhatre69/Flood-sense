"""Offline tests for workstream D: graph_io, swmm_parser, graph_builder, migrations, fetch script."""

from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from app.data import feature_engine as fe
from app.data import graph_builder as gb
from app.data.graph_io import GraphFormatError, load_graph, save_graph
from app.data.swmm_parser import SWMMParseError, parse_swmm_text

ROOT = Path(__file__).resolve().parents[2]

INP_US = """
[TITLE]
tiny
[OPTIONS]
FLOW_UNITS CFS
[JUNCTIONS]
;;Name Elev MaxDepth InitDepth Sur Apond
J1 100 10 0 0 0
J2 90  0  0 0 0
[OUTFALLS]
O1 80 FREE NO
[CONDUITS]
C1 J1 J2 1000 0.013 0 0
C2 J2 O1 500  0.013 0 0
[XSECTIONS]
C1 CIRCULAR 2 0 0 0 1
C2 CIRCULAR 3 0 0 0 1
[SUBCATCHMENTS]
S1 RG1 J1 10 50 500 1 0
[RAINGAGES]
RG1 INTENSITY 0:05 1.0 TIMESERIES T1
[COORDINATES]
J1 0 0
J2 1000 0
O1 2000 0
"""
INP_SI = INP_US.replace("FLOW_UNITS CFS", "FLOW_UNITS CMS")


# ── graph_io ──────────────────────────────────────────────────────────────────

def _graph(n: int = 4) -> dict:
    rng = np.random.default_rng(0)
    nf = rng.random((n, 8)).astype(np.float32)
    ea = rng.random((n - 1, 3)).astype(np.float32)
    g = {
        "node_features": nf, "edge_attr": ea,
        "edge_index": np.array([np.arange(n - 1), np.arange(1, n)], dtype=np.int64),
        "node_ids": np.array([f"n{i}" for i in range(n)]),
        "lat": np.linspace(19, 19.1, n), "lon": np.linspace(72.8, 72.9, n),
        "elevation_m": rng.random(n).astype(np.float32), "max_depth_m": np.ones(n, np.float32),
        "flood_prone": np.zeros(n, bool),
    }
    for k, v in fe.compute_stats(nf).items():
        g[f"node_feat_{k}"] = v
    for k, v in fe.compute_stats(ea).items():
        g[f"edge_feat_{k}"] = v
    g["metadata"] = {
        "display_name": "T", "center_lat": 19.0, "center_lon": 72.8, "data_source": "swmm",
        "n_nodes": n, "n_edges": n - 1, "created": "2026-01-01T00:00:00+00:00",
        "node_feature_names": list(fe.NODE_FEATURE_NAMES), "edge_feature_names": list(fe.EDGE_FEATURE_NAMES),
        "topology_only": False,
    }
    return g


def test_graph_io_round_trip(tmp_path):
    g = _graph()
    save_graph(tmp_path / "city", g)
    assert (tmp_path / "city.npz").exists() and (tmp_path / "city.json").exists()
    out = load_graph(tmp_path / "city")
    for k in ("node_features", "edge_index", "edge_attr", "lat", "lon", "elevation_m", "node_feat_mean"):
        np.testing.assert_array_equal(out[k], g[k])
    assert out["node_ids"].tolist() == g["node_ids"].tolist()
    assert out["edge_index"].dtype == np.int64 and out["node_features"].dtype == np.float32
    assert out["metadata"]["topology_only"] is False


def test_graph_io_rejects_pickled_object_arrays(tmp_path):
    g = _graph()
    save_graph(tmp_path / "ok", g)
    # craft an npz whose node_ids is an object array (needs pickle to load)
    arrays = {k: v for k, v in np.load(tmp_path / "ok.npz").items()}
    arrays["node_ids"] = np.array([{"a": 1}, "x", "y", "z"], dtype=object)
    np.savez(tmp_path / "bad.npz", **arrays)
    (tmp_path / "bad.json").write_text((tmp_path / "ok.json").read_text())
    with pytest.raises(GraphFormatError):
        load_graph(tmp_path / "bad")
    with pytest.raises(GraphFormatError):
        save_graph(tmp_path / "x", {**g, "node_ids": np.array([object(), 1, 2, 3], dtype=object)})


def test_graph_io_validates_shapes_and_metadata(tmp_path):
    g = _graph()
    bad = {**g, "lat": g["lat"][:-1]}
    with pytest.raises(GraphFormatError, match="lat"):
        save_graph(tmp_path / "a", bad)
    bad = {**g, "edge_index": np.array([[0, 1, 2], [1, 2, 99]])}
    with pytest.raises(GraphFormatError, match="edge_index"):
        save_graph(tmp_path / "b", bad)
    bad = {**g, "metadata": {**g["metadata"], "data_source": "magic"}}
    with pytest.raises(GraphFormatError, match="data_source"):
        save_graph(tmp_path / "c", bad)
    with pytest.raises(FileNotFoundError):
        load_graph(tmp_path / "missing")


# ── swmm_parser ───────────────────────────────────────────────────────────────

def test_swmm_parser_us_units_converted_to_si():
    net = parse_swmm_text(INP_US)
    assert net.unit_system == "US" and net.coords_are_local
    j1 = net.nodes.set_index("node_id").loc["J1"]
    assert j1.elevation_m == pytest.approx(100 * 0.3048)
    assert j1.max_depth_m == pytest.approx(10 * 0.3048)
    assert j1.area_m2 == pytest.approx(10 * 4046.8564224)          # acres
    c1 = net.edges.set_index("link_id").loc["C1"]
    assert c1.length_m == pytest.approx(1000 * 0.3048)
    # J2 had MaxDepth 0 -> inferred from crown of connected conduits (3 ft pipe at outfall side)
    j2 = net.nodes.set_index("node_id").loc["J2"]
    assert j2.max_depth_inferred and j2.max_depth_m == pytest.approx(3 * 0.3048)
    assert net.raingages[0]["rain_interval_min"] == 5
    assert net.skipped_links == {}


def test_swmm_parser_si_units_not_scaled():
    net = parse_swmm_text(INP_SI)
    assert net.unit_system == "SI"
    assert net.nodes.set_index("node_id").loc["J1"].elevation_m == pytest.approx(100.0)
    assert net.nodes.set_index("node_id").loc["J1"].area_m2 == pytest.approx(100_000.0)  # hectares
    # same geometry in feet vs metres => capacity differs, SI pipe is bigger
    cap_us = parse_swmm_text(INP_US).edges.capacity_proxy.iloc[0]
    cap_si = net.edges.capacity_proxy.iloc[0]
    assert cap_si > 5 * cap_us


def test_swmm_parser_local_frame_and_crs():
    net = parse_swmm_text(INP_SI, center_lat=19.0, center_lon=72.8)
    assert net.coords_are_local
    assert net.nodes.lat.mean() == pytest.approx(19.0, abs=1e-6)       # centred, NOT stacked at one point
    assert net.nodes.lon.nunique() == 3
    coords = "[COORDINATES]\nJ1 72.80 19.00\nJ2 72.81 19.00\nO1 72.82 19.00\n"
    inp_ll = INP_SI[:INP_SI.index("[COORDINATES]")] + coords
    net2 = parse_swmm_text(inp_ll, crs="EPSG:4326")
    assert not net2.coords_are_local
    assert net2.nodes.set_index("node_id").loc["J2"].lon == pytest.approx(72.81)


@pytest.mark.parametrize("mutate,msg", [
    (lambda s: s.replace("C1 CIRCULAR 2 0 0 0 1", ""), "XSECTIONS"),
    (lambda s: s.replace("\nJ2 1000 0\n", "\n"), "COORDINATES"),
    (lambda s: s.replace("FLOW_UNITS CFS", "FLOW_UNITS XYZ"), "FLOW_UNITS"),
    (lambda s: s.replace("C1 J1 J2 1000", "C1 J1 NOPE 1000"), "unknown node"),
    (lambda s: s.replace("J1 100 10 0 0 0", "J1 abc 10 0 0 0"), "not a number"),
])
def test_swmm_parser_fails_loudly(mutate, msg):
    with pytest.raises(SWMMParseError, match=msg):
        parse_swmm_text(mutate(INP_US))


# ── graph_builder ─────────────────────────────────────────────────────────────

def _osm_graph() -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    pts = {1: (19.0726, 72.8826), 2: (19.0730, 72.8830), 3: (19.0800, 72.9000), 4: (19.0900, 72.9100)}
    for i, (la, lo) in pts.items():
        g.add_node(i, y=la, x=lo)
    for u, v in ((1, 2), (2, 3), (3, 4)):
        g.add_edge(u, v, length=100.0)
    return g


def test_osm_fallback_marks_topology_only_and_uses_injected_elevation(tmp_path):
    calls = []

    def fake_dem(lats, lons):
        calls.append(len(lats))
        return [10.0 + 5 * i for i in range(len(lats))]

    g = gb.build_graph(use_osm_fallback=True, osm_graph=_osm_graph(), city_name="t",
                       elevation_fn=fake_dem, graph_dir=tmp_path)
    m = g["metadata"]
    assert m["topology_only"] is True and m["max_depth_assumed"] is True
    assert m["elevation_source"] == "injected" and calls == [4]
    assert m["bidirectional"] is True and m["n_edges"] == 6            # reverse edges added
    assert g["elevation_m"].max() > g["elevation_m"].min()
    assert load_graph(tmp_path / "t")["metadata"]["topology_only"] is True


def test_osm_fallback_elevation_failure_is_visible(tmp_path):
    def boom(lats, lons):
        raise RuntimeError("offline")

    g = gb.build_graph(use_osm_fallback=True, osm_graph=_osm_graph(), city_name="t",
                       elevation_fn=boom, graph_dir=tmp_path, save=False)
    assert g["metadata"]["elevation_source"] == "none" and g["metadata"]["topology_only"] is True
    assert np.all(g["elevation_m"] == 0)


def test_directed_by_default_for_swmm_and_optional_reverse(tmp_path):
    net = parse_swmm_text(INP_SI, center_lat=19.0, center_lon=72.8)
    g1 = gb.build_graph(net, city_name="s", graph_dir=tmp_path, save=False)
    g2 = gb.build_graph(net, city_name="s", graph_dir=tmp_path, save=False, bidirectional=True)
    assert g1["metadata"]["n_edges"] == 2 and g2["metadata"]["n_edges"] == 4
    assert g1["metadata"]["topology_only"] is False and g1["metadata"]["coords_are_local"] is True
    assert not g1["flood_prone"].any()                     # hotspots not applied to a local frame


def test_nearest_hotspot_returns_nearest_not_first():
    hs = [{"name": "far", "lat": 19.0000, "lon": 72.0000 + 0.0040},
          {"name": "near", "lat": 19.0000, "lon": 72.0000 + 0.0005},
          {"name": "outside", "lat": 19.5, "lon": 72.5}]
    # both 'far' (~420 m) and 'near' (~52 m) are within 500 m; 'far' is listed first
    assert gb._nearest_hotspot(19.0, 72.0, hs) == "near"
    assert gb._nearest_hotspot(19.0, 74.0, hs) is None


def test_betweenness_switches_to_sampling_for_large_graphs(monkeypatch):
    G = nx.path_graph(30, create_using=nx.DiGraph)
    for n in G.nodes:
        G.nodes[n].update(lat=19.0, lon=72.0)
    seen = {}
    real = nx.betweenness_centrality

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)

    monkeypatch.setattr(nx, "betweenness_centrality", spy)
    monkeypatch.setattr(gb, "BETWEENNESS_EXACT_MAX_NODES", 10)
    monkeypatch.setattr(gb, "BETWEENNESS_SAMPLES", 5)
    _, k = gb._post_process(G, apply_hotspots=False)
    assert k == 5 and seen["k"] == 5 and seen["seed"] == 0


def test_fetch_elevations_batches_and_caches(tmp_path, monkeypatch):
    import requests
    batches = []

    class R:
        def __init__(self, n):
            self.n = n

        def raise_for_status(self):
            pass

        def json(self):
            return {"elevation": [1.5] * self.n}

    def fake_get(url, params=None, timeout=None):
        n = len(params["latitude"].split(","))
        batches.append(n)
        return R(n)

    monkeypatch.setattr(requests, "get", fake_get)
    lats = [19 + i * 1e-3 for i in range(250)]
    lons = [72 + i * 1e-3 for i in range(250)]
    cache = tmp_path / "c.json"
    assert gb.fetch_elevations(lats, lons, cache) == [1.5] * 250
    assert batches == [100, 100, 50]
    gb.fetch_elevations(lats, lons, cache)
    assert batches == [100, 100, 50]                          # second call fully cached


# ── migrations ────────────────────────────────────────────────────────────────

def test_no_anon_write_policy_after_all_migrations():
    sql_files = sorted((ROOT / "db" / "migrations").glob("*.sql"))
    assert len(sql_files) >= 2
    policies: dict[str, str] = {}
    for f in sql_files:
        text = re.sub(r"--[^\n]*", "", f.read_text(encoding="utf-8"))
        for stmt in text.split(";"):
            s = " ".join(stmt.split())
            m = re.match(r"(?i)CREATE POLICY (\w+) ON (\w+) (?:AS \w+ )?FOR (\w+)", s)
            if m:
                policies[m.group(1)] = f"{m.group(3).upper()}"
            m = re.match(r"(?i)DROP POLICY (?:IF EXISTS )?(\w+) ON", s)
            if m:
                policies.pop(m.group(1), None)
    writes = {n: c for n, c in policies.items() if c in ("INSERT", "UPDATE", "DELETE", "ALL")}
    assert not writes, f"public write policies remain after migrations: {writes}"
    assert any(c == "SELECT" for c in policies.values())
    m2 = (ROOT / "db" / "migrations" / "002_lock_down_rls.sql").read_text(encoding="utf-8")
    assert re.search(r"(?i)REVOKE\s+(ALL|INSERT)", m2) and "swmm" in m2 and "synthetic" in m2


def test_001_alone_is_secure_and_idempotent():
    """001 must end in the final secure state by itself and be safe to re-run."""
    text = re.sub(r"--[^\n]*", "", (ROOT / "db" / "migrations" / "001_init.sql").read_text(encoding="utf-8"))
    flat = " ".join(text.split())
    assert not re.search(r"(?i)FOR (INSERT|UPDATE|DELETE|ALL)", flat), "001 creates public write policies"
    assert not re.search(r"(?i)CREATE POLICY (predictions_read|flood_events_read)", flat)
    assert not re.search(r"(?i)INSERT INTO cities", flat), "001 must not seed rows"
    for pol, table in re.findall(r"(?i)CREATE POLICY (\w+) ON (\w+)", flat):
        assert re.search(rf"(?i)DROP POLICY IF EXISTS {pol} ON {table}", flat), f"policy {pol} not re-runnable"
    for trg in re.findall(r"(?i)CREATE TRIGGER (\w+)", flat):
        assert re.search(rf"(?i)DROP TRIGGER IF EXISTS {trg} ON", flat), f"trigger {trg} not re-runnable"
    assert re.search(r"(?i)\bBEGIN;", flat) and re.search(r"(?i)\bCOMMIT;", flat)


# ── fetch_artifacts ───────────────────────────────────────────────────────────

def _load_fetch():
    import importlib.util
    spec = importlib.util.spec_from_file_location("fetch_artifacts", ROOT / "scripts" / "fetch_artifacts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fetch_artifacts_noop_without_url(monkeypatch, capsys):
    monkeypatch.delenv("ARTIFACT_URL", raising=False)
    assert _load_fetch().main() == 0


def test_fetch_artifacts_rejects_unsafe_zip_and_bad_hash(tmp_path):
    fa = _load_fetch()
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(ValueError):
        fa.extract(z, tmp_path / "out")
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr("city.json", "{}")
    assert fa.extract(good, tmp_path / "out2") == ["city.json"]
    assert fa.sha256_file(good) == hashlib.sha256(good.read_bytes()).hexdigest()
