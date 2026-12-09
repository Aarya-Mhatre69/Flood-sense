"""
Pickle-free graph persistence for FloodSense.

A graph lives in two files that share a *stem* (path without extension):

    <stem>.npz   numpy arrays (compressed, loaded with allow_pickle=False)
    <stem>.json  small metadata sidecar

Graph dict schema (what save_graph accepts and load_graph returns)
-------------------------------------------------------------------
Arrays (all raw SI units; per-feature statistics are stored alongside, see
app.data.feature_engine.compute_stats):

    node_features    (N, F) float32   raw features, order = metadata.node_feature_names
    node_feat_mean   (F,)   float32   per-feature statistics over this graph's nodes
    node_feat_std    (F,)   float32
    node_feat_min    (F,)   float32
    node_feat_max    (F,)   float32
    edge_index       (2, E) int64     COO, row 0 = source, row 1 = target
    edge_attr        (E, G) float32   raw, order = metadata.edge_feature_names
    edge_feat_mean/std/min/max (G,)   float32
    node_ids         (N,)   unicode   unique node names
    lat, lon         (N,)   float64   WGS84 degrees (or a local frame near the
                                      centre when metadata.coords_are_local)
    elevation_m      (N,)   float32   ground/invert elevation, metres
    max_depth_m      (N,)   float32   node depth, metres

Optional arrays (validated if present): flood_prone (N,) bool,
hotspot_name (N,) unicode, node_type (N,) unicode.

"metadata" (dict, JSON): display_name, center_lat, center_lon, data_source
('swmm' | 'osm' | 'synthetic'), n_nodes, n_edges, created (ISO-8601 UTC),
node_feature_names, edge_feature_names; plus free-form honesty flags such as
topology_only, coords_are_local, bidirectional, elevation_source.

No pickle is used anywhere: arrays are loaded with allow_pickle=False, so a
file containing object arrays is rejected rather than executed.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Union

import numpy as np

PathLike = Union[str, "os.PathLike[str]"]

DATA_SOURCES = ("swmm", "osm", "synthetic", "approximate_osm")  # approximate_osm: drains inferred from OSM + DEM (swmm/osm_network.py)

# name -> (ndim, numpy dtype kind(s) accepted)
_FLOAT = "f"
_REQUIRED_ARRAYS: dict[str, tuple[int, str]] = {
    "node_features":  (2, _FLOAT),
    "node_feat_mean": (1, _FLOAT),
    "node_feat_std":  (1, _FLOAT),
    "node_feat_min":  (1, _FLOAT),
    "node_feat_max":  (1, _FLOAT),
    "edge_index":     (2, "i"),
    "edge_attr":      (2, _FLOAT),
    "edge_feat_mean": (1, _FLOAT),
    "edge_feat_std":  (1, _FLOAT),
    "edge_feat_min":  (1, _FLOAT),
    "edge_feat_max":  (1, _FLOAT),
    "node_ids":       (1, "U"),
    "lat":            (1, _FLOAT),
    "lon":            (1, _FLOAT),
    "elevation_m":    (1, _FLOAT),
    "max_depth_m":    (1, _FLOAT),
}
_OPTIONAL_ARRAYS: dict[str, tuple[int, str]] = {
    "flood_prone":  (1, "b"),
    "hotspot_name": (1, "U"),
    "node_type":    (1, "U"),
}
_REQUIRED_META = (
    "display_name", "center_lat", "center_lon", "data_source",
    "n_nodes", "n_edges", "created",
    "node_feature_names", "edge_feature_names",
)


class GraphFormatError(ValueError):
    """Raised when a graph file or graph dict violates the schema."""


def _paths(path_stem: PathLike) -> tuple[Path, Path]:
    stem = Path(path_stem)
    # Tolerate a caller passing "x.npz" / "x.json".
    if stem.suffix in (".npz", ".json"):
        stem = stem.with_suffix("")
    return stem.with_name(stem.name + ".npz"), stem.with_name(stem.name + ".json")


def _canon(name: str, arr: Any, ndim: int, kind: str) -> np.ndarray:
    """Coerce to the canonical dtype for `kind`, rejecting object arrays."""
    a = np.asarray(arr)
    if a.dtype == object:
        raise GraphFormatError(f"'{name}' is an object array; pickled data is not allowed")
    if a.ndim != ndim:
        raise GraphFormatError(f"'{name}' must be {ndim}-D, got shape {a.shape}")
    if kind == _FLOAT:
        if a.dtype.kind not in "fiu":
            raise GraphFormatError(f"'{name}' must be numeric, got dtype {a.dtype}")
        return a.astype(np.float64 if name in ("lat", "lon") else np.float32, copy=False)
    if kind == "i":
        if a.dtype.kind not in "iu":
            raise GraphFormatError(f"'{name}' must be integer, got dtype {a.dtype}")
        return a.astype(np.int64, copy=False)
    if kind == "b":
        if a.dtype.kind != "b":
            raise GraphFormatError(f"'{name}' must be bool, got dtype {a.dtype}")
        return a
    if kind == "U":
        if a.dtype.kind != "U":
            a = a.astype(str) if a.dtype.kind in "OS" else a
            if a.dtype.kind != "U":
                raise GraphFormatError(f"'{name}' must be a unicode string array, got {a.dtype}")
        return a
    raise AssertionError(kind)


def _validate(arrays: dict[str, np.ndarray], meta: dict) -> None:
    missing = [k for k in _REQUIRED_META if k not in meta]
    if missing:
        raise GraphFormatError(f"metadata missing keys: {missing}")
    if meta["data_source"] not in DATA_SOURCES:
        raise GraphFormatError(
            f"metadata.data_source={meta['data_source']!r} not in {DATA_SOURCES}"
        )

    N, F = arrays["node_features"].shape
    E, G = arrays["edge_attr"].shape
    if N == 0:
        raise GraphFormatError("graph has no nodes")

    for k in ("node_ids", "lat", "lon", "elevation_m", "max_depth_m",
              "flood_prone", "hotspot_name", "node_type"):
        if k in arrays and arrays[k].shape != (N,):
            raise GraphFormatError(f"'{k}' has shape {arrays[k].shape}, expected ({N},)")
    for k in ("node_feat_mean", "node_feat_std", "node_feat_min", "node_feat_max"):
        if arrays[k].shape != (F,):
            raise GraphFormatError(f"'{k}' has shape {arrays[k].shape}, expected ({F},)")
    for k in ("edge_feat_mean", "edge_feat_std", "edge_feat_min", "edge_feat_max"):
        if arrays[k].shape != (G,):
            raise GraphFormatError(f"'{k}' has shape {arrays[k].shape}, expected ({G},)")
    ei = arrays["edge_index"]
    if ei.shape != (2, E):
        raise GraphFormatError(f"'edge_index' has shape {ei.shape}, expected (2, {E})")
    if E and (ei.min() < 0 or ei.max() >= N):
        raise GraphFormatError(f"'edge_index' has values outside [0, {N})")

    for k, a in arrays.items():
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            raise GraphFormatError(f"'{k}' contains NaN/inf")
    if len(set(arrays["node_ids"].tolist())) != N:
        raise GraphFormatError("'node_ids' are not unique")
    if (arrays["node_feat_std"] <= 0).any() or (arrays["edge_feat_std"] <= 0).any():
        raise GraphFormatError("feature std must be > 0 (floor it when computing stats)")

    if meta["n_nodes"] != N or meta["n_edges"] != E:
        raise GraphFormatError(
            f"metadata n_nodes/n_edges ({meta['n_nodes']}/{meta['n_edges']}) "
            f"do not match arrays ({N}/{E})"
        )
    if len(meta["node_feature_names"]) != F:
        raise GraphFormatError(f"node_feature_names has {len(meta['node_feature_names'])} entries, expected {F}")
    if len(meta["edge_feature_names"]) != G:
        raise GraphFormatError(f"edge_feature_names has {len(meta['edge_feature_names'])} entries, expected {G}")


def _split(graph: dict) -> tuple[dict[str, np.ndarray], dict]:
    if "metadata" not in graph:
        raise GraphFormatError("graph dict has no 'metadata'")
    arrays: dict[str, np.ndarray] = {}
    for name, (ndim, kind) in _REQUIRED_ARRAYS.items():
        if name not in graph:
            raise GraphFormatError(f"graph dict missing array '{name}'")
        arrays[name] = _canon(name, graph[name], ndim, kind)
    for name, (ndim, kind) in _OPTIONAL_ARRAYS.items():
        if name in graph and graph[name] is not None:
            arrays[name] = _canon(name, graph[name], ndim, kind)
    meta = dict(graph["metadata"])
    _validate(arrays, meta)
    return arrays, meta


def save_graph(path_stem: PathLike, graph: dict) -> tuple[Path, Path]:
    """Validate and write `<stem>.npz` + `<stem>.json`. Returns both paths."""
    arrays, meta = _split(graph)
    meta.setdefault("created", datetime.now(timezone.utc).isoformat())
    npz_path, json_path = _paths(path_stem)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    # Write to temp files in the same directory, then atomically replace.
    fd, tmp_npz = tempfile.mkstemp(dir=npz_path.parent, suffix=".npz.tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **arrays)
        fd2, tmp_json = tempfile.mkstemp(dir=npz_path.parent, suffix=".json.tmp")
        with os.fdopen(fd2, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, sort_keys=True, default=_json_default)
        os.replace(tmp_npz, npz_path)
        os.replace(tmp_json, json_path)
    finally:
        for t in (tmp_npz, locals().get("tmp_json")):
            if t and os.path.exists(t):
                os.unlink(t)
    return npz_path, json_path


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def load_graph(path_stem: PathLike) -> dict:
    """Load and validate a graph. Never unpickles. Raises FileNotFoundError / GraphFormatError."""
    npz_path, json_path = _paths(path_stem)
    if not npz_path.exists():
        raise FileNotFoundError(f"graph arrays not found: {npz_path}")
    if not json_path.exists():
        raise FileNotFoundError(f"graph metadata not found: {json_path}")

    try:
        with np.load(npz_path, allow_pickle=False) as z:
            raw = {k: z[k] for k in z.files}
    except ValueError as exc:  # e.g. "Object arrays cannot be loaded when allow_pickle=False"
        raise GraphFormatError(f"{npz_path.name}: {exc}") from exc
    except Exception as exc:
        raise GraphFormatError(f"{npz_path.name}: unreadable npz ({exc})") from exc

    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GraphFormatError(f"{json_path.name}: invalid JSON ({exc})") from exc
    if not isinstance(meta, dict):
        raise GraphFormatError(f"{json_path.name}: metadata must be a JSON object")

    unknown = set(raw) - set(_REQUIRED_ARRAYS) - set(_OPTIONAL_ARRAYS)
    if unknown:
        raise GraphFormatError(f"{npz_path.name}: unexpected arrays {sorted(unknown)}")

    graph = dict(raw)
    graph["metadata"] = meta
    arrays, meta = _split(graph)
    out: dict[str, Any] = dict(arrays)
    out["metadata"] = meta
    return out
