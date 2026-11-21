"""
City graph registry: normalises whatever app.data.graph_io.load_graph returns
(npz arrays + json metadata, no pickle) into an immutable GraphBundle that is
built once at startup (tensors / PyG Data are NOT rebuilt per request).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.config import GRAPH_DIR, MUMBAI_CENTER_LAT, MUMBAI_CENTER_LON
from app.utils.logger import logger
from app.utils.tensors import to_tensor


@dataclass
class GraphBundle:
    city: str
    node_ids: np.ndarray            # (N,) str
    lat: np.ndarray                 # (N,)
    lon: np.ndarray
    elevation_m: np.ndarray
    max_depth_m: np.ndarray
    edge_index: np.ndarray          # (2, E) int64
    data: Any                       # torch_geometric Data (x, edge_index, edge_attr)
    display_name: str
    center_lat: float
    center_lon: float
    data_source: str
    cache: dict = field(default_factory=dict)   # lazily built immutable artefacts

    @property
    def n_nodes(self) -> int:
        return int(len(self.node_ids))

    @property
    def n_edges(self) -> int:
        return int(self.edge_index.shape[1])


def _center_from(meta: dict, lat: np.ndarray, lon: np.ndarray) -> tuple[float, float]:
    c = meta.get("center")
    try:
        if isinstance(c, dict):
            return float(c.get("lat", c.get("center_lat"))), float(c.get("lon", c.get("center_lon")))
        if c is not None and len(c) == 2:
            return float(c[0]), float(c[1])
    except (TypeError, ValueError):
        pass
    if meta.get("center_lat") is not None and meta.get("center_lon") is not None:
        return float(meta["center_lat"]), float(meta["center_lon"])
    if len(lat):
        return float(np.mean(lat)), float(np.mean(lon))
    return MUMBAI_CENTER_LAT, MUMBAI_CENTER_LON


def build_bundle(city: str, loaded: Any) -> GraphBundle:
    """Normalise a graph_io payload (dict, or (arrays, meta) tuple) into a GraphBundle."""
    meta: dict = {}
    arrays = loaded
    if isinstance(loaded, tuple) and len(loaded) == 2:
        arrays, meta = loaded
    arrays = dict(arrays)
    meta = dict(meta or arrays.get("metadata") or arrays.get("meta") or {})

    lat = np.asarray(arrays["lat"], dtype=np.float64)
    lon = np.asarray(arrays["lon"], dtype=np.float64)
    n = len(lat)
    node_ids = np.asarray(arrays.get("node_ids", [f"N{i}" for i in range(n)])).astype(str)
    elev = np.asarray(arrays.get("elevation_m", np.zeros(n)), dtype=np.float64)
    maxd = np.asarray(arrays.get("max_depth_m", np.zeros(n)), dtype=np.float64)
    ei = np.asarray(arrays["edge_index"], dtype=np.int64)

    from torch_geometric.data import Data
    node_x = np.asarray(arrays["node_features"])
    edge_a = np.asarray(arrays["edge_attr"])
    if "node_feat_min" in arrays:   # graph_io stores stats; features on disk are raw SI
        from app.data.feature_engine import normalize_edge_attr, normalize_node_features
        node_x = normalize_node_features(arrays)
        edge_a = normalize_edge_attr(arrays)
    data = Data(
        x=to_tensor(node_x),
        edge_index=to_tensor(ei, torch.long),
        edge_attr=to_tensor(edge_a),
    )
    clat, clon = _center_from(meta, lat, lon)
    return GraphBundle(
        city=city, node_ids=node_ids, lat=lat, lon=lon,
        elevation_m=elev, max_depth_m=maxd, edge_index=ei, data=data,
        display_name=str(meta.get("display_name") or city.replace("_", " ").title()),
        center_lat=clat, center_lon=clon,
        data_source=str(meta.get("data_source") or "unknown"),
    )


def _graph_io_load(path: Path) -> Any:
    from app.data import graph_io
    return graph_io.load_graph(Path(path).with_suffix(""))   # takes the path stem


def load_all_graphs(graph_dir: Path = GRAPH_DIR) -> dict[str, GraphBundle]:
    """Load every <city>.npz found in graph_dir. Failures are logged, not fatal."""
    out: dict[str, GraphBundle] = {}
    for npz in sorted(Path(graph_dir).glob("*.npz")):
        city = npz.stem.lower()
        try:
            out[city] = build_bundle(city, _graph_io_load(npz))
            logger.info(f"City '{city}' loaded: {out[city].n_nodes} nodes, {out[city].n_edges} edges")
        except Exception as exc:  # noqa: BLE001 - startup must survive a bad file
            logger.error(f"Failed to load graph '{city}': {type(exc).__name__}: {exc}")
    return out
