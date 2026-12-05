"""
City graph registry: turns what app.data.graph_io.load_graph returns
(npz arrays + json metadata, no pickle) into an immutable GraphBundle that is
built once at startup (tensors / PyG Data are NOT rebuilt per request).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.config import GRAPH_DIR
from app.models.tensor_compat import to_tensor
from app.utils.logger import logger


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


def build_bundle(city: str, graph: dict) -> GraphBundle:
    """Turn a validated graph_io.load_graph dict (arrays + "metadata") into a GraphBundle."""
    meta = graph["metadata"]
    lat = np.asarray(graph["lat"], dtype=np.float64)
    lon = np.asarray(graph["lon"], dtype=np.float64)
    node_ids = np.asarray(graph["node_ids"]).astype(str)
    elev = np.asarray(graph["elevation_m"], dtype=np.float64)
    maxd = np.asarray(graph["max_depth_m"], dtype=np.float64)
    ei = np.asarray(graph["edge_index"], dtype=np.int64)

    from torch_geometric.data import Data
    # Features are fed RAW (SI units), exactly as in training: the checkpoint owns its
    # standardisation (x_mean/x_std/x_log buffers) and uses raw elevation as the head invert.
    # Normalising here as well was the B-1 train/serve mismatch.  graph_io's min/max
    # statistics (node_feat_min/max) are intentionally ignored.
    node_x = np.asarray(graph["node_features"], dtype=np.float32)
    edge_a = np.asarray(graph["edge_attr"], dtype=np.float32)
    data = Data(
        x=to_tensor(node_x, torch.float32),
        edge_index=to_tensor(ei, torch.long),
        edge_attr=to_tensor(edge_a, torch.float32),
    )
    return GraphBundle(
        city=city, node_ids=node_ids, lat=lat, lon=lon,
        elevation_m=elev, max_depth_m=maxd, edge_index=ei, data=data,
        display_name=str(meta.get("display_name") or city.replace("_", " ").title()),
        center_lat=float(meta["center_lat"]), center_lon=float(meta["center_lon"]),
        data_source=str(meta.get("data_source") or "unknown"),
    )


def load_all_graphs(graph_dir: Path = GRAPH_DIR) -> dict[str, GraphBundle]:
    """Load every <city>.npz found in graph_dir. Failures are logged, not fatal."""
    from app.data.graph_io import load_graph

    out: dict[str, GraphBundle] = {}
    for npz in sorted(Path(graph_dir).glob("*.npz")):
        city = npz.stem.lower()
        try:
            out[city] = build_bundle(city, load_graph(npz.with_suffix("")))
            logger.info(f"City '{city}' loaded: {out[city].n_nodes} nodes, {out[city].n_edges} edges")
        except Exception as exc:  # noqa: BLE001 - startup must survive a bad file
            logger.error(f"Failed to load graph '{city}': {type(exc).__name__}: {exc}")
    return out
