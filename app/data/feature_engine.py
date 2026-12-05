"""
Feature assembly and statistics for FloodSense.

Single source of truth for feature order.  Graph files store RAW (SI) features
plus per-feature statistics (mean/std/min/max) computed once at build time over
that city's nodes/edges.  The served checkpoint owns its own standardisation and
is fed the raw features (see app/api/graph_store.py); no fitted-scaler pickle exists.

(The previous sklearn MinMaxScaler + pickle path, percentile clipping that
re-fit on every call, and `engineer_node_features` were removed: they were
unused by the builder and, if used, would have normalised inference batches
with different statistics than training.)
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

NODE_FEATURE_NAMES: tuple[str, ...] = (
    "elevation_m", "max_depth_m", "area_m2", "in_degree",
    "out_degree", "betweenness", "flood_prone", "degree",
)
EDGE_FEATURE_NAMES: tuple[str, ...] = ("length_m", "roughness", "capacity_proxy")

_STD_FLOOR = 1e-6


def compute_stats(arr: np.ndarray) -> dict[str, np.ndarray]:
    """Per-column mean/std/min/max (float32). std is floored so division is safe."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] == 0:
        raise ValueError(f"expected non-empty (n, f) array, got shape {a.shape}")
    return {
        "mean": a.mean(axis=0).astype(np.float32),
        "std": np.maximum(a.std(axis=0), _STD_FLOOR).astype(np.float32),
        "min": a.min(axis=0).astype(np.float32),
        "max": a.max(axis=0).astype(np.float32),
    }


def assemble_node_features(columns: Mapping[str, np.ndarray]) -> np.ndarray:
    """Stack raw per-node columns in NODE_FEATURE_NAMES order -> (N, F) float32.
    Missing columns are an error (no silent zero-fill)."""
    missing = [n for n in NODE_FEATURE_NAMES if n not in columns]
    if missing:
        raise KeyError(f"missing node feature columns: {missing}")
    return np.stack([np.asarray(columns[n], dtype=np.float32) for n in NODE_FEATURE_NAMES], axis=1)


def assemble_edge_features(columns: Mapping[str, np.ndarray]) -> np.ndarray:
    missing = [n for n in EDGE_FEATURE_NAMES if n not in columns]
    if missing:
        raise KeyError(f"missing edge feature columns: {missing}")
    return np.stack([np.asarray(columns[n], dtype=np.float32) for n in EDGE_FEATURE_NAMES], axis=1)
