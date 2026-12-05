"""
Per-city metadata that GraphBundle does not carry (read from the <city>.json sidecar once).

coords_are_local   node lat/lon are an arbitrary local frame, not a real place
synthetic          network is generated, not surveyed
rainfall_location  (lat, lon) where live weather is fetched: the sidecar's "rainfall_location"
                   (a real place whose weather is meaningful for this network), else the
                   graph centre for real-coordinate networks, else None (local frame:
                   live rainfall is not applicable)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import app.config as config


@dataclass(frozen=True)
class CityMeta:
    coords_are_local: bool = False
    synthetic: bool = False
    rainfall_location: Optional[tuple[float, float]] = None


@lru_cache(maxsize=64)
def _read_sidecar(graph_dir: str, city: str) -> dict:
    p = Path(graph_dir) / f"{city}.json"
    try:
        with open(p, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _loc(v: Any) -> Optional[tuple[float, float]]:
    try:
        if isinstance(v, dict):
            la, lo = float(v["lat"]), float(v["lon"])
        else:
            la, lo = float(v[0]), float(v[1])
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    if -90 <= la <= 90 and -180 <= lo <= 180:
        return la, lo
    return None


def get_city_meta(bundle) -> CityMeta:
    side = _read_sidecar(str(config.GRAPH_DIR), bundle.city)
    local = bool(side.get("coords_are_local", False))
    synth = bool(side.get("synthetic", False)) or bundle.data_source == "synthetic"
    rloc = _loc(side.get("rainfall_location"))
    # A local-frame network only gets live weather if it documents a rainfall location.
    if rloc is None and not local:
        rloc = (bundle.center_lat, bundle.center_lon)
    return CityMeta(coords_are_local=local, synthetic=synth, rainfall_location=rloc)
