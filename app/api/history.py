"""
Bounded in-memory prediction history (summary rows only, never node payloads).

Process-local and ephemeral: it is lost on restart and not shared between workers.
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque

from app.config import HISTORY_MAXLEN

_lock = threading.Lock()
_rows: dict[str, deque] = defaultdict(lambda: deque(maxlen=HISTORY_MAXLEN))


def record(city: str, *, requested_at: str, rainfall_mm_hr: float, flooded_nodes: int,
           critical_nodes: int, max_flood_risk: float, data_source: str) -> None:
    with _lock:
        _rows[city].append({
            "requested_at": requested_at, "rainfall_mm_hr": rainfall_mm_hr,
            "flooded_nodes": flooded_nodes, "critical_nodes": critical_nodes,
            "max_flood_risk": max_flood_risk, "data_source": data_source,
        })


def get(city: str, limit: int = 100) -> list[dict]:
    with _lock:
        return list(_rows.get(city, ()))[-limit:]


def clear() -> None:
    with _lock:
        _rows.clear()
