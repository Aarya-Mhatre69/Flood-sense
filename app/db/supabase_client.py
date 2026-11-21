"""
Supabase integration for FloodSense (optional; the API works without it).

Security model
--------------
* Reads use the ANON key (RLS: anon is read-only, see db/migrations/002).
* Writes use the SERVICE ROLE key (SUPABASE_SERVICE_ROLE_KEY), which exists
  only on the backend / ingest machine and is never sent to a browser.
  If it is not set, writes are skipped (logged), never attempted with anon.

Kept deliberately small.  Removed as dead code (nothing called them):
get_prediction_history, detect_and_log_flood_event, get_all_cities.
log_prediction stores a bounded SUMMARY row, never the per-node payload.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Optional

from dotenv import load_dotenv

from app.utils.logger import logger

load_dotenv()

try:
    from supabase import create_client
    _SUPABASE_AVAILABLE = True
except ImportError:
    create_client = None
    _SUPABASE_AVAILABLE = False

MAX_PAYLOAD_BYTES = 8 * 1024   # matches the CHECK in migration 002 (16 KB) with margin
DATA_SOURCES = ("swmm", "osm", "synthetic")

_clients: dict[str, Any] = {}


def _make(role: str) -> Optional[Any]:
    if role in _clients:
        return _clients[role]
    if not _SUPABASE_AVAILABLE:
        logger.warning("supabase-py not installed.")
        return None
    url = os.getenv("SUPABASE_URL", "")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY" if role == "write" else "SUPABASE_ANON_KEY", "")
    if not url or not key:
        logger.warning(
            "SUPABASE_URL or "
            + ("SUPABASE_SERVICE_ROLE_KEY" if role == "write" else "SUPABASE_ANON_KEY")
            + " not set; Supabase " + role + "s disabled."
        )
        return None
    try:
        _clients[role] = create_client(url, key)
        return _clients[role]
    except Exception as exc:  # noqa: BLE001
        logger.error(f"Supabase {role} client creation failed: {exc}")
        return None


def get_client() -> Optional[Any]:
    """Read-only (anon) client. Kept under the old name for existing callers."""
    return _make("read")


def get_write_client() -> Optional[Any]:
    """Service-role client for backend writes."""
    return _make("write")


def _finite(x: Any, lo: float, hi: float) -> Optional[float]:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and lo <= f <= hi else None


def register_city(*, name: str, display_name: str, center_lat: float, center_lon: float,
                  node_count: int, edge_count: int, data_source: str,
                  graph_storage_path: Optional[str] = None) -> bool:
    """Upsert a city summary row (no graph data). Returns True on success."""
    if data_source not in DATA_SOURCES:
        logger.error(f"register_city: data_source {data_source!r} not in {DATA_SOURCES}")
        return False
    client = get_write_client()
    if client is None:
        return False
    row = {
        "name": name[:64], "display_name": display_name[:128],
        "center_lat": _finite(center_lat, -90, 90), "center_lon": _finite(center_lon, -180, 180),
        "node_count": int(node_count), "edge_count": int(edge_count),
        "data_source": data_source, "graph_storage_path": graph_storage_path,
    }
    try:
        client.table("cities").upsert(row, on_conflict="name").execute()
        logger.info(f"City '{name}' registered in Supabase.")
        return True
    except Exception as exc:  # noqa: BLE001
        logger.error(f"register_city failed (non-fatal): {exc}")
        return False


def log_prediction(city_name: str, summary: dict, payload: Optional[dict] = None) -> bool:
    """
    Insert one bounded prediction summary row. Blocking call: invoke from a
    background task (e.g. FastAPI BackgroundTasks), not the request path.
    `summary` keys: rainfall_mm_hr, data_source, flooded_nodes, critical_nodes,
    max_flood_risk, inference_time_ms, node_count.  `payload` is stored only if
    its JSON is <= MAX_PAYLOAD_BYTES; otherwise it is dropped (summary kept).
    """
    client = get_write_client()
    if client is None:
        return False
    try:
        city = client.table("cities").select("id").eq("name", city_name).limit(1).execute()
        if not city.data:
            return False
        row = {
            "city_id": city.data[0]["id"],
            "rainfall_mm_hr": _finite(summary.get("rainfall_mm_hr"), 0, 2000),
            "data_source": str(summary.get("data_source", ""))[:32] or None,
            "flooded_nodes": max(int(summary.get("flooded_nodes", 0)), 0),
            "critical_nodes": max(int(summary.get("critical_nodes", 0)), 0),
            "max_flood_risk": _finite(summary.get("max_flood_risk"), 0, 1),
            "inference_time_ms": _finite(summary.get("inference_time_ms"), 0, 3_600_000),
            "node_count": max(int(summary.get("node_count", 0)), 0),
            "payload": None,
        }
        if payload is not None:
            blob = json.dumps(payload, separators=(",", ":"), default=str)
            if len(blob.encode("utf-8")) <= MAX_PAYLOAD_BYTES:
                row["payload"] = json.loads(blob)
            else:
                logger.debug("log_prediction: payload too large, storing summary only")
        client.table("predictions").insert(row).execute()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.error(f"log_prediction failed (non-fatal): {exc}")
        return False
