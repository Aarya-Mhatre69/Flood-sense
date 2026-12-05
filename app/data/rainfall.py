"""
Rainfall ingestion module for FloodSense.

Fetches live precipitation data from Open-Meteo (free, no key).

Public API
----------
async fetch_live_rainfall(lat, lon, hours_back) -> pd.Series (UTC index, mm/hr)
select_rain_sequence(series, now, seq_len)      -> (np.ndarray[seq_len], Timestamp)
async get_live_rain_sequence(lat, lon, seq_len) -> same, fetched live

Live fetching is async (httpx), bounded by a timeout, a circuit breaker and a
negative cache. It NEVER substitutes zeros: failures raise RainfallUnavailable.
"""

from __future__ import annotations

import asyncio
import collections
import math
import time
from datetime import datetime, timezone
from typing import Optional

import httpx
import numpy as np
import pandas as pd

from app.config import (
    MODEL_SEQ_LEN,
    OPEN_METEO_BASE_URL,
    RAINFALL_BREAKER_COOLDOWN_S,
    RAINFALL_BREAKER_THRESHOLD,
    RAINFALL_CACHE_MAXSIZE,
    RAINFALL_CACHE_TTL_SECONDS,
    RAINFALL_GRID_DEG,
    RAINFALL_HTTP_TIMEOUT_S,
    RAINFALL_NEGATIVE_CACHE_S,
    RAINFALL_UPSTREAM_PER_MIN,
)
from app.utils.cache import TTLCache
from app.utils.logger import logger

# ── Exceptions ─────────────────────────────────────────────────────────────────

class RainfallUnavailable(RuntimeError):
    """Live rainfall could not be obtained (outage, breaker open, stale/incomplete data)."""


class RainfallThrottled(RainfallUnavailable):
    """Our own upstream budget is exhausted (not a provider failure; breaker untouched)."""


# ── Live rainfall (async, resilient) ───────────────────────────────────────────

MAX_STALENESS = pd.Timedelta(minutes=90)

_live_cache = TTLCache(maxsize=RAINFALL_CACHE_MAXSIZE, ttl_seconds=RAINFALL_CACHE_TTL_SECONDS)
# Last-good series, kept past the fresh TTL so an outage can still be served while the
# data is within MAX_STALENESS of "now" (select_rain_sequence enforces that).
_stale_cache = TTLCache(maxsize=RAINFALL_CACHE_MAXSIZE, ttl_seconds=3 * 3600)
_negative_cache = TTLCache(maxsize=RAINFALL_CACHE_MAXSIZE, ttl_seconds=RAINFALL_NEGATIVE_CACHE_S)

# Single-flight: one upstream request per key at a time.
_key_locks: dict = {}
# Global upstream budget (sliding 60 s window). Protects the free-tier quota and the
# shared breaker from a spread of distinct keys.
_upstream_times: "collections.deque[float]" = collections.deque()


def snap_coord(x: float) -> float:
    """Snap a coordinate to the cache grid (bounds the number of distinct upstream keys)."""
    return round(round(float(x) / RAINFALL_GRID_DEG) * RAINFALL_GRID_DEG, 4)


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * math.asin(min(1.0, math.sqrt(a)))


def _budget_ok() -> bool:
    now = time.monotonic()
    while _upstream_times and now - _upstream_times[0] > 60.0:
        _upstream_times.popleft()
    if len(_upstream_times) >= RAINFALL_UPSTREAM_PER_MIN:
        return False
    _upstream_times.append(now)
    return True


class _Breaker:
    """Consecutive-failure circuit breaker (process-wide, single provider)."""

    def __init__(self) -> None:
        self.failures = 0
        self.opened_at: Optional[float] = None
        self.last_ok_at: Optional[float] = None

    def is_open(self) -> bool:
        if self.opened_at is None:
            return False
        return time.monotonic() - self.opened_at < RAINFALL_BREAKER_COOLDOWN_S

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None
        self.last_ok_at = time.monotonic()

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= RAINFALL_BREAKER_THRESHOLD:
            self.opened_at = time.monotonic()

    def status(self) -> str:
        """ok | degraded | unavailable | unknown. Never performs I/O."""
        if self.is_open():
            return "unavailable"
        if self.failures > 0:
            return "degraded" if self.last_ok_at is not None else "unavailable"
        return "ok" if self.last_ok_at is not None else "unknown"


_breaker = _Breaker()


def rainfall_status() -> str:
    return _breaker.status()


def reset_state() -> None:
    """Clear caches and breaker (tests / admin)."""
    global _breaker
    _live_cache.clear()
    _stale_cache.clear()
    _negative_cache.clear()
    _key_locks.clear()
    _upstream_times.clear()
    _breaker = _Breaker()


def _make_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=RAINFALL_HTTP_TIMEOUT_S)


def _payload_to_series(data: dict) -> pd.Series:
    """Open-Meteo hourly JSON (requested with timezone=UTC) -> precipitation Series, UTC index."""
    hourly = (data or {}).get("hourly") or {}
    times = hourly.get("time")
    precip = hourly.get("precipitation")
    if not times or precip is None or len(times) != len(precip):
        raise RainfallUnavailable("Malformed Open-Meteo payload.")
    idx = pd.to_datetime(times, utc=True)
    vals = pd.to_numeric(pd.Series(precip), errors="coerce").to_numpy(dtype=np.float64)
    return pd.Series(vals, index=idx).sort_index()


def select_rain_sequence(
    series: pd.Series,
    now: Optional[datetime] = None,
    seq_len: int = MODEL_SEQ_LEN,
) -> tuple[np.ndarray, pd.Timestamp]:
    """
    Pick the row nearest `now` (UTC) and return the `seq_len` hourly values ending
    at it (oldest first) plus that row's timestamp. Forecast rows after the
    nearest row are ignored. Raises RainfallUnavailable on missing/NaN/stale data.
    """
    if series is None or len(series) == 0:
        raise RainfallUnavailable("Empty rainfall series.")
    now_ts = pd.Timestamp(now if now is not None else datetime.now(timezone.utc))
    now_ts = now_ts.tz_localize("UTC") if now_ts.tzinfo is None else now_ts.tz_convert("UTC")
    idx = series.index
    pos = int(np.argmin(np.abs((idx - now_ts).to_numpy())))
    if abs(idx[pos] - now_ts) > MAX_STALENESS:
        raise RainfallUnavailable("No rainfall row close to the current time.")
    if pos + 1 < seq_len:
        raise RainfallUnavailable(f"Need {seq_len} hours of history, have {pos + 1}.")
    window = series.iloc[pos - seq_len + 1: pos + 1].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(window)):
        raise RainfallUnavailable("Missing values in the rainfall window.")
    return np.clip(window, 0.0, None).astype(np.float32), idx[pos]


async def fetch_live_rainfall(lat: float, lon: float, hours_back: int = 24) -> pd.Series:
    """
    Hourly precipitation (mm/hr, UTC index) covering the past `hours_back` hours
    (rounded up to whole days) through the end of today.

    Coordinates are snapped to a grid (bounded key space), concurrent misses for one key
    share a single upstream request, and a global per-minute budget caps upstream calls.
    During an outage the last good series is served (callers still enforce staleness).
    Raises RainfallUnavailable on any failure.
    """
    key = (snap_coord(lat), snap_coord(lon), int(hours_back))
    cached = _live_cache.get(key)
    if cached is not None:
        return cached
    lock = _key_locks.setdefault(key, asyncio.Lock())
    try:
        async with lock:
            cached = _live_cache.get(key)        # another waiter may have filled it
            if cached is not None:
                return cached
            return await _fetch_upstream(key, hours_back)
    finally:
        if not lock.locked():
            _key_locks.pop(key, None)


async def _fetch_upstream(key: tuple, hours_back: int) -> pd.Series:
    stale = _stale_cache.get(key)
    if _negative_cache.get(key) is not None:
        if stale is not None:
            return stale
        raise RainfallUnavailable("Rainfall provider recently failed (negative cache).")
    if _breaker.is_open():
        if stale is not None:
            return stale
        raise RainfallUnavailable("Rainfall provider circuit breaker is open.")

    params = {
        "latitude":      key[0],
        "longitude":     key[1],
        "hourly":        "precipitation",
        "past_days":     max(1, min(92, math.ceil(hours_back / 24))),
        "forecast_days": 1,
        "timezone":      "UTC",
    }
    last_exc: Optional[Exception] = None
    try:
        async with _make_client() as client:
            for attempt in (1, 2):
                if not _budget_ok():
                    # Our own throttle, not a provider failure: do not trip the breaker.
                    if stale is not None:
                        return stale
                    raise RainfallThrottled("Upstream rainfall budget exhausted; retry shortly.")
                try:
                    resp = await client.get(OPEN_METEO_BASE_URL, params=params)
                    resp.raise_for_status()
                    series = _payload_to_series(resp.json())
                    _breaker.record_success()
                    _live_cache.set(key, series)
                    _stale_cache.set(key, series)
                    return series
                except RainfallUnavailable:
                    raise
                except Exception as exc:  # network / HTTP status / JSON
                    last_exc = exc
                    if attempt == 1:
                        await asyncio.sleep(0.2)
    except RainfallThrottled:
        raise
    except RainfallUnavailable as exc:
        last_exc = exc
    _breaker.record_failure()
    _negative_cache.set(key, True)
    logger.warning(f"Open-Meteo fetch failed: {type(last_exc).__name__}")
    if stale is not None:
        return stale
    raise RainfallUnavailable("Rainfall provider unavailable.") from last_exc


async def get_live_rain_sequence(
    lat: float,
    lon: float,
    seq_len: int = MODEL_SEQ_LEN,
    now: Optional[datetime] = None,
) -> tuple[np.ndarray, pd.Timestamp]:
    """(seq_len,) real hourly mm/hr ending at the hour nearest now, and that hour."""
    series = await fetch_live_rainfall(lat, lon, hours_back=max(24, seq_len))
    return select_rain_sequence(series, now, seq_len)
