"""
In-memory caching utilities for FloodSense.

TTLCache is a thread-safe, size-bounded LRU with per-entry expiry. It never
copies or mutates stored values: callers must store immutable objects.
(The former pickle-based disk cache was removed; nothing used it.)
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Hashable

import numpy as np


class TTLCache:
    def __init__(self, maxsize: int, ttl_seconds: float,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = maxsize
        self.ttl = ttl_seconds
        self._clock = clock
        self._data: "OrderedDict[Hashable, tuple[float, Any]]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Hashable, default: Any = None) -> Any:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return default
            stamp, value = item
            if self._clock() - stamp >= self.ttl:
                del self._data[key]
                return default
            self._data.move_to_end(key)
            return value

    def set(self, key: Hashable, value: Any) -> None:
        with self._lock:
            self._data[key] = (self._clock(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


def array_digest(arr: Any, decimals: int = 3) -> str:
    """Stable short hash of a numeric array (rounded so float noise is ignored)."""
    a = np.round(np.asarray(arr, dtype=np.float64), decimals)
    a = a + 0.0  # normalise -0.0
    return hashlib.sha1(a.tobytes()).hexdigest()[:16]


__all__ = ["TTLCache", "array_digest"]
