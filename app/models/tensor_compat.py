"""
numpy <-> torch conversion helpers.

Some environments ship a torch build compiled against NumPy 1.x next to NumPy 2.x,
in which case ``torch.from_numpy`` / ``Tensor.numpy`` raise "Numpy is not available".
These helpers use the fast path when it works and otherwise fall back to
byte-buffer copies that do not need torch's NumPy bridge.
"""

from __future__ import annotations

import numpy as np
import torch

_NP2T = {
    np.dtype("float32"): torch.float32,
    np.dtype("float64"): torch.float64,
    np.dtype("int64"): torch.int64,
    np.dtype("int32"): torch.int32,
    np.dtype("bool"): torch.bool,
    np.dtype("uint8"): torch.uint8,
}


def to_tensor(a: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
    a = np.ascontiguousarray(a)
    try:
        t = torch.from_numpy(a.copy())
    except Exception:  # NumPy bridge unavailable
        if a.size == 0:
            t = torch.zeros(a.shape, dtype=_NP2T[a.dtype])
        else:
            t = torch.frombuffer(bytearray(a.tobytes()), dtype=_NP2T[a.dtype]).reshape(a.shape)
    return t if dtype is None else t.to(dtype)


def to_numpy(t: torch.Tensor) -> np.ndarray:
    t = t.detach().cpu().contiguous()
    try:
        return t.numpy()
    except Exception:
        if t.numel() == 0:
            return np.zeros(tuple(t.shape), dtype=np.float32)
        dt = {v: k for k, v in _NP2T.items()}[t.dtype]
        buf = bytes(t.reshape(-1).untyped_storage())[: t.numel() * t.element_size()]
        return np.frombuffer(buf, dtype=dt).reshape(tuple(t.shape)).copy()
