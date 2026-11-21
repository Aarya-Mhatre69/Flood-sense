"""numpy <-> torch conversion that survives a broken bridge.

Some environments pair torch 2.3 with numpy 2.x; there torch.from_numpy /
Tensor.numpy raise "Numpy is not available". Fall back to plain Python lists
(slower, but correct) so the API keeps working. requirements.txt pins numpy 1.26.
"""

from __future__ import annotations

import numpy as np
import torch


def to_tensor(arr, dtype=torch.float32) -> torch.Tensor:
    a = np.ascontiguousarray(arr)
    try:
        return torch.from_numpy(a).to(dtype)
    except RuntimeError:
        return torch.tensor(a.tolist(), dtype=dtype)


def to_numpy(t: torch.Tensor, dtype=np.float64) -> np.ndarray:
    t = t.detach().cpu()
    try:
        return t.numpy().astype(dtype)
    except RuntimeError:
        return np.asarray(t.tolist(), dtype=dtype)
