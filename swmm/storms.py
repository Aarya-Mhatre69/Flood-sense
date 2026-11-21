"""Design-storm hyetograph generators (mm/hr at a fixed step)."""
from __future__ import annotations

import numpy as np

STEP_MIN = 5


def _norm(shape: np.ndarray, depth_mm: float, step_min: int) -> np.ndarray:
    shape = np.maximum(shape, 0)
    mm = shape / shape.sum() * depth_mm          # mm per step
    return mm * 60.0 / step_min                  # mm/hr


def chicago(dur_h, depth_mm, r, step_min=STEP_MIN, b=8.0, c=0.75):
    """Keifer-Chu Chicago storm with advance coefficient r, i = a/(td^c + b)."""
    n = int(round(dur_h * 60 / step_min))
    td = dur_h * 60
    t = (np.arange(n) + 0.5) * step_min
    tp = r * td
    tb = np.where(t <= tp, (tp - t) / r, (t - tp) / (1 - r))
    i = ((1 - c) * tb + b) / (tb + b) ** (1 + c)
    return _norm(i, depth_mm, step_min)


def block(dur_h, depth_mm, step_min=STEP_MIN):
    n = int(round(dur_h * 60 / step_min))
    return _norm(np.ones(n), depth_mm, step_min)


def triangular(dur_h, depth_mm, peak_pos, step_min=STEP_MIN):
    n = int(round(dur_h * 60 / step_min))
    x = (np.arange(n) + 0.5) / n
    sh = np.where(x <= peak_pos, x / peak_pos, (1 - x) / (1 - peak_pos))
    return _norm(sh + 0.02, depth_mm, step_min)


def multipeak(dur_h, depth_mm, rng, step_min=STEP_MIN):
    n = int(round(dur_h * 60 / step_min))
    x = np.linspace(0, 1, n)
    sh = np.full(n, 0.03)
    for _ in range(int(rng.integers(2, 5))):
        sh += rng.uniform(0.3, 1.0) * np.exp(
            -0.5 * ((x - rng.uniform(0.05, 0.95)) / rng.uniform(0.03, 0.12)) ** 2)
    return _norm(sh, depth_mm, step_min)


def sample_storm(rng, T, step_min=STEP_MIN, max_peak=200.0):
    """Random storm padded/truncated to T steps. Returns (rain[T] mm/hr, meta)."""
    kind = str(rng.choice(["chicago", "block", "triangular", "multipeak"], p=[0.3, 0.1, 0.2, 0.4]))
    dur = float(rng.uniform(1.0, 6.0))
    depth = float(np.exp(rng.uniform(np.log(12.0), np.log(260.0))))
    if kind == "chicago":
        h = chicago(dur, depth, rng.uniform(0.25, 0.6))
    elif kind == "block":
        h = block(dur, depth)
    elif kind == "triangular":
        h = triangular(dur, depth, rng.uniform(0.2, 0.7))
    else:
        h = multipeak(dur, depth, rng)
    h = np.minimum(h, max_peak)                  # cap peak, keep shape (total depth falls)
    out = np.zeros(T)
    m = min(T, len(h))
    out[:m] = h[:m]
    return out, dict(kind=kind, duration_h=dur, total_mm=float(out.sum() * step_min / 60.0),
                     peak_mm_hr=float(out.max()))
