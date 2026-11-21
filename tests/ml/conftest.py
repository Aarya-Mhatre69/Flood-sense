"""Tiny hand-made SWMM-shaped fixture.  Used ONLY to test mechanics (shapes, gradients,
IO, determinism) - never to make any accuracy claim."""

from pathlib import Path

import numpy as np
import pytest

N, E, T, S = 6, 6, 10, 12
EDGES = np.array([[0, 1, 2, 3, 1, 4], [1, 2, 3, 5, 4, 3]], dtype=np.int64)  # 0->1->2->3->5, 1->4->3


def make_net(root: Path, name: str = "tiny") -> Path:
    rng = np.random.RandomState(0)
    elev = np.array([10, 9, 8, 7, 8.5, 6], dtype=np.float32)
    max_depth = np.full(N, 2.0, dtype=np.float32)
    area = rng.uniform(5, 500, N).astype(np.float32)
    feats = np.stack([elev, max_depth, area, rng.rand(N), rng.rand(N), rng.rand(N),
                      rng.rand(N), rng.rand(N)], 1).astype(np.float32)
    ea = np.stack([rng.uniform(10, 100, E), rng.uniform(0.01, 0.02, E),
                   rng.uniform(0.1, 1, E)], 1).astype(np.float32)
    rain = (rng.rand(S, T) * np.linspace(5, 120, S)[:, None]).astype(np.float32)
    cum = np.cumsum(rain, 1)
    sus = np.linspace(0.2, 1.0, N).astype(np.float32)
    depth = np.clip(cum[:, :, None] * sus * 0.004, 0, 2.0).astype(np.float32)
    head = elev + depth
    fd = np.clip(cum[:, :, None] * sus * 0.004 - 1.0, 0, None).astype(np.float32)
    flow = (rain[:, :, None] * rng.uniform(0.001, 0.003, E) / 3.6).astype(np.float32)
    split = np.array([0] * 8 + [1] * 2 + [2] * 2)
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "graph.npz", node_features=feats, edge_index=EDGES, edge_attr=ea,
             node_ids=np.array([f"n{i}" for i in range(N)]), lat=np.zeros(N), lon=np.zeros(N),
             elevation_m=elev, max_depth_m=max_depth)
    np.savez(d / "events.npz", rain=rain, head=head, flow=flow, flood_depth=fd, split=split,
             swmm_wall_s=np.ones(S), extrap=np.array([False] * 11 + [True]))
    return d


@pytest.fixture(scope="session")
def tiny_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("swmm")
    make_net(root)
    return root


@pytest.fixture(scope="session")
def tiny_net(tiny_root):
    from training.dataset import load_swmm
    return load_swmm("tiny", root=tiny_root)
