"""Shared fixtures: tiny fake model + fake graph; nothing touches artifacts or the network."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from starlette.testclient import TestClient

import app.config as config
from app.api import history
from app.api.graph_store import build_bundle
from app.api.limiter import limiter
from app.api.routes import predict as predict_route
from app.api.routes import scenarios as scenario_route
from app.data import rainfall
from app.main import create_app


class FakeModel(nn.Module):
    """Deterministic stand-in obeying the model contract (no learned weights)."""

    def __init__(self, metrics=None):
        super().__init__()
        self.metrics = metrics
        self.calls = 0

    def forward(self, data, rain):
        self.calls += 1
        r = rain.mean(dim=0)                       # (N, 1) mm/hr
        thr = data.x[:, 1:2] * 20.0 + 10.0         # per-node threshold
        depth = torch.relu((r - thr) / 100.0)
        return {
            "hydraulic_head": data.x[:, :1] + r * 0.01,
            "flood_depth": depth,
            "flood_risk": torch.sigmoid((r - thr) / 20.0),
            "edge_flow": r[data.edge_index[0]] * 0.001,   # m3/s
        }


N_NODES = 6


def make_loaded_graph():
    n = N_NODES
    x = np.zeros((n, 8), dtype=np.float32)
    x[:, 0] = np.arange(n)
    x[:, 1] = np.linspace(0, 1, n)
    ei = np.array([[i for i in range(n - 1)], [i + 1 for i in range(n - 1)]], dtype=np.int64)
    return {
        "node_features": x,
        "edge_index": ei,
        "edge_attr": np.ones((n - 1, 3), dtype=np.float32),
        "node_ids": np.array([f"J{i}" for i in range(n)]),
        "lat": np.linspace(18.50, 18.55, n),
        "lon": np.linspace(73.80, 73.85, n),
        "elevation_m": np.linspace(10, 5, n),
        "max_depth_m": np.full(n, 2.0),
        "metadata": {"display_name": "Testville", "center_lat": 18.52, "center_lon": 73.82,
                     "data_source": "fixture", "n_nodes": n},
    }


@pytest.fixture(autouse=True)
def _clean_state():
    rainfall.reset_state()
    predict_route.predict_cache.clear()
    scenario_route.scenario_cache.clear()
    history.clear()
    limiter.reset()
    saved = (config.RATE_LIMIT_PREDICT, config.RATE_LIMIT_SCENARIOS, config.RATE_LIMIT_DEFAULT,
             predict_route.predict_cache.maxsize)
    yield
    (config.RATE_LIMIT_PREDICT, config.RATE_LIMIT_SCENARIOS, config.RATE_LIMIT_DEFAULT,
     predict_route.predict_cache.maxsize) = saved
    rainfall.reset_state()


@pytest.fixture
def fake_app():
    app = create_app(load_resources=False)
    app.state.model = FakeModel()
    app.state.graphs = {"testville": build_bundle("testville", make_loaded_graph())}
    return app


@pytest.fixture
def client(fake_app):
    with TestClient(fake_app, raise_server_exceptions=False) as c:
        yield c
