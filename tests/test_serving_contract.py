"""
Serving contract: what the API feeds the model must equal what training / evaluate.py fed it.

Covers B-1 (raw features, parity with the evaluation path), B-2 (rain-response sanity through the
API), B-3 (hourly -> 20-minute resampling), B-4 (static-encoding cache is exact).
Artifact tests skip when data/graph/model_weights.pt or data/swmm/synthnet is absent.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import app.config as config
from app.api.graph_store import build_bundle, load_all_graphs
from app.api.inference import (
    _batched_data,
    check_compat,
    model_status,
    rain_response,
    rain_response_ok,
    run_model,
    run_model_native,
    to_model_steps,
)

ROOT = config.ROOT
CKPT = config.MODEL_PATH
SWMM = ROOT / "data" / "swmm" / "synthnet" / "events.npz"
GRAPH = config.GRAPH_DIR / "synthnet.npz"
needs_artifacts = pytest.mark.skipif(
    not (CKPT.exists() and SWMM.exists() and GRAPH.exists()),
    reason="needs data/graph/{model_weights.pt,synthnet.npz} and data/swmm/synthnet")


# -- B-3: time axis (no artifacts) ---------------------------------------------

def test_hourly_to_20min_steps():
    out = to_model_steps(np.array([1, 2, 3], np.float32), 20, 9)
    assert out.tolist() == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    # last seq_len steps are kept; hourly volume is preserved (mean intensity per hour unchanged)
    h = np.arange(1, 13, dtype=np.float32)
    s = to_model_steps(h, 20, 24)
    assert s.shape == (24,) and s.tolist() == np.repeat(h[-8:], 3).tolist()
    # short window is left-padded with dry steps
    p = to_model_steps(np.array([5.0], np.float32), 20, 6)
    assert p.tolist() == [0, 0, 0, 5, 5, 5]
    # batch form + constant rain stays constant
    b = to_model_steps(np.full((2, 12), 7.0, np.float32), 20, 24)
    assert b.shape == (2, 24) and np.all(b == 7.0)
    with pytest.raises(ValueError):
        to_model_steps(h, 0, 24)


# -- B-1: features are fed raw (no artifacts) ----------------------------------

def test_bundle_does_not_normalise_features():
    from tests.conftest import make_loaded_graph
    g = make_loaded_graph()
    g["node_feat_min"] = np.zeros(8, np.float32)       # graph_io always ships these stats
    g["node_feat_max"] = np.full(8, 10.0, np.float32)
    g["edge_feat_min"] = np.zeros(3, np.float32)
    g["edge_feat_max"] = np.full(3, 10.0, np.float32)
    b = build_bundle("t", g)
    assert np.allclose(b.data.x.numpy(), g["node_features"])      # raw, not min-max scaled
    assert np.allclose(b.data.edge_attr.numpy(), g["edge_attr"])


# -- real artifacts ------------------------------------------------------------

@pytest.fixture(scope="module")
def real():
    from app.models.gnn import load_model
    from training.dataset import load_swmm
    model = load_model(str(CKPT))
    bundle = load_all_graphs(config.GRAPH_DIR)["synthnet"]
    net = load_swmm("synthnet", stride=4)
    return model, bundle, net


@needs_artifacts
def test_bundle_features_equal_training_features(real):
    _, bundle, net = real
    assert np.array_equal(bundle.data.x.numpy(), net.x)
    assert np.array_equal(bundle.data.edge_attr.numpy(), net.edge_attr)
    assert np.array_equal(bundle.data.edge_index.numpy(), net.edge_index)


@needs_artifacts
def test_served_output_matches_evaluation_path(real):
    """Served graph (API path) vs training batcher (evaluate.py path), same events, all steps."""
    from training.dataset import GraphBatcher
    model, bundle, net = real
    ev = net.idx(2)[:3]
    data_t, rain_t, _, _, _ = GraphBatcher(net).batch(ev)
    data_s = _batched_data(bundle, len(ev))
    model.eval()
    with torch.inference_mode():
        a, b = model.run(data_t, rain_t), model.run(data_s, rain_t)
    for k in ("hydraulic_head", "flood_risk", "flood_depth", "edge_flow"):
        assert torch.allclose(a[k], b[k], atol=1e-4), k
    # public API path (native steps) == last step of the evaluation path
    res = run_model_native(model, bundle, net.rain[ev])
    last = a["hydraulic_head"][-1].numpy().reshape(len(ev), net.N)
    assert np.abs(res["head_m"] - last).max() < 1e-3
    # head is a water surface above the invert (the B-1 symptom was head 7 m below it)
    assert (res["head_m"] - bundle.elevation_m[None, :]).min() > -1e-3


@needs_artifacts
def test_served_head_rmse_reproduces_checkpoint_metrics(real):
    """For the shipped node-MLP checkpoint: head RMSE on all test events, computed through the
    served graph, equals the number evaluate.py stored in the checkpoint."""
    from training.dataset import GraphBatcher
    model, bundle, net = real
    if getattr(model, "arch", "gnn") != "node_mlp" or not model.metrics:
        pytest.skip("only the node-MLP checkpoint is cheap enough to score on every test event")
    ev = net.idx(2)
    data_s = _batched_data(bundle, len(ev))
    _, rain, _, _, _ = GraphBatcher(net).batch(ev)
    with torch.inference_mode():
        head = model.run(data_s, rain)["hydraulic_head"].numpy().reshape(rain.size(0), len(ev), net.N)
    rmse = float(np.sqrt(np.mean((head.transpose(1, 0, 2) - net.head[ev]) ** 2)))
    assert rmse == pytest.approx(model.metrics["test"]["all"]["head_rmse_m"], abs=2e-3)


@needs_artifacts
def test_static_cache_is_exact(real):
    model, bundle, _ = real
    seq = np.full((1, 12), 40.0, np.float32)
    bundle.cache.clear()
    cold = run_model(model, bundle, seq)       # builds the cache
    warm = run_model(model, bundle, seq)       # reuses it
    for k in cold:
        assert np.array_equal(cold[k], warm[k])


@needs_artifacts
def test_checkpoint_graph_compatible(real):
    model, bundle, _ = real
    check_compat(model, bundle)


# -- B-2: rain response through the API ----------------------------------------

@needs_artifacts
def test_api_rain_response_is_monotone_and_dry_is_dry(real):
    from starlette.testclient import TestClient

    from app.api import history
    from app.api.limiter import limiter
    from app.main import create_app
    limiter.reset()
    history.clear()
    levels = [0.0, 10.0, 25.0, 50.0, 100.0, 200.0]
    with TestClient(create_app()) as c:
        rows = []
        for mm in levels:
            r = c.post("/api/v1/predict", json={"city_name": "synthnet", "rainfall_mm_per_hour": mm,
                                                "use_live_data": False})
            assert r.status_code == 200, r.text
            j = r.json()
            rows.append((j["summary"]["flooded_nodes"],
                         float(np.mean([n["flood_risk"] for n in j["nodes"]])),
                         j["model_status"]))
    flooded, mean_risk, status = zip(*rows)
    n = 257
    assert flooded[0] <= 0.01 * n, f"{flooded[0]}/{n} nodes flooded at 0 mm/hr"
    assert all(b >= a - 1e-3 for a, b in zip(mean_risk, mean_risk[1:])), mean_risk
    assert mean_risk[-1] - mean_risk[0] > 0.05, mean_risk       # reacts to rain
    assert flooded[-1] > flooded[1]
    assert status[0] != "failed_sanity"


@needs_artifacts
def test_startup_sanity_gate_matches_status(real):
    model, bundle, _ = real
    ok, why = rain_response_ok(rain_response(model, bundle))
    assert ok, why
    if model.metrics and model.metrics.get("beats_baselines") is True:
        assert model_status(model) == "validated"


def test_sanity_gate_flags_degenerate_model():
    flat = {"levels_mm_hr": [0, 10], "flooded_nodes": [257, 257], "mean_risk": [0.42, 0.45],
            "max_risk": [0.44, 0.5], "n_nodes": 257}
    ok, why = rain_response_ok(flat)
    assert not ok and "0 mm/hr" in why
    dry_but_flat = {**flat, "flooded_nodes": [0, 0], "mean_risk": [0.1, 0.11]}
    assert not rain_response_ok(dry_but_flat)[0]
    good = {**flat, "flooded_nodes": [0, 90], "mean_risk": [0.0, 0.5]}
    assert rain_response_ok(good)[0]
