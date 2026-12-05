"""API tests. Offline: httpx is mocked, the model and graph are tiny fakes."""

from __future__ import annotations

import datetime as _dt

import httpx
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from starlette.testclient import TestClient

import app.config as config
from app.api.routes import predict as predict_route
from app.data import rainfall
from app.main import create_app
from app.utils.cache import TTLCache
from tests.conftest import N_NODES, FakeModel

NOW = _dt.datetime(2026, 7, 10, 14, 20, tzinfo=_dt.timezone.utc)   # nearest hour = 14:00


class _FrozenDT(_dt.datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW if tz else NOW.replace(tzinfo=None)


def _payload():
    """Open-Meteo-like payload: 2 past days + today, value == hours since 2026-07-08 00:00 UTC."""
    times = pd.date_range("2026-07-08 00:00", "2026-07-10 23:00", freq="h")
    return {"hourly": {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in times],
                       "precipitation": [float(i) for i in range(len(times))]}}


def _mock_provider(monkeypatch, handler):
    calls = []

    def wrapped(request: httpx.Request):
        calls.append(request)
        return handler(request)

    monkeypatch.setattr(
        rainfall, "_make_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(wrapped)),
    )
    monkeypatch.setattr(rainfall, "datetime", _FrozenDT)
    return calls


# ── predict ───────────────────────────────────────────────────────────────────

def test_predict_manual_happy_path(client):
    r = client.post("/api/v1/predict", json={"city_name": "testville", "rainfall_mm_per_hour": 60})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["data_source"] == "manual_input"
    assert d["model_status"] == "unvalidated"
    assert "Research prototype" in d["disclaimer"]
    assert "Research prototype" in r.headers["x-disclaimer"]
    assert len(d["nodes"]) == N_NODES == d["summary"]["total_nodes"]
    assert d["rainfall_sequence_mm_hr"] == [60.0] * config.MODEL_SEQ_LEN
    n0, last = d["nodes"][0], d["nodes"][-1]
    # flow comes from edge_flow (r*0.001 m3/s*1000 = 60 L/s on node 0), not head*rain*0.01
    assert n0["flowrate_ls"] == pytest.approx(60.0, rel=1e-3)
    assert last["flowrate_ls"] == 0.0           # no outgoing edge
    assert n0["flood_depth_m"] >= 0
    assert d["summary"]["flooded_nodes"] == sum(n["flood_depth_m"] > config.FLOODED_DEPTH_M for n in d["nodes"])


def test_validated_status_when_metrics_present(fake_app):
    fake_app.state.model = FakeModel(metrics={"nse": 0.9, "beats_baselines": True})
    with TestClient(fake_app) as c:
        d = c.post("/api/v1/predict", json={"city_name": "testville", "rainfall_mm_per_hour": 5}).json()
    assert d["model_status"] == "validated"


def test_manual_rainfall_beats_live(client, monkeypatch):
    calls = _mock_provider(monkeypatch, lambda req: httpx.Response(200, json=_payload()))
    r = client.post("/api/v1/predict", json={
        "city_name": "testville", "rainfall_mm_per_hour": 33, "use_live_data": True})
    assert r.status_code == 200
    assert r.json()["data_source"] == "manual_input"
    assert r.json()["current_rainfall_mm_hr"] == 33
    assert calls == []


def test_live_uses_nearest_hour_and_real_sequence(client, monkeypatch):
    calls = _mock_provider(monkeypatch, lambda req: httpx.Response(200, json=_payload()))
    r = client.post("/api/v1/predict", json={"city_name": "testville"})
    assert r.status_code == 200, r.text
    d = r.json()
    base = pd.Timestamp("2026-07-08 00:00", tz="UTC")
    pos = int((pd.Timestamp("2026-07-10 14:00", tz="UTC") - base) / pd.Timedelta(hours=1))
    assert d["rainfall_sequence_mm_hr"] == [float(i) for i in range(pos - 11, pos + 1)]
    assert d["current_rainfall_mm_hr"] == float(pos)          # not the +forecast tail (last row)
    assert d["rainfall_valid_time"].startswith("2026-07-10T14:00")
    assert d["data_source"] == "open_meteo_live"
    q = calls[0].url.params
    assert q["timezone"] == "UTC" and q["past_days"] == "1"   # 24h lookback
    # city's registered center (snapped to the 0.1 degree grid), not Mumbai
    assert float(q["latitude"]) == pytest.approx(18.5) and float(q["longitude"]) == pytest.approx(73.8)


def test_user_latlon_is_snapped_and_must_be_near_city(client, monkeypatch):
    calls = _mock_provider(monkeypatch, lambda req: httpx.Response(200, json=_payload()))
    r = client.post("/api/v1/predict", json={"city_name": "testville", "lat": 18.57, "lon": 73.83})
    assert r.status_code == 200
    assert float(calls[0].url.params["latitude"]) == pytest.approx(18.6)   # 0.1 degree grid
    # far away (unbounded upstream key space) is refused before any upstream call
    n = len(calls)
    r = client.post("/api/v1/predict", json={"city_name": "testville", "lat": 0, "lon": 0})
    assert r.status_code == 422 and len(calls) == n


def test_nearby_latlon_share_one_upstream_key(client, monkeypatch):
    calls = _mock_provider(monkeypatch, lambda req: httpx.Response(200, json=_payload()))
    for dlat in (0.001, 0.002, 0.003):
        assert client.post("/api/v1/predict", json={
            "city_name": "testville", "lat": 18.52 + dlat, "lon": 73.82}).status_code == 200
    assert len(calls) == 1


def test_global_upstream_budget_does_not_trip_breaker(client, monkeypatch):
    calls = _mock_provider(monkeypatch, lambda req: httpx.Response(200, json=_payload()))
    monkeypatch.setattr(rainfall, "RAINFALL_UPSTREAM_PER_MIN", 2)
    codes = [client.post("/api/v1/predict", json={
        "city_name": "testville", "lat": 18.5 + 0.1 * i, "lon": 73.8}).status_code for i in range(4)]
    assert codes == [200, 200, 503, 503] and len(calls) == 2
    assert client.get("/api/v1/health").json()["rainfall_status"] == "ok"


def test_synthetic_local_city_has_no_live_rainfall(fake_app, monkeypatch):
    from app.api.city_meta import CityMeta
    from app.api.routes import cities as cities_route
    from app.api.routes import predict as pr
    meta = CityMeta(coords_are_local=True, synthetic=True)
    monkeypatch.setattr(cities_route, "get_city_meta", lambda b: meta)
    monkeypatch.setattr(pr, "get_city_meta", lambda b: meta)
    calls = _mock_provider(monkeypatch, lambda req: httpx.Response(200, json=_payload()))
    with TestClient(fake_app, raise_server_exceptions=False) as c:
        info = c.get("/api/v1/cities/testville").json()
        assert info["coords_are_local"] is True and info["live_rainfall_available"] is False
        for body in ({"city_name": "testville"}, {"city_name": "testville", "lat": 18.52, "lon": 73.82}):
            r = c.post("/api/v1/predict", json=body)
            assert r.status_code == 422
            assert r.json()["detail"]["error"] == "live_rainfall_not_applicable"
        assert calls == []
        ok = c.post("/api/v1/predict", json={"city_name": "testville", "rainfall_mm_per_hour": 20})
        assert ok.status_code == 200


def test_cache_hit_not_recorded_in_history_and_reports_age(client):
    body = {"city_name": "testville", "rainfall_mm_per_hour": 30}
    a = client.post("/api/v1/predict", json=body)
    b = client.post("/api/v1/predict", json=body)
    assert a.headers["x-cache-hit"] == "false" and b.headers["x-cache-hit"] == "true"
    assert int(b.headers["x-cache-age"]) >= 0
    assert len(client.get("/api/v1/cities/testville/history").json()) == 1


def test_select_rain_sequence_ignores_forecast_and_rejects_gaps():
    idx = pd.date_range("2026-07-10 00:00", periods=24, freq="h", tz="UTC")
    s = pd.Series(np.arange(24, dtype=float), index=idx)
    seq, ts = rainfall.select_rain_sequence(s, NOW, 12)
    assert ts == pd.Timestamp("2026-07-10 14:00", tz="UTC") and seq[-1] == 14 and len(seq) == 12
    s2 = s.copy()
    s2.iloc[10] = np.nan
    with pytest.raises(rainfall.RainfallUnavailable):
        rainfall.select_rain_sequence(s2, NOW, 12)
    with pytest.raises(rainfall.RainfallUnavailable):   # stale: now far from every row
        rainfall.select_rain_sequence(s, NOW + pd.Timedelta(days=3), 12)


def test_hours_back_controls_past_days(monkeypatch):
    import asyncio
    calls = _mock_provider(monkeypatch, lambda req: httpx.Response(200, json=_payload()))
    asyncio.run(rainfall.fetch_live_rainfall(1.0, 2.0, hours_back=72))
    assert calls[0].url.params["past_days"] == "3"


def test_rainfall_outage_returns_503_not_zero(client, monkeypatch):
    _mock_provider(monkeypatch, lambda req: httpx.Response(500))
    r = client.post("/api/v1/predict", json={"city_name": "testville"})
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert detail["data_source"] == "unavailable" and detail["error"] == "rainfall_unavailable"
    assert "Research prototype" in r.headers["x-disclaimer"]


def test_circuit_breaker_stops_hammering_provider(client, monkeypatch):
    calls = _mock_provider(monkeypatch, lambda req: httpx.Response(500))
    for d in (0.0, 0.1, 0.2, 0.3, 0.4):   # distinct grid keys so the negative cache does not mask it
        assert client.post("/api/v1/predict",
                           json={"city_name": "testville", "lat": 18.5 + d, "lon": 73.8}).status_code == 503
    assert len(calls) == config.RAINFALL_BREAKER_THRESHOLD * 2   # 2 tries each, then breaker opens
    assert client.get("/api/v1/health").json()["rainfall_status"] == "unavailable"


def test_unknown_city_and_no_source(client):
    r = client.post("/api/v1/predict", json={"city_name": "atlantis", "rainfall_mm_per_hour": 5})
    assert r.status_code == 404 and "atlantis" in r.json()["detail"] and "{city_name}" not in r.json()["detail"]
    r = client.post("/api/v1/predict", json={"city_name": "testville", "use_live_data": False})
    assert r.status_code == 422


@pytest.mark.parametrize("body", [
    '{"city_name":"testville","rainfall_mm_per_hour":NaN}',
    '{"city_name":"testville","rainfall_mm_per_hour":Infinity}',
    '{"city_name":"testville","rainfall_mm_per_hour":501}',
    '{"city_name":"testville","rainfall_mm_per_hour":-1}',
    '{"city_name":"../etc","rainfall_mm_per_hour":1}',
])
def test_invalid_rainfall_rejected(client, body):
    r = client.post("/api/v1/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_scenario_rejects_nan_and_oversize(client):
    h = {"content-type": "application/json"}
    assert client.post("/api/v1/scenarios", content='{"city_name":"testville","rainfall_scenarios":[NaN]}',
                       headers=h).status_code == 422
    assert client.post("/api/v1/scenarios", json={"city_name": "testville",
                       "rainfall_scenarios": [1.0] * 101}).status_code == 422


# ── cache ─────────────────────────────────────────────────────────────────────

def test_ttl_cache_bounded_and_expires():
    t = [0.0]
    c = TTLCache(maxsize=2, ttl_seconds=10, clock=lambda: t[0])
    c.set("a", 1); c.set("b", 2); c.get("a"); c.set("c", 3)
    assert len(c) == 2 and c.get("b") is None and c.get("a") == 1     # LRU evicted b
    t[0] = 11
    assert c.get("a") is None and len(c) <= 2


def test_predict_cache_hit_is_immutable_and_bounded(client):
    body = {"city_name": "testville", "rainfall_mm_per_hour": 42}
    r1 = client.post("/api/v1/predict", json=body)
    r2 = client.post("/api/v1/predict", json=body)
    assert r1.headers["x-cache-hit"] == "false" and r2.headers["x-cache-hit"] == "true"
    assert r1.json() == r2.json()                    # same (honest) compute timestamp
    cached = next(iter(predict_route.predict_cache._data.values()))[1]
    with pytest.raises(ValidationError):
        cached.data_source = "tampered"
    assert isinstance(cached.nodes, tuple)
    predict_route.predict_cache.maxsize = 3
    for v in range(10, 30):
        client.post("/api/v1/predict", json={"city_name": "testville", "rainfall_mm_per_hour": v})
    assert len(predict_route.predict_cache) <= 3


# ── scenarios ─────────────────────────────────────────────────────────────────

def test_scenarios_match_predict_aggregates(client, fake_app):
    rains = [0.0, 15.0, 40.0, 80.0, 200.0]
    s = client.post("/api/v1/scenarios", json={"city_name": "testville", "rainfall_scenarios": rains})
    assert s.status_code == 200, s.text
    body = s.json()
    assert body["scenarios_run"] == len(rains) and body["model_status"] == "unvalidated"
    assert "Research prototype" in body["disclaimer"]
    assert body["results"][0]["nodes"] is None          # small by default
    for res in body["results"]:
        p = client.post("/api/v1/predict", json={"city_name": "testville",
                        "rainfall_mm_per_hour": res["rainfall_mm_hr"]}).json()["summary"]
        assert res["flooded_nodes"] == p["flooded_nodes"]
        assert res["critical_nodes"] == p["critical_nodes"]
        assert res["max_risk"] == pytest.approx(p["max_flood_risk"])
        assert res["max_flood_depth_m"] == pytest.approx(p["max_flood_depth_m"])


def test_scenarios_batched_forward_pass(fake_app, monkeypatch):
    monkeypatch.setattr(config, "SCENARIO_BATCH_SIZE", 4)
    with TestClient(fake_app) as c:
        c.post("/api/v1/scenarios", json={"city_name": "testville",
                                          "rainfall_scenarios": [float(i) for i in range(10)]})
    assert fake_app.state.model.calls == 3      # ceil(10 / 4), not 10


def test_scenarios_include_nodes_opt_in_and_capped(client):
    r = client.post("/api/v1/scenarios", json={"city_name": "testville",
                    "rainfall_scenarios": [10.0, 100.0], "include_nodes": True}).json()
    assert len(r["node_ids"]) == N_NODES
    assert len(r["results"][1]["nodes"]["flood_depth_m"]) == N_NODES
    too_many = client.post("/api/v1/scenarios", json={"city_name": "testville",
                           "rainfall_scenarios": [float(i) for i in range(11)], "include_nodes": True})
    assert too_many.status_code == 422


# ── cities / graph / history ──────────────────────────────────────────────────

def test_cities_graph_and_history(client):
    c = client.get("/api/v1/cities").json()
    assert c[0]["name"] == "testville" and c[0]["center_lat"] == 18.52 and c[0]["node_count"] == N_NODES
    g = client.get("/api/v1/cities/testville/graph").json()
    assert len(g["nodes"]) == N_NODES and len(g["edges"]) == N_NODES - 1 and g["edges"][0] == [0, 1]
    assert "Research prototype" in g["disclaimer"]
    client.post("/api/v1/predict", json={"city_name": "testville", "rainfall_mm_per_hour": 20})
    h = client.get("/api/v1/cities/testville/history").json()
    assert len(h) == 1 and h[0]["rainfall_mm_hr"] == 20 and "nodes" not in h[0]
    assert client.get("/api/v1/cities/nowhere/graph").status_code == 404


# ── health / readiness / security ─────────────────────────────────────────────

def test_readyz_503_without_model_or_graph(fake_app):
    with TestClient(fake_app) as c:
        assert c.get("/api/v1/readyz").status_code == 200
        fake_app.state.model = None
        assert c.get("/api/v1/readyz").status_code == 503
        fake_app.state.model = FakeModel()
        fake_app.state.graphs = {}
        assert c.get("/api/v1/readyz").status_code == 503
        assert c.get("/api/v1/health").status_code == 200        # health stays informative


def test_health_does_no_network(client, monkeypatch):
    def boom():
        raise AssertionError("health must not do network I/O")
    monkeypatch.setattr(rainfall, "_make_client", boom)
    r = client.get("/api/v1/health")
    assert r.status_code == 200 and r.json()["rainfall_status"] == "unknown"


def test_rate_limit_returns_429(client, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PREDICT", "2/minute")
    body = {"city_name": "testville", "rainfall_mm_per_hour": 10}
    codes = [client.post("/api/v1/predict", json=body).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_no_exception_text_leaks(fake_app):
    class Boom(FakeModel):
        def forward(self, data, rain):
            raise RuntimeError(r"secret-token C:\Users\aarya\private\model.pt")

    fake_app.state.model = Boom()
    with TestClient(fake_app, raise_server_exceptions=False) as c:
        r = c.post("/api/v1/predict", json={"city_name": "testville", "rainfall_mm_per_hour": 10})
    assert r.status_code == 500
    assert "secret" not in r.text and "aarya" not in r.text and "RuntimeError" not in r.text
    b = r.json()
    assert b["detail"] == "Internal server error." and b["request_id"] == r.headers["x-request-id"]


def test_cors_explicit_origins_no_wildcard(client):
    ok = client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
    assert ok.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "access-control-allow-credentials" not in ok.headers
    bad = client.get("/api/v1/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in bad.headers


def test_startup_makes_no_network_call(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "missing.pt")
    monkeypatch.setattr(config, "GRAPH_DIR", tmp_path)
    monkeypatch.setattr(rainfall, "_make_client", lambda: (_ for _ in ()).throw(AssertionError("net")))
    import requests

    def _boom(*a, **k):
        raise AssertionError("net")
    monkeypatch.setattr(httpx.AsyncClient, "send", _boom)
    monkeypatch.setattr(requests.sessions.Session, "send", _boom)
    app = create_app(load_resources=True)
    with TestClient(app) as c:
        assert c.get("/api/v1/readyz").status_code == 503


# ── scenarios bounds ──────────────────────────────────────────────────────────

def test_scenarios_capped_deduped_and_exact(client):
    over = client.post("/api/v1/scenarios", json={
        "city_name": "testville", "rainfall_scenarios": [float(i) for i in range(config.MAX_SCENARIOS + 1)]})
    assert over.status_code == 422
    r = client.post("/api/v1/scenarios", json={
        "city_name": "testville", "rainfall_scenarios": [50, 50, 0.04, 0.01]})
    assert r.status_code == 200
    assert [x["rainfall_mm_hr"] for x in r.json()["results"]] == [0.01, 0.04, 50.0]


def test_scenarios_budget_and_single_slot(client, monkeypatch):
    from app.api.routes import scenarios as sc
    monkeypatch.setattr(sc, "SCENARIO_BUDGET_S", -1.0)
    r = client.post("/api/v1/scenarios", json={"city_name": "testville", "rainfall_scenarios": [1, 2]})
    assert r.status_code == 503 and r.json()["error"] == "scenarios_budget_exceeded"
    assert r.headers["retry-after"]
    assert sc._SWEEP_SLOT.acquire(blocking=False)         # slot released after the abort
    try:
        r2 = client.post("/api/v1/scenarios", json={"city_name": "testville", "rainfall_scenarios": [3]})
        assert r2.status_code == 503 and r2.json()["error"] == "scenarios_busy"
    finally:
        sc._SWEEP_SLOT.release()


# ── rate-limit identity and error envelope ────────────────────────────────────

def test_xff_ignored_by_default_and_rightmost_hop_trusted(client, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PREDICT", "2/minute")
    body = {"city_name": "testville", "rainfall_mm_per_hour": 10}
    monkeypatch.delenv("TRUST_PROXY", raising=False)
    monkeypatch.delenv("TRUSTED_PROXY_HOPS", raising=False)
    codes = [client.post("/api/v1/predict", json=body,
                         headers={"X-Forwarded-For": f"9.9.9.{i}"}).status_code for i in range(3)]
    assert codes == [200, 200, 429]                       # rotating XFF does not help

    from app.api.limiter import limiter
    limiter.reset()
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    codes = [client.post("/api/v1/predict", json=body,
                         headers={"X-Forwarded-For": f"{i}.{i}.{i}.{i}, 203.0.113.7"}).status_code
             for i in range(3)]
    assert codes == [200, 200, 429]                       # spoofed left entries ignored; right-most counts
    other = client.post("/api/v1/predict", json=body, headers={"X-Forwarded-For": "1.1.1.1, 203.0.113.8"})
    assert other.status_code == 200


def test_429_uses_common_envelope(client, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PREDICT", "1/minute")
    body = {"city_name": "testville", "rainfall_mm_per_hour": 10}
    client.post("/api/v1/predict", json=body)
    r = client.post("/api/v1/predict", json=body)
    assert r.status_code == 429
    j = r.json()
    assert j["error"] == "rate_limited" and j["request_id"] == r.headers["x-request-id"]
    assert int(r.headers["retry-after"]) >= 1 and "detail" in j


def test_model_trained_on_another_network_is_not_used(fake_app):
    """A checkpoint trained on network A must never answer for city B (it would be mislabelled 'validated')."""
    from tests.conftest import FakeModel
    fake_app.state.model = FakeModel(metrics={"beats_baselines": True, "network": "somewhere_else"})
    with TestClient(fake_app) as c:
        city = c.get("/api/v1/cities").json()[0]["name"]
        r = c.post("/api/v1/predict", json={"city_name": city, "rainfall_mm_per_hour": 10})
        assert r.status_code == 503 and "No model has been trained" in r.json()["detail"]
        assert c.get("/api/v1/cities").json()[0]["model_loaded"] is False
        fake_app.state.city_models = {city: FakeModel(metrics={"beats_baselines": True, "network": city})}
        assert c.post("/api/v1/predict", json={"city_name": city, "rainfall_mm_per_hour": 10}).status_code == 200
