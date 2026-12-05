"""FloodResult v1 contract: fixtures, label rules, schema freshness, /flood-result endpoint."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.api.floodresult import FloodResult, json_schema

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "contracts" / "fixtures"


def _load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["model_nodes.valid.json", "scenario_grid.valid.json"])
def test_fixtures_validate(name):
    r = FloodResult.model_validate(_load(name))
    assert r.schema_ == "floodresult/1"


def test_schema_file_is_current():
    on_disk = json.loads((ROOT / "contracts" / "floodresult-1.schema.json").read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(json_schema(), sort_keys=True)), \
        "run: python -m scripts.export_contract_schema"


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d["provenance"].update(validation_ref=None), "validation_ref"),
    (lambda d: d["provenance"].update(model_status=None), "model_status"),
    (lambda d: d["provenance"].pop("synthetic_network"), "synthetic_network"),
    (lambda d: d["provenance"].pop("calibrated"), "calibrated"),
    (lambda d: d["fields"]["depth_m"].update(data=[[0.0, 0.1]]), "shape"),
    (lambda d: d["fields"]["depth_m"].update(data=[[0.0, -0.1, 0.2]]), ">= 0"),
    (lambda d: d["geometry"].update(grid={"nx": 1, "ny": 1, "cell_m": 1, "origin_m": [0, 0]}), "exactly one"),
    (lambda d: d.update(schema="floodresult/2"), "schema"),
    (lambda d: d.update(extra_field=1), "extra"),
])
def test_label_and_shape_rules(mutate, msg):
    d = copy.deepcopy(_load("model_nodes.valid.json"))
    mutate(d)
    with pytest.raises(ValidationError) as e:
        FloodResult.model_validate(d)
    assert msg.split()[0].lower() in str(e.value).lower()


def test_grid_rejects_node_only_fields():
    d = copy.deepcopy(_load("scenario_grid.valid.json"))
    d["fields"]["head_m"] = d["fields"]["depth_m"]
    with pytest.raises(ValidationError):
        FloodResult.model_validate(d)


def test_flood_result_endpoint_matches_predict(client):
    body = {"city_name": "testville", "rainfall_mm_per_hour": 60}
    p = client.post("/api/v1/predict", json=body).json()
    r = client.post("/api/v1/flood-result", json=body)
    assert r.status_code == 200, r.text
    d = r.json()
    FloodResult.model_validate(d)                                  # round-trips through the contract
    assert d["schema"] == "floodresult/1"
    pv = d["provenance"]
    assert pv["kind"] == "model" and pv["model_status"] == p["model_status"] == "unvalidated"
    assert pv["validation_ref"] is None and pv["calibrated"] is False
    assert d["time"]["steps"] == 1
    assert d["geometry"]["nodes"]["ids"] == [n["node_id"] for n in p["nodes"]]
    assert d["fields"]["depth_m"]["data"][0] == [n["flood_depth_m"] for n in p["nodes"]]
    assert d["summary"]["peak_flooded_count"] == p["summary"]["flooded_nodes"]
    assert d["forcing"]["rain_mm_hr"] == p["rainfall_sequence_mm_hr"]


def test_flood_result_validated_carries_ref(fake_app):
    from starlette.testclient import TestClient

    from tests.conftest import FakeModel
    fake_app.state.model = FakeModel(metrics={"beats_baselines": True})
    with TestClient(fake_app) as c:
        d = c.post("/api/v1/flood-result", json={"city_name": "testville", "rainfall_mm_per_hour": 5}).json()
    assert d["provenance"]["model_status"] == "validated"
    assert d["provenance"]["validation_ref"] == "results/eval.json"
