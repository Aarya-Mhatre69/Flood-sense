"""
FloodResult v1: the one exchange format for flood results (docs/FLOOD_RESULT_CONTRACT.md).

Producers: this API (kind "model", node geometry), CityTwin's scenario sim (kind "scenario", grid),
SWMM replays (kind "simulator"). Consumers must refuse a result whose labels they cannot read.

The JSON Schema in contracts/floodresult-1.schema.json is generated from these models by
``python -m scripts.export_contract_schema``; a test fails if it is out of date.
"""

from __future__ import annotations

import base64
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.config import DISCLAIMER, FLOODED_DEPTH_M

SCHEMA_ID = "floodresult/1"
VALIDATION_REF = "results/eval.json"   # backs beats_baselines for the served checkpoint (training/export_serving.py)

Kind = Literal["model", "scenario", "simulator", "observation"]
ModelStatus = Literal["validated", "unvalidated", "underperforms_baseline", "failed_sanity", "unavailable"]


class _M(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())


class Provenance(_M):
    kind: Kind
    producer: str = Field(min_length=1)
    model_arch: Optional[str] = None
    model_status: Optional[ModelStatus] = None
    validation_ref: Optional[str] = None
    derived_from: Optional[str] = None
    git_sha: Optional[str] = None
    data_hash: Optional[str] = None
    synthetic_network: bool
    calibrated: bool
    disclaimer: str = Field(min_length=1)

    @model_validator(mode="after")
    def _labels(self):
        if self.kind == "model" and self.model_status is None:
            raise ValueError("kind 'model' requires model_status")
        if self.model_status == "validated" and not self.validation_ref:
            raise ValueError("model_status 'validated' requires validation_ref")
        return self


class Forcing(_M):
    rain_source: Literal["open_meteo_live", "manual", "scripted", "design_storm"]
    rain_valid_time: Optional[str] = None
    dt_minutes: float = Field(gt=0)
    rain_mm_hr: list[float] = Field(min_length=1)


class Crs(_M):
    kind: Literal["wgs84", "local_m"]
    city: str
    origin_lonlat: Optional[tuple[float, float]] = None


class TimeAxis(_M):
    t0: str
    dt_minutes: float = Field(gt=0)
    steps: int = Field(ge=1)


class NodeGeometry(_M):
    ids: list[str]
    coords: list[tuple[float, float]]           # (lon, lat) for wgs84, (x, y) metres for local_m
    elev_m: Optional[list[float]] = None


class GridGeometry(_M):
    nx: int = Field(ge=1)
    ny: int = Field(ge=1)
    cell_m: float = Field(gt=0)
    origin_m: tuple[float, float]                # local metres of cell (0,0) corner; row-major, y up


class Geometry(_M):
    nodes: Optional[NodeGeometry] = None
    grid: Optional[GridGeometry] = None

    @model_validator(mode="after")
    def _one(self):
        if (self.nodes is None) == (self.grid is None):
            raise ValueError("geometry needs exactly one of nodes | grid")
        if self.nodes is not None and len(self.nodes.ids) != len(self.nodes.coords):
            raise ValueError("nodes.ids and nodes.coords differ in length")
        if self.nodes is not None and self.nodes.elev_m is not None and len(self.nodes.elev_m) != len(self.nodes.ids):
            raise ValueError("nodes.elev_m length differs from nodes.ids")
        return self

    @property
    def size(self) -> int:
        return len(self.nodes.ids) if self.nodes is not None else self.grid.nx * self.grid.ny


class Field_(_M):
    encoding: Literal["inline", "f32-b64"]
    data: list[list[float]] | str                # inline: [steps][n]; f32-b64: little-endian float32, steps*n


class Fields(_M):
    depth_m: Field_
    flood_risk: Optional[Field_] = None
    head_m: Optional[Field_] = None
    flow_ls: Optional[Field_] = None


class Summary(_M):
    flooded_threshold_m: float = Field(ge=0)
    peak_flooded_count: int = Field(ge=0)
    peak_flooded_area_m2: Optional[float] = None
    max_depth_m: float = Field(ge=0)
    mass_balance_error_pct: Optional[float] = None


class FloodResult(_M):
    schema_: Literal["floodresult/1"] = Field(alias="schema", default=SCHEMA_ID)
    id: str
    created_at: str
    provenance: Provenance
    forcing: Forcing
    crs: Crs
    time: TimeAxis
    geometry: Geometry
    fields: Fields
    summary: Summary

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True, protected_namespaces=())

    @model_validator(mode="after")
    def _shapes(self):
        n, t = self.geometry.size, self.time.steps
        for name in ("depth_m", "flood_risk", "head_m", "flow_ls"):
            f = getattr(self.fields, name)
            if f is None:
                continue
            arr = decode_field(f, t)
            if arr.shape != (t, n):
                raise ValueError(f"fields.{name} has shape {arr.shape}, expected ({t}, {n})")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"fields.{name} contains NaN/inf")
            if name == "depth_m" and (arr < 0).any():
                raise ValueError("fields.depth_m must be >= 0")
        if self.geometry.grid is not None and any(getattr(self.fields, k) is not None for k in ("head_m", "flow_ls")):
            raise ValueError("head_m/flow_ls are node-only fields")
        return self


def decode_field(f: Field_, steps: int) -> np.ndarray:
    if f.encoding == "inline":
        if not isinstance(f.data, list):
            raise ValueError("inline field data must be a list of lists")
        rows = [len(r) for r in f.data]
        if len(set(rows)) > 1:
            raise ValueError("inline field rows differ in length")
        return np.asarray(f.data, dtype=np.float64).reshape(len(f.data), rows[0] if rows else 0)
    if not isinstance(f.data, str):
        raise ValueError("f32-b64 field data must be a base64 string")
    raw = np.frombuffer(base64.b64decode(f.data), dtype="<f4").astype(np.float64)
    if raw.size % steps:
        raise ValueError("f32-b64 length is not a multiple of time.steps")
    return raw.reshape(steps, raw.size // steps)


def _inline(a: np.ndarray, nd: int) -> Field_:
    return Field_(encoding="inline", data=np.round(np.asarray(a, dtype=np.float64), nd).tolist())


# ── adapter: PredictResponse -> FloodResult ───────────────────────────────────

def from_predict(resp, *, synthetic: bool, coords_are_local: bool, model, dt_minutes: float = 60.0) -> FloodResult:
    """
    The served model returns the state at the END of the rainfall window (one step), so the
    result has time.steps == 1 with t0 = window end. Rain forcing is the hourly input sequence.
    """
    status = resp.model_status
    nodes = resp.nodes
    t_end = resp.rainfall_valid_time or resp.timestamp
    if resp.rainfall_valid_time:
        t_end = (datetime.fromisoformat(resp.rainfall_valid_time) + timedelta(hours=1)).isoformat()
    return FloodResult(
        id=str(uuid.uuid4()),
        created_at=resp.timestamp,
        provenance=Provenance(
            kind="model",
            producer="floodsense-api",
            model_arch=getattr(model, "arch", None) or type(model).__name__,
            model_status=status,
            validation_ref=VALIDATION_REF if status == "validated" else None,
            git_sha=os.getenv("GIT_SHA") or None,
            data_hash=(getattr(model, "data_hash", "") or None),
            synthetic_network=synthetic,
            calibrated=False,
            disclaimer=resp.disclaimer or DISCLAIMER,
        ),
        forcing=Forcing(
            rain_source="open_meteo_live" if resp.data_source == "open_meteo_live" else "manual",
            rain_valid_time=resp.rainfall_valid_time,
            dt_minutes=dt_minutes,
            rain_mm_hr=list(resp.rainfall_sequence_mm_hr),
        ),
        crs=Crs(kind="local_m" if coords_are_local else "wgs84", city=resp.city),
        time=TimeAxis(t0=t_end, dt_minutes=dt_minutes, steps=1),
        geometry=Geometry(nodes=NodeGeometry(
            ids=[n.node_id for n in nodes],
            coords=[(n.lon, n.lat) for n in nodes],
            elev_m=[n.elevation_m for n in nodes],
        )),
        fields=Fields(
            depth_m=_inline(np.array([[n.flood_depth_m for n in nodes]]), 3),
            flood_risk=_inline(np.array([[n.flood_risk for n in nodes]]), 4),
            head_m=_inline(np.array([[n.hydraulic_head_m for n in nodes]]), 3),
            flow_ls=_inline(np.array([[n.flowrate_ls for n in nodes]]), 2),
        ),
        summary=Summary(
            flooded_threshold_m=FLOODED_DEPTH_M,
            peak_flooded_count=resp.summary.flooded_nodes,
            max_depth_m=resp.summary.max_flood_depth_m,
        ),
    )


def json_schema() -> dict:
    s = FloodResult.model_json_schema(by_alias=True)
    s["$id"] = "https://floodsense.local/contracts/floodresult-1.schema.json"
    s["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    return s


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
