"""
Pydantic v2 schemas for the FloodSense REST API.

Response models are frozen (immutable) so they can be cached safely; sequence
fields are tuples for the same reason (they serialise as JSON arrays).
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import DISCLAIMER, MAX_RAINFALL_MM_HR, MAX_SCENARIOS

_CITY_PATTERN = r"^[A-Za-z0-9_\-]{1,64}$"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())


# ── Node-level prediction ─────────────────────────────────────────────────────

class NodePrediction(_Frozen):
    node_id:           str
    lat:               float
    lon:               float
    hydraulic_head_m:  float
    flood_depth_m:     float = Field(ge=0.0)
    flowrate_ls:       float
    flood_risk:        float = Field(ge=0.0, le=1.0)
    risk_level:        str   = Field(pattern=r"^(low|medium|high|critical)$")
    elevation_m:       float


class FloodSummary(_Frozen):
    total_nodes:         int
    flooded_nodes:       int            # flood_depth_m > FLOODED_DEPTH_M
    critical_nodes:      int            # flood_risk > CRITICAL_RISK
    max_flood_risk:      float
    max_flood_depth_m:   float
    highest_risk_area:   str            # node_id of the highest-risk node
    inference_time_ms:   float


# ── Predict ───────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    city_name:             str = Field(default="mumbai", pattern=_CITY_PATTERN)
    lat:                   Optional[float] = Field(default=None, ge=-90, le=90, allow_inf_nan=False)
    lon:                   Optional[float] = Field(default=None, ge=-180, le=180, allow_inf_nan=False)
    rainfall_mm_per_hour:  Optional[float] = Field(
        default=None, ge=0, le=MAX_RAINFALL_MM_HR, allow_inf_nan=False,
        description="Manual constant rainfall. When given it always wins over live data.",
    )
    use_live_data:         bool = True
    # lat/lon only move the live-rainfall point (within MAX_LIVE_OFFSET_KM of the city's
    # rainfall location); they are ignored when rainfall_mm_per_hour is given.


class PredictResponse(_Frozen):
    city:                    str
    timestamp:               str        # when this response was computed (UTC)
    data_source:             str        # open_meteo_live | manual_input
    model_status:            str        # see inference.model_status
    disclaimer:              str = DISCLAIMER
    degraded:                bool = False
    current_rainfall_mm_hr:  float
    rainfall_valid_time:     Optional[str] = None            # hour the live value refers to
    rainfall_sequence_mm_hr: tuple[float, ...]               # model input, oldest first
    nodes:                   tuple[NodePrediction, ...]
    summary:                 FloodSummary


# ── Scenarios ─────────────────────────────────────────────────────────────────

class ScenarioRequest(BaseModel):
    city_name:          str = Field(default="mumbai", pattern=_CITY_PATTERN)
    rainfall_scenarios: list[float] = Field(
        default_factory=lambda: [float(x) for x in range(0, 210, 10)],
        min_length=1, max_length=MAX_SCENARIOS,
    )
    include_nodes:      bool = Field(
        default=False,
        description="Also return per-node results (capped to a few scenarios).",
    )

    @field_validator("rainfall_scenarios")
    @classmethod
    def _bounded(cls, v: list[float]) -> list[float]:
        import math
        for r in v:
            if not math.isfinite(r) or r < 0 or r > MAX_RAINFALL_MM_HR:
                raise ValueError(f"rainfall values must be finite and within [0, {MAX_RAINFALL_MM_HR}]")
        return v


class ScenarioNodeResult(_Frozen):
    flood_depth_m: tuple[float, ...]
    flood_risk:    tuple[float, ...]


class ScenarioPrediction(_Frozen):
    rainfall_mm_hr: float
    flooded_nodes:  int
    critical_nodes: int
    max_risk:       float
    max_flood_depth_m: float
    nodes:          Optional[ScenarioNodeResult] = None   # only with include_nodes


class ScenarioResponse(_Frozen):
    city:                  str
    timestamp:             str
    data_source:           str = "manual_input"
    model_status:          str
    disclaimer:            str = DISCLAIMER
    scenarios_run:         int
    total_nodes:           int
    results:               tuple[ScenarioPrediction, ...]
    optimal_threshold_mm:  Optional[float]    # lowest simulated rain with >10% nodes flooded
    node_ids:              Optional[tuple[str, ...]] = None   # with include_nodes


# ── Cities / graph ────────────────────────────────────────────────────────────

class CityInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    name:          str
    display_name:  str
    center_lat:    float
    center_lon:    float
    node_count:    int
    edge_count:    int
    data_source:   str
    coords_are_local: bool = False     # lat/lon are a local frame, not a real place
    synthetic:     bool = False
    live_rainfall_available: bool = True   # False: caller must supply rainfall_mm_per_hour
    rainfall_lat:  Optional[float] = None  # documented rainfall location, if any
    rainfall_lon:  Optional[float] = None
    model_loaded:  bool
    model_status:  str
    disclaimer:    str = DISCLAIMER


class GraphNode(_Frozen):
    id:           str
    lat:          float
    lon:          float
    elevation_m:  float
    max_depth_m:  float


class GraphResponse(_Frozen):
    city:         str
    data_source:  str
    disclaimer:   str = DISCLAIMER
    nodes:        tuple[GraphNode, ...]
    edges:        tuple[tuple[int, int], ...]   # [source_index, target_index] into `nodes`


class HistoryRow(BaseModel):
    requested_at:    str
    rainfall_mm_hr:  float
    flooded_nodes:   int
    critical_nodes:  int
    max_flood_risk:  float
    data_source:     str


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status:          str                 # healthy | degraded
    model_loaded:    bool
    model_status:    str
    graphs_loaded:   int
    rainfall_status: str                 # ok | degraded | unavailable | unknown (no I/O)
    rainfall_api_ok: Optional[bool]      # None when unknown
    db_ok:           bool                # client configured; not a live ping
    uptime_seconds:  float
    version:         str = "1.0.0"
    disclaimer:      str = DISCLAIMER
