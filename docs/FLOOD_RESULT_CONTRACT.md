# FloodResult contract (v1, draft)

Status: **implemented (v1)**. Source of truth: `app/api/floodresult.py` (Pydantic). Generated schema:
`contracts/floodresult-1.schema.json` (`python -m scripts.export_contract_schema`; a test fails if stale).
Shared fixtures: `contracts/fixtures/*.valid.json` (copied to `citytwin/web/tests/fixtures/floodresult/`).
Consumers: the FloodSense dashboard and the CityTwin 3D viewer.

## Why
Today two flood sources exist and neither knows about the other:
* FloodSense API: node predictions from the served model (`PredictResponse`), synthetic network.
* CityTwin: a local GPU shallow-water scenario on the DEM, uncalibrated.

The twin should be able to show either one (or a replayed SWMM run) through one format, and the honesty labels
(what produced it, whether it is validated, whether the network is synthetic) must travel with the data, not live in UI code.

## Shape
One JSON document per result. Units are SI and named in the field. Times are UTC ISO 8601.

```jsonc
{
  "schema": "floodresult/1",
  "id": "uuid",
  "created_at": "2026-12-05T10:00:00Z",

  "provenance": {
    "kind": "model | scenario | simulator | observation",
    "producer": "floodsense-api 1.0.0 | citytwin-sim 0.3 | swmm 5.2.4",
    "model_arch": "node_mlp",                  // model only
    "model_status": "validated | unvalidated | underperforms_baseline | failed_sanity | unavailable",
    "validation_ref": "results/eval.json",     // file + git hash that backs model_status, or null
    "git_sha": "e825fa3",
    "data_hash": "sha256:...",                 // checkpoint/graph hash, or DEM tile hash for scenarios
    "synthetic_network": true,
    "calibrated": false,
    "disclaimer": "Research prototype. Not for operational or emergency use."
  },

  "forcing": {
    "rain_source": "open_meteo_live | manual | scripted | design_storm",
    "rain_valid_time": "2026-12-05T09:00:00Z", // null for manual/scripted
    "dt_minutes": 20,
    "rain_mm_hr": [0, 5, 30, ...]              // one value per step, uniform; or "rain_grid_ref" for spatial rain
  },

  "crs": { "kind": "wgs84 | local_m", "city": "navi_mumbai", "origin_lonlat": [72.985, 19.02] },
  "time": { "t0": "2026-12-05T09:00:00Z", "dt_minutes": 20, "steps": 24 },

  "geometry": {                                // exactly one of nodes | grid
    "nodes": { "ids": ["J1", ...], "coords": [[lon, lat] or [x_m, y_m], ...], "elev_m": [...] },
    "grid":  { "nx": 385, "ny": 513, "cell_m": 15.625, "origin_m": [-7.8, -7.8] }   // corner of cell (0,0); row 0 south
  },

  "fields": {                                  // arrays are [steps][n] (nodes) or [steps][ny*nx] (grid)
    "depth_m":      { "encoding": "inline | f32-b64", "data": [[...]] or "base64 little-endian float32" },
    "flood_risk":   { ... },                   // 0..1, model only, optional
    "head_m":       { ... },                   // nodes only, optional
    "flow_ls":      { ... }                   // nodes only, optional
  },

  "summary": {
    "flooded_threshold_m": 0.10,
    "peak_flooded_count": 216,                 // nodes, or cells for grids
    "peak_flooded_area_m2": null,              // grids only
    "max_depth_m": 1.4,
    "mass_balance_error_pct": null             // scenarios/simulators that track it
  }
}
```

## Rules
1. **Labels are required, not optional.** `provenance.kind`, `model_status` (for models), `synthetic_network` and `calibrated`
   must be present; a consumer that cannot read them must refuse to render the layer.
2. **`validated` needs a `validation_ref`.** The producer may only emit `model_status: validated` when it names the checked-in
   results file that supports it. CI checks that the file exists at that commit.
3. **No mixing geometries.** A node result is shown as nodes on the twin (pins/pipes), never interpolated into a water surface
   unless a separate, labelled interpolation step produces a `grid` result with `kind: model` + `derived_from: <id>`.
4. **Thresholds travel with the data.** "Flooded" uses `summary.flooded_threshold_m`; UIs do not hard-code 0.01 or 0.10.
5. **Size.** `inline` for small node results; `f32-b64` for grids (the Navi Mumbai scenario snapshot is ~1 MB). Sidecar binaries: not in v1.
6. **Versioning.** `schema` is `floodresult/<major>`. Additive fields do not bump the major; consumers ignore unknown fields.

## Producers / consumers
| Producer | Emits | Notes |
|---|---|---|
| `POST /api/v1/flood-result` (FloodSense) | `kind: model`, nodes, `steps: 1` | same request/cache/rate limit as `/predict`; the served model outputs the state at the end of the rain window, so one step with `t0` = window end |
| CityTwin `window.__flood.exportResult()` | `kind: scenario`, grid, `steps: 1` | snapshot of the current depth field; mass-balance error from the solver |
| `scripts/export_swmm_result.py` (not written) | `kind: simulator`, nodes | ground-truth replay for side-by-side checks |

| Consumer | Uses |
|---|---|
| Dashboard | nodes + summary + provenance banners (replaces ad-hoc fields) |
| CityTwin | grid as water surface; nodes as markers; provenance drives the on-screen label |

## Implementation status
Done: Pydantic models + validators (labels, shapes, finite, depth >= 0, one geometry, node-only fields), generated JSON Schema,
`/api/v1/flood-result`, contract tests (`tests/test_floodresult.py`), TypeScript types + runtime validator + scenario export
(`citytwin/web/src/contract/floodresult.ts`, `web/tests/floodresult.test.ts`), checked in the browser on the real Navi Mumbai sim
(validates; mass-balance error 0.0001 % after 1 h of cloudburst).

The twin renders external FloodResults (`web/src/sim/source.ts`, "Data source" box in the flood panel): open a file, ask the
FloodSense API (`/api` proxied to the API, so CSP stays `connect-src 'self'`), save the water on screen, go back to the live sim.
Grids are resampled onto the sim grid and loaded into the solver (Play continues from them, relabelled as a scenario); nodes become
depth-coloured columns. Results for another city are refused (`placementError`): today the API only has `synthnet`, so asking it
for `navi_mumbai` shows an explanation, not water. Checked in the browser: export -> reload is exact (same flooded count and max depth).

Not done: TS types are hand-written (kept in step by the shared fixtures, not generated); SWMM replay exporter; time series
from the API (model gives one step); a real drainage network for Navi Mumbai, which is what would make the API source show water.

## Open questions
* Where the schema lives long-term: in `floodsense`, or a tiny shared `contracts` package both repos depend on.
* Whether node results should ever be shown as a surface (rule 3 says only via a labelled derived grid).
* Time zone and step for live results when rain comes hourly but the model runs at 20 min (today: resampled in `to_model_steps`).
