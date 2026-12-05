# FloodSense — Backend Remediation Plan

Source: brutal-critic audit (20 correctness bugs, 8 unverifiable claims, ML-validity,
ops/security, frontend) + 3D/stack planner. Goal: **no claim in this repo that a script
in this repo has not measured.** Backend first, then the twin (`twin/`) consumes real exports.

## Principles
1. **Claims come from artifacts.** Every number in README/UI comes from a checked-in
   `results/*.json` produced by a script, with hardware + date + commit. No artifact → the
   README says "not yet measured".
2. **Real ground truth.** Labels come from an actual SWMM solver run (pyswmm), never from a
   formula we invented. Synthetic-label code path is deleted, not hidden.
3. **Fail loudly.** Untrained head, missing model/graph, rainfall outage → explicit error or
   visible flag. Never a silent zero.
4. **Hold out whole storm events.** No windowed leakage; baselines are mandatory.
5. **If the surrogate loses to the baseline, we publish that.**

## Honest scope
No real BMC/Mumbai drainage `.inp` exists here. Phase 1 validates on an EPA SWMM example
network (and/or a generated synthetic network) with many synthetic design storms, which
proves the *method*. Mumbai/Navi Mumbai stays "topology-only demo" until real data exists.

## Contracts (all workstreams must obey)
**Model** (`app/models/gnn.py`, `app/models/node_mlp.py`) - `load_model(path)` picks the architecture
from the checkpoint (`{"arch","state_dict","config","rain_scale","metrics","data_hash","serving","extra"}`,
loaded with `weights_only=True`; `arch` is `gnn` or `node_mlp`, missing = `gnn`; `serving` =
`{"dt_minutes": 20, "seq_len": 24}` is the time axis the model was trained on; `metrics.beats_baselines`
drives `model_status`). `forward(data, rainfall_seq[T,N,1] mm/hr, static=None) -> {"hydraulic_head":(N,1) m,
"flood_depth":(N,1) m>=0, "flood_risk":(N,1) in [0,1], "edge_flow":(E,1) m3/s}` at the last step;
`run(...)` returns the full sequence; `precompute_static(data)` returns the graph-only encodings that serving
caches. Inputs are RAW SI features (the model standardises internally). Helper
`node_flow_ls(edge_flow, edge_index, N)` (outflow scattered to nodes, L/s). Temporal state is a registered
submodule (no function attrs). Serving resamples hourly rainfall to `serving.dt_minutes` in one adapter
(`app.api.inference.to_model_steps`).
**Graph/data I/O** — no pickle. `app/data/graph_io.py`: `save_graph/load_graph` ->
`data/graph/<city>.npz` (node_features raw SI + stats, edge_index, edge_attr, node_ids, lat, lon,
elevation_m, max_depth_m) + `<city>.json` metadata (display_name, center, data_source, n_nodes).
**SWMM dataset** — `data/swmm/<net>/graph.npz` (same schema) and `events.npz`:
`rain (S,T) mm/hr`, `head (S,T,N)`, `flow (S,T,E)`, `flood_depth (S,T,N)`, `split (S,)` in
{0 train,1 val,2 test} assigned per whole event, `swmm_wall_s (S,)` measured solver wall-clock.
**Results** — `results/{swmm_dataset,eval,benchmark}.json` with `hardware`, `date`, `n_events`.

## Workstreams (disjoint file ownership)
| ID | Owner scope | Files owned | Fixes (critic #) |
|----|-------------|-------------|------------------|
| A | ML core | `app/models/*`, `training/*` | 1,2,4,5,6,7,8,16-ML,19,20; ML-validity section |
| B | Real SWMM truth + honest benchmark | new `swmm/`, `scripts/gen_swmm_dataset.py`, `scripts/benchmark.py`, `results/` | "700x" claim, synthetic labels, units, event splits |
| C | API hardening | `app/main.py`, `app/api/*`, `app/utils/*`, `app/data/rainfall.py`, `app/config.py`, `tests/*` | 3,9-15,17(api),12,13, security API items |
| D | Ingest, DB, deploy, CI | `app/data/{graph_builder,swmm_parser,feature_engine,graph_io}.py`, `scripts/ingest_city.py`, `db/*`, `app/db/*`, `Dockerfile`, compose, railway/vercel, `requirements*.txt`, `.gitignore`, `LICENSE`, `.github/*` | 17,18,pickle,RLS,Docker,compose,deps |
| E | Dashboard honesty fixes (small) | `dashboard/src/*` | frontend #6 + disclaimer — deferred until C/A done |
| F | Docs/claims | `README.md`, `context.md`, `docs/*` | all fake claims — LAST, from `results/` |

## Waves
**Wave 1 (parallel):** A(code fixes against contract), B(SWMM dataset + timing harness),
C(API vs. contract with a tiny fake model in tests), D(ingest/db/deploy/CI).
**Wave 2:** A trains on B's data, compares to baselines (persistence, MLP w/o message passing,
linear), writes `results/eval.json`. B runs final benchmark (same hardware, same network,
equal-accuracy framing, warm-up excluded, batch=1 and batched). Integrate C+A end-to-end.
**Wave 3:** E + F; re-audit by the critic against the fixed tree; then `twin/` consumes
`scripts/export_twin_data.py` (real model output, same schema as today's stand-in).

## Gates
- G1: SWMM runs; >=300 events; timings recorded; dataset has non-degenerate flooding
  (flooded fraction strictly between 1% and 99%).
- G2: held-out-event metrics + baselines in `results/eval.json`; risk-head F1 reported with
  prevalence; trained-head sanity test passes (heads receive gradients).
- G3: `pytest` green offline (no real network calls); `/readyz` fails without model+graph;
  inference determinism test (two processes, same output).
- G4: Docker image builds slim CPU torch; compose valid; CI runs tests.
- G5: every README number maps to a `results/*.json` field; critic re-audit finds no
  critical items.

## Serving contract (train == serve), moved from README
* **Features** go to the model raw (SI units), as in training; the checkpoint owns its standardisation
  (`x_mean/x_std/x_log` buffers). `app/api/graph_store.py` does not normalise.
* **Time axis.** Trained on 20-minute steps, T = 24 (8 h). The API receives hourly rain and resamples it in one place,
  `app.api.inference.to_model_steps`: each hourly value is held over three 20-minute steps (volume preserving), the last
  24 steps are kept, shorter windows are left-padded with 0. Step and window come from the checkpoint's `serving` entry.
* **Checkpoint format** (`app/models/gnn.py: save_checkpoint / load_model`, loaded with `weights_only=True`): `arch`
  (`gnn` | `node_mlp`), `state_dict`, `config`, `rain_scale`, `metrics` (incl. `beats_baselines`), `data_hash`,
  `serving` (`dt_minutes`, `seq_len`), `extra`. Old checkpoints without `arch`/`serving` load as `gnn`, 20 min / 24 steps.
* **Status** (`model_status`): `unavailable`, `failed_sanity` (dry weather floods, or risk does not rise with rain; checked at
  startup), `underperforms_baseline`, `unvalidated`, `validated` (needs `metrics.beats_baselines`, computed from `results/eval.json`).
* **Threads / warm-up.** `TORCH_THREADS` (default `min(2, cores)`); `app.api.deps.warm_up_app` validates the checkpoint against
  every graph, caches static encodings and runs the sanity check.
* Regression tests: `tests/test_serving_contract.py`, `tests/test_floodresult.py`.
