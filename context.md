# FloodSense - Project Context

*Last updated: 2026-11-23 (serving-core fixes; every claim below maps to `results/*.json` or code in this repo)*

## What this is
A research prototype testing whether a learned surrogate can stand in for the EPA SWMM drainage simulator, with a
FastAPI service, a React dashboard, and a three.js 3D flood demo. See `README.md` for the measured results; this
file is working state for future sessions.

## Verified state
- **Ground truth**: real SWMM (pyswmm, engine 5.2.4) on a *synthetic* 257-node / 286-conduit network, 400 design
  storms, whole-event split 280/60/60 (`results/swmm_dataset.json`). No real Mumbai/BMC drainage data in the repo.
- **Training time axis**: 20-minute steps, T = 24 (`results/eval.json`: `time_stride 4`, `dt_minutes 20`).
- **Models** (`results/eval.json`, 60 test events): node MLP (no message passing) head RMSE 0.50 / flow NSE 0.92 /
  F1 0.93; ridge 0.76 / 0.76 / 0.90; GNN (hidden 32, 3 layers, 52,468 params, 40 epochs, 3 seeds) 0.45 / 0.88 / 0.95
  (PR-AUC 0.99). The GNN beats every baseline and beats the MLP on head, F1 and PR-AUC, but not on flow NSE, so it is
  not served (rule: win on every criterion). 7-epoch runs: `results/parts_gnn7/`.
- **Served model**: GNN (40 epochs, seed 2), chosen by `python -m training.select_serving` (rule and evidence in
  `results/serving_model.json`: beat all baselines, pass the rain gate, then most wins on head / NSE / F1 / PR-AUC /
  steady-rain agreement with SWMM; GNN 4 of 5). Installed as `data/graph/model_weights.pt`; candidates are
  `model_weights_gnn.pt` and `model_weights_mlp.pt` (`training.export_serving`). Steady rain vs SWMM:
  `results/steady_rain_check.json` (MLP false-floods at 20-30 mm/h). API latency 251 ms median (`results/serving_latency.json`).
- **Train == serve** (`tests/test_serving_contract.py`): raw features (no min-max in `graph_store`), hourly rain
  resampled to 20-min steps / 24-step window by `inference.to_model_steps`, served output equals the evaluation path,
  head >= invert, rain response monotone through the API (0 mm/hr -> 0 flooded nodes).
- **Latency** (`results/serving_latency.json`, `python -m training.bench_serving`): `/predict` cache miss median
  2.13 s before (GNN, 8 torch threads, no warm-up) -> 63 ms now (node MLP, `TORCH_THREADS` default 2, static cache,
  warm-up). Measured with another training job running; treat as noisy. SWMM itself is ~2 s per storm
  (`results/benchmark.json`); no speed-up over SWMM is demonstrated.
- **Tests**: `pytest tests -q` -> 80 passed (offline; artifact tests skip if `data/graph` / `data/swmm` are absent).
- **Builds**: `twin/` and `dashboard/` build. Neither verified end-to-end in a browser against a live API.

## Checkpoint contract
`save_checkpoint` / `load_model` in `app/models/gnn.py`: `arch`, `state_dict`, `config`, `rain_scale`, `metrics`
(`beats_baselines` drives `model_status`), `data_hash`, `serving` (`dt_minutes`, `seq_len`), `extra`; loaded with
`weights_only=True` (so only plain JSON-like values: cast versions with `str()`). Models expose `forward`, `run`,
`precompute_static`. Lifespan should call `app.api.deps.warm_up_app(app)` once models and graphs are loaded
(it also runs lazily on the first request as a safety net).

## Not verified
GitHub Actions CI, DB migrations on real Postgres, deployment, slowapi behind a proxy. (Docker build + container readyz checked 2026-11-24; /predict inside the container not exercised.)

## Known environment issue
numpy 2.x + torch 2.3.0: the numpy bridge is broken; code uses `app/models/tensor_compat.py`.
Use `numpy<2` (`.venv-swmm` has 1.26).

## Next steps
1. Finish the longer GNN run (`results/parts/log_gnn_v2_*`), re-run `training.evaluate --merge`; serve it only if it beats
   the MLP and passes the rain-response gate.
2. Stratify the event split by flood occurrence (test prevalence 32% vs val 7%); add calibration metrics.
3. Export real model output for the twin (`scripts/export_twin_data.py`, not yet written).
4. Real city data (BMC/OSM) if obtainable.

## Conventions
- No claim without a script-produced artifact in `results/`.
- Commit/push only when the user asks.
