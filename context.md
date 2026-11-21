# FloodSense — Project Context

*Last updated: 2026-11-20 (after backend remediation; every claim below maps to `results/*.json` or code in this repo)*

## What this is
A research prototype testing whether a GNN can stand in for the EPA SWMM drainage simulator, with a
FastAPI service, a React dashboard, and a three.js 3D flood demo. See `README.md` for the measured
results; this file is working state for future sessions.

## Verified state
- **Ground truth**: real SWMM (pyswmm, engine 5.2.4) on a *synthetic* 257-node / 286-conduit network,
  400 design storms, whole-event split 280/60/60 (`results/swmm_dataset.json`). No real Mumbai/BMC
  drainage data exists in the repo.
- **Model**: `app/models/gnn.py` FloodGNN (GATv2, hidden 32, 3 layers, 52,468 params), supervised
  (not physics-informed). Checkpoint `data/graph/model_weights.pt`, 7 epochs, 1 seed.
- **Result**: GNN LOSES to a node-wise MLP and ridge on held-out events (`results/eval.json`). Marked
  `beats_baselines: false` → API status `underperforms_baseline`.
- **Speed**: no speed-up demonstrated (`results/benchmark.json`: full trajectory ~19 s vs SWMM ~2 s).
- **API**: 50 offline tests pass (`pytest tests --ignore=tests/ml`); `tests/ml` passed (10) before the last
  `load_model` edit and was not re-run after.
- **Builds**: `twin/` and `dashboard/` build. Neither verified end-to-end in a browser against a live API.
- **Twin data**: procedural Navi Mumbai-inspired stand-in from `scripts/gen_navi_mumbai_demo.py`; labelled synthetic.

## Not verified
Docker build, GitHub Actions CI, DB migrations on real Postgres, dashboard vs live API, deployment, slowapi behind a proxy.

## Known environment issue
numpy 2.4.6 + torch 2.3.0: the numpy bridge is broken; code uses `app/utils/tensors.py` / `app/models/tensor_compat.py`.
Prefer `numpy<2`.

## Next steps
1. Retrain the GNN properly (more epochs, smaller batches, 3+ seeds, ideally GPU) and re-run `scripts/benchmark.py`; update README from results only.
2. Export real model output for the twin (`scripts/export_twin_data.py`, not yet written).
3. Run Docker/CI/migration checks; deploy; replace README with live URLs only once they exist.
4. Real city data (BMC/OSM) if obtainable.

## Conventions
- No claim without a script-produced artifact in `results/`.
- Commit/push only when the user asks.
