# FloodSense

An open research prototype that asks: **can a learned surrogate stand in for the EPA SWMM
drainage simulator?** Plus a 3D "flood twin" demo and a FastAPI service around the served model.

> **Status: experimental. Not for operational or safety use.**
> Every number below comes from a file in [`results/`](results/) produced by a script in this repo.
> Where a result is unflattering, it is reported as-is.

## What was actually measured

All figures: synthetic 257-node / 286-conduit network, 400 synthetic design storms simulated with the
real SWMM engine (pyswmm / SWMM 5.2.4), whole events split 280 train / 60 val / 60 test
(28 of the test events are storms more extreme than anything in training). Time axis for training and
evaluation: 20-minute steps, T = 24 steps (`time_stride 4` of the 5-minute SWMM output).
Hardware: Intel 12-logical-core Windows 11 laptop, CPU only. See
[`results/swmm_dataset.json`](results/swmm_dataset.json), [`results/eval.json`](results/eval.json),
[`results/benchmark.json`](results/benchmark.json), [`results/serving_latency.json`](results/serving_latency.json),
[`results/serving_model.json`](results/serving_model.json).

### Accuracy on held-out storms (60 test events)

| Model | Head RMSE (m) | Flow NSE | Flood F1 | Flood PR-AUC |
|---|---|---|---|---|
| **Node MLP, no message passing (3 seeds) - served** | **0.50** | **0.92** | **0.93** | **0.99** |
| Ridge regression | 0.76 | 0.76 | 0.90 | 0.98 |
| GNN, message passing off (1 seed) | 1.85 | 0.16 | 0.79 | 0.85 |
| GNN (1 seed) | 1.94 | 0.13 | 0.50 | 0.57 |
| Per-node mean | 1.94 | 0.23 | 0.46 | 0.37 |
| No rain response | 2.17 | -0.10 | 0.00 | 0.32 (= prevalence) |

**The GNN loses to simple baselines** and is about as accurate as predicting each node's average. It is
badly undertrained (7 epochs, one seed), so this is *not* evidence that GNNs cannot do this; it is evidence
that this GNN checkpoint is not good. No claim that message passing helps is supported.

**The API therefore serves the node MLP** (`data/graph/model_weights.pt`, `arch: node_mlp`), whose
`metrics.beats_baselines` is computed by `training/export_serving.py` from `results/eval.json`
(better than dry-state, per-node mean and ridge on head RMSE, flow NSE, flood F1 and PR-AUC). The GNN
checkpoint is kept at `data/graph/model_weights_gnn.pt` (set `MODEL_PATH` to serve it); the API labels it
`underperforms_baseline`, and the startup rain-response check labels it `failed_sanity` (mean node risk
0.017 at 0 mm/hr and 0.020 at 200 mm/hr: it barely reacts to rain; before the train/serve fixes it also
flooded 257/257 nodes at 0 mm/hr).

Served-model rain response (`results/serving_latency.json`, constant intensity for 8 h): 0 mm/hr -> 0 flooded
nodes; 10 -> 0; 25 -> 216; 50 -> 256 of 257. Beyond the training storms (peak 200 mm/hr, shaped hyetographs) a
constant 8-hour downpour is extrapolation: predicted depths reach 8 m at 200 mm/hr, above any node's
max depth, so treat large manual intensities as out of range.

Caveats: flood prevalence differs by split (train ~10%, val ~7%, test ~32%, extrapolation events ~55%),
so F1/PR-AUC are not comparable across splits. The dataset labels flooding at >0.001 m ponded depth; the
evaluation and serving use 0.01 m. The MLP is a per-node regressor on hand-built rain-history features;
it shares no information between nodes, so it will not transfer to a new network without retraining.

### Speed

| | Median |
|---|---|
| SWMM, one 8-hour storm on this network (live re-timing, n=5) | 1.97 s |
| GNN, one forward call (12-step window), 1 thread | 198 ms (`results/benchmark.json`) |
| API `POST /predict`, cache miss, before (GNN, 8 torch threads, no warm-up) | 2.13 s (p95 4.8 s; first call 1.77 s) |
| API `POST /predict`, cache miss, now (node MLP, 2 torch threads, warm) | 63 ms (p95 75 ms; model forward 23 ms; first call 0.28 s) |

The API rows are end-to-end HTTP through the test client on the same laptop while another training job
was running, so absolute values are noisy (`results/serving_latency.json` has p95 and the protocol).
SWMM is already fast on a network this small. **No speed-up over SWMM is demonstrated.** Earlier drafts
claimed "700x faster" and "<3 ms"; those were never measured and have been removed. A surrogate only pays off
on much larger networks, which this repo has not tested.

### Data limits
* No real Mumbai/Navi Mumbai drainage data is used. The 3D twin's city is a procedurally generated
  stand-in and is labelled **SYNTHETIC DEMO DATA** in the UI.
* Ground truth is SWMM on a synthetic network, not observed floods.
* Rainfall for the live API comes from Open-Meteo; the models were trained on synthetic design storms.

## Serving contract (train == serve)

* **Features** are fed to the model raw (SI units), exactly as in training. The checkpoint owns its
  standardisation (`x_mean/x_std/x_log` buffers). `app/api/graph_store.py` does not normalise.
* **Time axis.** The models were trained on 20-minute steps, T = 24 (8 h). The API receives hourly
  rainfall (12 hourly values from Open-Meteo, or a constant manual intensity) and resamples it in one
  place, `app.api.inference.to_model_steps`: each hourly mean intensity is held constant over its three
  20-minute sub-steps (volume preserving), the last 24 steps are kept, a shorter window is left-padded
  with 0. The step and window come from the checkpoint's `serving` entry.
* **Checkpoint format** (`app/models/gnn.py: save_checkpoint / load_model`, `weights_only=True`):
  `arch` (`gnn` | `node_mlp`), `state_dict`, `config`, `rain_scale`, `metrics` (incl. `beats_baselines`),
  `data_hash`, `serving` (`dt_minutes`, `seq_len`), `extra`. Old checkpoints without `arch`/`serving` load
  as `gnn` with 20 min / 24 steps. Model API: `forward(data, rain[T,N,1]) -> {hydraulic_head, flood_depth,
  flood_risk, edge_flow}`, plus `run(...)` (full sequence) and `precompute_static(data)`.
* **Status** (`model_status`): `unavailable`, `failed_sanity` (dry weather floods, or risk does not rise with
  rain; checked at startup), `underperforms_baseline`, `unvalidated`, `validated`.
* **Threads / warm-up.** `TORCH_THREADS` (default `min(2, cores)`) caps torch; `app.api.deps.warm_up_app`
  validates the checkpoint against every graph, caches static encodings and runs the sanity check.
* Regression tests: `tests/test_serving_contract.py` (served output equals the evaluation path, head >= invert,
  rain response monotone through the API, resampling).

## Components

| Path | What |
|---|---|
| `swmm/`, `scripts/gen_swmm_dataset.py` | Builds the network, runs real SWMM storms, writes `data/swmm/synthnet/` |
| `app/models/`, `training/` | GNN (GATv2, PyTorch Geometric), servable node MLP, baselines, metrics, training, export |
| `app/` | FastAPI service: `/api/v1/predict`, `/scenarios`, `/cities`, `/health`, `/readyz` |
| `dashboard/` | React + Mapbox dashboard with provenance/status banners |
| `twin/` | three.js + custom GLSL 3D flood twin (currently driven by stand-in data) |
| `scripts/benchmark.py`, `training/bench_serving.py` | SWMM-vs-model timing; API latency + rain response |
| `docs/BACKEND_PLAN.md` | Remediation plan and gates |

## Quick start

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest tests -q                       # API + data layer + ML (tests/ml is slow, ~2 min)
uvicorn app.main:app --reload         # needs data/graph/<city>.npz and a checkpoint
```

Regenerate results (long-running; needs `pip install pyswmm` in a separate env):
```bash
python scripts/gen_swmm_dataset.py --help
python -m training.evaluate --net synthnet --job baselines   # then gnn:gnn:0, mlp:0..2, --merge
python -m training.export_serving --net synthnet              # node MLP -> servable checkpoint
python -m training.bench_serving --label after                # -> results/serving_latency.json
```

3D twin: `cd twin && npm install && npm run dev`.

## API honesty features
Responses include `model_status`, a `disclaimer`, `degraded`, and the rainfall data's valid time. A rainfall
outage returns 503 rather than a silent zero. Model/graph files are loaded without pickle.

## Known gaps
* The GNN needs more training, multiple seeds and tuning before any fair comparison (a longer run is in progress).
* The served MLP is validated on one synthetic network only.
* `numpy 2.x` with `torch 2.3` breaks the tensor bridge (worked around in `app/models/tensor_compat.py`); use `numpy<2`.
* Docker image builds (1.6 GB) and the container serves `/readyz` with the node MLP (warm-up sanity ok) when `data/graph` is mounted; the image does not bundle the model. CI workflow and DB migrations have not been run.

## Contributing
Issues and PRs welcome. Any new number in docs must trace to a script output in `results/`.

## License
MIT. See [LICENSE](LICENSE).
