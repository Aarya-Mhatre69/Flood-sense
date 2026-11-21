# FloodSense

An open research prototype that asks: **can a graph neural network stand in for the EPA SWMM
drainage simulator?** Plus a 3D "flood twin" demo and a FastAPI service around the model.

> **Status: experimental. Not for operational or safety use.**
> Every number below comes from a file in [`results/`](results/) produced by a script in this repo.
> Where a result is unflattering, it is reported as-is.

## What was actually measured

All figures: synthetic 257-node / 286-conduit network, 400 synthetic design storms simulated with the
real SWMM engine (pyswmm / SWMM 5.2.4), whole events split 280 train / 60 val / 60 test
(28 of the test events are storms more extreme than anything in training).
Hardware: Intel 12-logical-core Windows 11 laptop, CPU only. See
[`results/swmm_dataset.json`](results/swmm_dataset.json), [`results/eval.json`](results/eval.json),
[`results/benchmark.json`](results/benchmark.json).

### Accuracy on held-out storms (60 test events)

| Model | Head RMSE (m) | Flow NSE | Flood F1 | Flood PR-AUC |
|---|---|---|---|---|
| Node MLP, no message passing (3 seeds) | **0.50** | **0.92** | **0.93** | **0.99** |
| Ridge regression | 0.76 | 0.76 | 0.90 | 0.98 |
| GNN, message passing off (1 seed) | 1.86 | 0.16 | 0.79 | 0.85 |
| **GNN (1 seed)** | 1.94 | 0.13 | 0.51 | 0.57 |
| Per-node mean | 1.94 | 0.23 | 0.46 | 0.37 |
| No rain response | 2.17 | -0.10 | 0.00 | 0.32 (= prevalence) |

**The GNN currently loses to simple baselines**, and is about as accurate as predicting each node's
average. It is badly undertrained (7 epochs, one seed, time axis coarsened 4× to fit CPU budget), so
this is *not* evidence that GNNs cannot do this. It is evidence that this checkpoint is not good.
No claim that message passing helps is supported. The API reports this checkpoint as
`model_status: "underperforms_baseline"`.

Caveats: flood prevalence differs by split (train ~10%, val ~7%, test ~32%, extrapolation events ~55%),
so F1/PR-AUC are not comparable across splits. The dataset labels flooding at >0.001 m ponded depth; the
evaluation uses 0.01 m (`results/eval.json`).

### Speed

| | Median |
|---|---|
| SWMM, one 8-hour storm on this network (live re-timing, n=5) | 1.97 s |
| GNN, one forward call, 1 thread | 198 ms |
| GNN, full 96-step trajectory (96 forward calls) | ~19 s, i.e. **slower than SWMM** |

Per forward call the model is ~9.9� faster than one SWMM event, but a forward call uses a 12-step rain window and SWMM simulates 96 steps, so that figure is not like-for-like. Batched (8 graphs) the per-graph cost is ~145 ms. SWMM live re-timing (1.97 s) is used here; the figure recorded at dataset generation was 2.66 s under machine load.


SWMM is already fast on a network this small. **No speed-up over SWMM is demonstrated.** Earlier drafts
of this project claimed "700× faster" and "<3 ms"; those were never measured and have been removed.
A surrogate only pays off on much larger networks, which this repo has not tested.

### Data limits
* No real Mumbai/Navi Mumbai drainage data is used. The 3D twin's city is a procedurally generated
  stand-in and is labelled **SYNTHETIC DEMO DATA** in the UI.
* Ground truth is SWMM on a synthetic network, not observed floods.
* Rainfall for the live API comes from Open-Meteo; the model was trained on synthetic design storms.

## Components

| Path | What |
|---|---|
| `swmm/`, `scripts/gen_swmm_dataset.py` | Builds the network, runs real SWMM storms, writes `data/swmm/synthnet/` |
| `app/models/`, `training/` | GNN (GATv2, PyTorch Geometric), baselines, metrics, training |
| `app/` | FastAPI service: `/predict`, `/scenarios`, `/cities`, `/healthz`, `/readyz` |
| `dashboard/` | React + Mapbox dashboard with provenance/status banners |
| `twin/` | three.js + custom GLSL 3D flood twin (currently driven by stand-in data) |
| `scripts/benchmark.py` | SWMM-vs-model timing harness |
| `docs/BACKEND_PLAN.md` | Remediation plan and gates |

## Quick start

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest tests --ignore=tests/ml        # API + data layer, offline
uvicorn app.main:app --reload         # needs data/graph/<city>.npz and a checkpoint
```

Regenerate results (long-running; needs `pip install pyswmm` in a separate env):
```bash
python scripts/gen_swmm_dataset.py --help
python -m training.train --help
python scripts/benchmark.py --help
```

3D twin: `cd twin && npm install && npm run dev`.

## API honesty features
Responses include `model_status` (`unavailable` / `unvalidated` / `underperforms_baseline` / `validated`),
a `disclaimer`, `degraded`, and the rainfall data's valid time. A rainfall outage returns 503 rather than
a silent zero. Model/graph files are loaded without pickle.

## Known gaps
* GNN needs more training, multiple seeds and tuning before any fair comparison.
* `numpy 2.x` with `torch 2.3` breaks the tensor bridge in this dev environment (worked around in
  `app/utils/tensors.py`); use `numpy<2` where possible.
* Docker build, CI workflow, DB migrations and the dashboard against a live API have not been run end to end.

## Contributing
Issues and PRs welcome. Any new number in docs must trace to a script output in `results/`.

## License
MIT. See [LICENSE](LICENSE).
