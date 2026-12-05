# FloodSense

**A research project that asks: can a small neural network predict urban drainage flooding as well as a real
drainage simulator?** It comes with a web API, a map dashboard and a 3D demo.

> **Experimental. Do not use it for real flood warnings or any safety decision.**
> Every number on this page comes from a file in [`results/`](results/) that a script in this repo produced.
> Where a result is bad, we say so.

## The idea in one minute

* Cities model their storm drains with **SWMM**, the US EPA's drainage simulator. You give it rain; it tells you
  which manholes overflow. It is accurate but has to be set up and run for each storm.
* FloodSense trains a **neural network on SWMM's answers**, so that afterwards you can ask the network instead.
* We do **not** have real Mumbai drainage data. So we built a **made-up test drainage network** (257 manholes, 286 pipes),
  ran real SWMM on it for **400 invented storms**, and trained on that. Everything below is about this synthetic network.

```
rain in (mm/hour) ──> model ──> for each manhole: water level, flood depth, flood risk, pipe flow
```

## How good is it?

We trained on 280 storms, tuned on 60 and tested on 60 the model had never seen (28 of those are bigger than any storm
in training). Lower "head error" is better; higher NSE / F1 / PR-AUC is better (1.0 is perfect).

| Model | Water-level error (m) | Flow NSE | Flood F1 | Flood PR-AUC |
|---|---|---|---|---|
| **Simple per-manhole network (MLP), 3 seeds: this is what the API serves** | **0.50** | **0.92** | **0.93** | **0.99** |
| Ridge regression (a straight-line baseline) | 0.76 | 0.76 | 0.90 | 0.98 |
| Graph neural network (GNN), message passing off | 1.85 | 0.16 | 0.79 | 0.85 |
| Graph neural network (GNN), 1 seed | 1.94 | 0.13 | 0.50 | 0.57 |
| "Always predict each manhole's average" | 1.94 | 0.23 | 0.46 | 0.37 |
| "Rain changes nothing" | 2.17 | -0.10 | 0.00 | 0.32 |

What this means, plainly:
* The **simple network wins** and beats the baselines, so the API serves it (`data/graph/model_weights.pt`).
* The fancier **graph neural network loses**, even to "predict the average". It was trained for only 7 epochs with
  one seed, so this says *this* GNN is bad, not that GNNs can't work. It is kept (`model_weights_gnn.pt`) and labelled
  as worse than baseline.
* The winner looks at each manhole on its own. It has learned this one network; it will **not** work on a new city
  without retraining.

How the served model reacts to steady rain for 8 hours (`results/serving_latency.json`): 0 mm/h → 0 of 257 manholes
flood; 10 → 0; 25 → 216; 50 → 256. Training storms peaked at 200 mm/h with realistic shapes, so very heavy steady rain is
outside what it learned (it predicts 8 m of water at 200 mm/h, which is not physical).

Fine print: the share of flooded manholes differs between the training (~10%), tuning (~7%) and test (~32%) storms, so
flood scores are not comparable across those sets. The dataset counts "flooded" above 0.001 m; scoring and the API use 0.01 m.

## Is it faster than SWMM?

**No speed-up is shown.** On a network this small SWMM is already quick:

| | Typical time |
|---|---|
| SWMM, one 8-hour storm | 1.97 s |
| API prediction now (simple network) | 63 ms (slowest 5%: 75 ms) |
| API prediction before the fixes (GNN) | 2.13 s |

The API times were measured on a laptop while another job was running, so treat them as rough. A surrogate model only
pays off on much bigger networks, which we have not tested. (Earlier drafts claimed "700x faster"; that was never measured
and has been removed.)

## What is in the repo

| Folder | What it does |
|---|---|
| `swmm/`, `scripts/gen_swmm_dataset.py` | Builds the test network and runs SWMM storms |
| `app/models/`, `training/` | The models, baselines, training and scoring |
| `app/` | The web API (FastAPI) |
| `dashboard/` | React map dashboard that shows predictions with warning banners |
| `twin/` | Older 3D demo on stand-in data (the real 3D city is the separate **CityTwin** repo) |
| `contracts/` | The **FloodResult** format: one shared JSON format for flood results ([docs](docs/FLOOD_RESULT_CONTRACT.md)) |
| `db/migrations/` | Optional Supabase tables (not required to run) |

### API endpoints
* `POST /api/v1/predict`: rain in, per-manhole results out.
* `POST /api/v1/flood-result`: the same prediction in the shared FloodResult format (used by CityTwin).
* `POST /api/v1/scenarios`: try many rain levels at once.
* `GET /api/v1/cities`, `/health`, `/readyz`.

Every response says how trustworthy it is: `model_status` (`validated`, `unvalidated`, `underperforms_baseline`,
`failed_sanity` or `unavailable`), a disclaimer, and where the rain came from. If live rain data is down, the API returns
an error instead of quietly using zero.

## Run it

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest tests -q                       # all tests (the ML ones take ~1-2 min)
uvicorn app.main:app --reload         # API on http://localhost:8000 (needs data/graph/)
cd dashboard && npm install && npm run dev
```

Everything at once (API + dashboard + the CityTwin 3D view, each in its own window; needs `../citytwin` next to this folder):
```powershell
powershell -ExecutionPolicy Bypass -File scriptsun_all.ps1
```
Then follow [`docs/TESTING.md`](docs/TESTING.md).

With Docker (the image does not include the model files, so mount them):
```bash
docker build -t floodsense-api .
docker run -p 8000:8000 -v "$PWD/data/graph:/app/data/graph:ro" floodsense-api
```

Rebuilding the results is slow and needs `pyswmm`:
```bash
python scripts/gen_swmm_dataset.py --help
python -m training.evaluate --net synthnet --job baselines   # then gnn:gnn:0, mlp:0..2, --merge
python -m training.export_serving --net synthnet
python -m training.bench_serving --label after
```

## Known gaps
* No real drainage data. The network and storms are synthetic; the "truth" is SWMM, not observed floods.
* The GNN needs proper training (more epochs, several seeds) before it can be compared fairly.
* Live rain comes from Open-Meteo, but the models were trained on invented design storms.
* Use `numpy<2` with `torch 2.3` (the old torch/numpy bridge is broken; see `app/models/tensor_compat.py`).
* Not yet run for real: database migrations on Postgres, a live deployment.

Technical details (training/serving contract, checkpoint format, thread settings): [`docs/BACKEND_PLAN.md`](docs/BACKEND_PLAN.md).

## Contributing
Issues and pull requests are welcome. Any new number in the docs must come from a script output in `results/`.

## License
MIT. See [LICENSE](LICENSE).
