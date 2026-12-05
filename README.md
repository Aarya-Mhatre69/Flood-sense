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

## How the pieces fit

```mermaid
flowchart LR
  subgraph FS["FloodSense (this repo)"]
    SWMM["SWMM 5.2 on a synthetic<br/>257-node network"] -->|400 storms| TRAIN["training/<br/>MLP, GNN, baselines"]
    TRAIN -->|checkpoint + results/eval.json| API["FastAPI<br/>/predict  /flood-result"]
    API --> DASH["React dashboard"]
    METEO["Open-Meteo rain"] -.->|live rain, real cities only| API
  end
  subgraph CT["CityTwin (separate repo)"]
    DATA["Overture + OSM + Copernicus DEM"] --> PIPE["pipeline/ (Python)<br/>heights, ground, tiles"]
    PIPE --> TILES["out/city/ tiles"]
    TILES --> WEB["3D viewer (Three.js)"]
    SIM["GPU flood scenario<br/>(uncalibrated)"] --> WEB
  end
  API ==>|"FloodResult v1 JSON<br/>(labels travel with the data)"| WEB
  SIM ==>|"FloodResult v1 (save / load)"| WEB
```
Thick arrows are the shared **FloodResult** format ([docs/FLOOD_RESULT_CONTRACT.md](docs/FLOOD_RESULT_CONTRACT.md)). The 3D viewer
refuses any result made for a different city, so today it shows FloodSense output only once a real Navi Mumbai network exists.

## How good is it?

We trained on 280 storms, tuned on 60 and tested on 60 the model had never seen (28 of those are bigger than any storm
in training). Lower "head error" is better; higher NSE / F1 / PR-AUC is better (1.0 is perfect).

| Model | Water-level error (m) | Flow NSE | Flood F1 | Flood PR-AUC |
|---|---|---|---|---|
| **Graph neural network (GNN), 3 seeds x 40 epochs: this is what the API serves** | **0.45** (±0.06) | 0.88 (±0.05) | **0.95** | **0.992** |
| Simple per-manhole network (MLP), 3 seeds | 0.50 | **0.92** | 0.93 | 0.986 |
| Ridge regression (a straight-line baseline) | 0.76 | 0.76 | 0.90 | 0.98 |
| Wider GNN (64 wide, 4 layers), 1 seed x 40 epochs | 1.26 | 0.56 | 0.76 | 0.76 |
| GNN with message passing off, 1 seed x 7 epochs | 1.85 | 0.16 | 0.79 | 0.85 |
| "Always predict each manhole's average" | 1.94 | 0.23 | 0.46 | 0.37 |
| "Rain changes nothing" | 2.17 | -0.10 | 0.00 | 0.32 |

What this means, plainly:
* Trained properly (40 epochs, 3 seeds), the **graph neural network is the most accurate on water level and flood
  detection**. The simple network is still better on pipe flow (NSE 0.92 vs 0.88) and steadier across seeds (GNN seeds
  range from 0.40 to 0.53 m water-level error).
* Under **steady rain**, checked against real SWMM, the GNN is right and the simple network is not: SWMM floods nothing up
  to 30 mm/h; the GNN agrees, the simple network raises false floods from 20 mm/h (details under "Known gaps").
* **Which model is served is decided by a script, not by hand** (`python -m training.select_serving`, result in
  `results/serving_model.json`). Both must beat every baseline and pass the startup rain check; then the one that wins more
  of five scores (the four above plus steady-rain agreement with SWMM) is served. The GNN wins 4 of 5, so
  `data/graph/model_weights.pt` is the best GNN seed (picked on tuning data, not test). The simple network stays available
  as `model_weights_mlp.pt` (`MODEL_PATH` to serve it).
* The earlier "GNN loses to everything" result came from 7 epochs of training; those runs are kept in `results/parts_gnn7/`.
* Both models have learned this one network; neither will work on a new city without retraining.


Fine print: the share of flooded manholes differs between the training (~10%), tuning (~7%) and test (~32%) storms, so
flood scores are not comparable across those sets. The dataset counts "flooded" above 0.001 m; scoring and the API use 0.01 m.

## Is it faster than SWMM?

**No speed-up is shown.** On a network this small SWMM is already quick:

| | Typical time |
|---|---|
| SWMM, one 8-hour storm | 1.97 s |
| API prediction now (GNN) | 251 ms (slowest 5%: 446 ms) |
| API prediction with the simple network | 63 ms (slowest 5%: 75 ms) |
| API prediction before the serving fixes (old GNN) | 2.13 s |

The API times are from `results/serving_latency.json` on a laptop (the simple-network run had another job running), so treat them as rough. A surrogate model only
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
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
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
python -m training.evaluate --net synthnet --job baselines   # then gnn:gnn:0..2 --epochs 40, mlp:0..2, --merge --epochs 40
python -m training.export_serving --net synthnet               # MLP candidate
python scripts/steady_rain_check.py                             # steady rain vs SWMM
python -m training.select_serving                               # picks and installs the served model
python -m training.bench_serving --label after
```

## Known gaps
* No real drainage data. The network and storms are synthetic; the "truth" is SWMM, not observed floods.
* Steady rain is outside what the models were trained on (shaped storms). Checked against real SWMM
  (`python scripts/steady_rain_check.py`, `results/steady_rain_check.json`, 8 h of constant rain): SWMM floods nothing up
  to 30 mm/h and 164 of 257 manholes at 40 mm/h. The served GNN gets this right (0 flooded up to 30 mm/h); the simple
  network raises false floods from 20 mm/h (143 at 20, 248 at 30), which is why it is no longer served. Above 75 mm/h for 8 h both badly underestimate
  SWMM's ponded depths (7 to 37 m, outside the training range).
* Live rain comes from Open-Meteo, but the models were trained on invented design storms.
* Use `numpy<2` with `torch 2.3` (the old torch/numpy bridge is broken; see `app/models/tensor_compat.py`).
* Not yet run for real: database migrations on Postgres, a live deployment.

Technical details (training/serving contract, checkpoint format, thread settings): [`docs/BACKEND_PLAN.md`](docs/BACKEND_PLAN.md).

## Contributing
Issues and pull requests are welcome. Any new number in the docs must come from a script output in `results/`.

## License
MIT. See [LICENSE](LICENSE).
