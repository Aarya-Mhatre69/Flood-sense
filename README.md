<div align="center">

# FloodSense

**See which storm drains will flood, before the rain arrives.**

A neural network that learns from a real drainage simulator (EPA SWMM) and predicts water depth at every manhole in a fraction of a second. It comes with a web API, a live dashboard and an animated flood scene.

[![ci](https://github.com/Aarya-Mhatre69/Flood-sense/actions/workflows/ci.yml/badge.svg)](https://github.com/Aarya-Mhatre69/Flood-sense/actions/workflows/ci.yml)
![license](https://img.shields.io/badge/license-MIT-0b8aa4)
![status](https://img.shields.io/badge/status-research%20prototype-e0a030)

<img src="docs/media/demo.gif" alt="The dashboard: dragging the rain slider raises the flood water and the predicted depth, then scrolling to the drain map" width="760">

</div>

> **Research prototype. Do not use it for real flood warnings or any safety decision.**
> Every number on this page comes from a file in [`results/`](results/) that a script in this repo produced. Where a result is bad, we say so.

## What you get

| | |
|---|---|
| **Per-drain forecast** | Enter a rainfall rate (mm/h). Get water level, flood depth, flood risk and pipe flow for every manhole. |
| **Live demo dashboard** | A full-screen flood scene where the water rises with the predicted peak level, a drain map coloured by risk, a scenario explorer (sweep 0 to 200 mm/h) and a risk timeline. |
| **Honest by design** | Every response carries `model_status`, a disclaimer and the rainfall source. A model that fails its checks is labelled, not hidden. If live rain data is down, you get an error, not a quiet zero. |
| **Model chosen by evidence** | A script, not a person, decides which trained model is served: it must beat every baseline, pass a rain check, and win more of five scores. |
| **Your own city** | Build an approximate drain network from OpenStreetMap roads and a terrain model, simulate storms, train, and the API serves a model per city. |
| **Deploy ready** | One domain with Caddy and Docker, artifacts fetched by checksum. See [`docs/DEPLOY.md`](docs/DEPLOY.md). |

## The idea in one minute

* Cities model their storm drains with **SWMM**, the US EPA's simulator. You give it rain; it tells you which manholes overflow. It is accurate, but each storm has to be run.
* FloodSense trains a **neural network on SWMM's answers**, so afterwards you can ask the network.
* We have **no real Mumbai drainage data**. So there is a **made-up test network** (257 manholes, 286 pipes), real SWMM run on **400 invented storms**, and a model trained on that. Everything measured below is about this synthetic network.

```
rain in (mm/hour) ──> model ──> for each manhole: water level, flood depth, flood risk, pipe flow
```

```mermaid
flowchart LR
  OSM["OpenStreetMap + terrain"] -.->|approximate network| SWMM
  SWMM["SWMM 5.2<br/>drain network"] -->|400 storms| TRAIN["training/<br/>GNN, MLP, baselines"]
  TRAIN -->|checkpoint + results/eval.json| SEL["select_serving<br/>(picks by evidence)"]
  SEL --> API["FastAPI<br/>/predict  /scenarios"]
  METEO["Open-Meteo rain"] -.->|live rain, real cities| API
  API --> DASH["React dashboard"]
```

## How good is it?

Trained on 280 storms, tuned on 60, tested on 60 the model had never seen (28 of those are bigger than any training storm). Lower "water-level error" is better; higher NSE, F1 and PR-AUC are better (1.0 is perfect).

| Model | Water-level error (m) | Flow NSE | Flood F1 | Flood PR-AUC |
|---|---|---|---|---|
| **Graph neural network (GNN), 3 seeds x 40 epochs, served** | **0.45** (±0.06) | 0.88 (±0.05) | **0.95** | **0.992** |
| Simple per-manhole network (MLP), 3 seeds | 0.50 | **0.92** | 0.93 | 0.986 |
| Ridge regression (a straight-line baseline) | 0.76 | 0.76 | 0.90 | 0.98 |
| Wider GNN (64 wide, 4 layers), 1 seed | 1.26 | 0.56 | 0.76 | 0.76 |
| GNN with message passing off, 1 seed x 7 epochs | 1.85 | 0.16 | 0.79 | 0.85 |
| "Always predict each manhole's average" | 1.94 | 0.23 | 0.46 | 0.37 |
| "Rain changes nothing" | 2.17 | -0.10 | 0.00 | 0.32 |

In plain words:
* The **GNN is the most accurate on water level and flood detection**. The simple network is still better on pipe flow and steadier across seeds.
* Against **real SWMM under steady rain**, the GNN agrees with SWMM (no flooding up to 30 mm/h, 96% agreement from 0 to 50 mm/h). The simple network raises false floods from 20 mm/h, which is why it is not the one served.
* **The served model is decided by a script** (`python -m training.select_serving`, result in `results/serving_model.json`). The GNN wins 4 of 5 scores.
* Both models learned this one network. Neither works on a new city without retraining.

Fine print: the share of flooded manholes differs between training (~10%), tuning (~7%) and test (~32%) storms, so flood scores are not comparable across those sets.

### Why flooding switches on suddenly

Move the rain slider and nothing floods until about 30 mm/h, then depth jumps. That is how this network behaves in the simulator too: in 8 hours of steady rain SWMM floods 0 of 257 manholes up to 30 mm/h, then 164 at 40 mm/h with a peak of 2.29 m, and 253 at 50 mm/h with 3.84 m. The pipes have spare capacity until they fill, then overflow everywhere at once. The model follows the same switch (0 flooded at 30, 17 at 32, 83 at 35, 239 at 40), but it **under-predicts the depth once flooding starts** (1.18 m at 40 mm/h and 2.14 m at 50 mm/h, against SWMM's 2.29 m and 3.84 m).

The "depth" is the water level above a manhole's rim in SWMM's pipe model. It is not the depth on a street, where water would spread out. Values in the tens of metres at 150 mm/h and above are simulator artefacts, not forecasts. Results at the cut-off are in `results/steady_rain_check.json`.

## Is it faster than SWMM?

On this small network, **no speed-up is shown**. SWMM already takes about 2 s per storm, and the served GNN answers an API call in about 250 ms (the simple network in about 63 ms). A surrogate only pays off on much bigger networks (a 1,045-node SWMM run takes 10 to 50 s), which we have not benchmarked against the model. An earlier draft claimed "700x faster"; that was never measured and was removed. Times are in `results/serving_latency.json`.

## A real area: Navi Mumbai (approximate)

`swmm/osm_network.py` infers a drain network from open data: drains follow OpenStreetMap main roads and mapped waterways, ground height comes from a terrain model, pipes are sized for a 50 mm/h design storm, and outfalls sit near the sea or on low ground. The result has **1,045 nodes and about 1,344 links**.

* It is an **approximation, not the real drainage system**. No tide, pumps, culverts or real pipe data.
* A 400-storm SWMM dataset for it is finished (`results/swmm_dataset_navi_mumbai.json`). A model for it is being trained, so the live API still serves the synthetic network until that passes the same selection checks.

## What is in the repo

| Folder | What it does |
|---|---|
| `swmm/`, `scripts/gen_swmm_dataset.py` | Builds drain networks (synthetic or from OpenStreetMap) and runs SWMM storms, with resumable saving |
| `app/models/`, `training/` | Models, baselines, training, scoring and model selection |
| `app/` | The web API (FastAPI) |
| `dashboard/` | The landing page and live demo (React, Vite, Tailwind) |
| `deploy/`, `docs/DEPLOY.md` | Docker and Caddy setup, artifact packing |
| `contracts/` | FloodResult v1, a JSON format for flood results (kept for compatibility, see [docs](docs/FLOOD_RESULT_CONTRACT.md)) |
| `twin/` | An older 3D demo on stand-in data |

### API

* `POST /api/v1/predict`: rain in, per-manhole results out.
* `POST /api/v1/scenarios`: try many rain levels at once.
* `GET /api/v1/cities`, `/health`, `/readyz`.
* `POST /api/v1/flood-result`: the same prediction in FloodResult format (legacy).

Interactive docs at `/docs` once the API is running. `model_status` is one of `validated`, `unvalidated`, `underperforms_baseline`, `failed_sanity`, `unavailable`.

## Run it

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest tests -q                       # all tests (the ML ones take ~1-2 min)
uvicorn app.main:app --reload         # API on http://localhost:8000 (needs data/graph/)
cd dashboard && npm install && npm run dev    # dashboard on http://localhost:3000
```

Manual test list: [`docs/TESTING.md`](docs/TESTING.md). With Docker (the image does not include the model files, so mount them):

```bash
docker build -t floodsense-api .
docker run -p 8000:8000 -v "$PWD/data/graph:/app/data/graph:ro" floodsense-api
```

Rebuild the results (slow, needs `pyswmm`):

```bash
python scripts/gen_swmm_dataset.py --help
python -m training.evaluate --net synthnet --job baselines   # then gnn:gnn:0..2 --epochs 40, mlp:0..2, --merge --epochs 40
python -m training.export_serving --net synthnet             # MLP candidate
python scripts/steady_rain_check.py                          # steady rain vs SWMM
python -m training.select_serving                            # picks and installs the served model
```

Re-record the GIF above (API and dashboard running, Chrome and ffmpeg installed): `cd dashboard && node scripts/record-demo.mjs`.

## Known gaps

* No real drainage data. Networks and storms are synthetic or approximate; the "truth" is SWMM, not observed floods.
* Steady rain is outside what the models were trained on. The model under-predicts depth once flooding starts, and above about 75 mm/h for 8 h it is far off (see "Why flooding switches on suddenly").
* Live rain comes from Open-Meteo, but the models were trained on invented design storms.
* Use `numpy<2` with `torch 2.3` (see `app/models/tensor_compat.py`).
* Not yet run for real: database migrations on Postgres, a live deployment.

Technical details (training and serving contract, checkpoint format): [`docs/BACKEND_PLAN.md`](docs/BACKEND_PLAN.md).

## Contributing

Pull requests are welcome, especially new cities, better evaluation and docs. See [CONTRIBUTING.md](CONTRIBUTING.md). If FloodSense is useful to you, a star helps others find it.

## Credits and licence

Rainfall: [Open-Meteo](https://open-meteo.com). Map data: OpenStreetMap contributors. Drainage simulation: [EPA SWMM](https://www.epa.gov/water-research/storm-water-management-model-swmm). Issues and pull requests are welcome; any new number in the docs must come from a script output in `results/`.

MIT. See [LICENSE](LICENSE).
