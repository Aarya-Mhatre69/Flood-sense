<div align="center">

# FloodSense

**See which storm drains will flood, before the rain arrives.**

A neural network learns from a real drainage simulator (EPA SWMM), then predicts water level at every manhole in a fraction of a second.

[![ci](https://github.com/Aarya-Mhatre69/Flood-sense/actions/workflows/ci.yml/badge.svg)](https://github.com/Aarya-Mhatre69/Flood-sense/actions/workflows/ci.yml)
![license](https://img.shields.io/badge/license-MIT-0b8aa4)
![status](https://img.shields.io/badge/status-research%20prototype-e0a030)

<img src="docs/media/demo.gif" alt="Dragging the rain slider raises the flood water and the predicted depth" width="760">

</div>

> **Research prototype. Do not use it for real flood warnings or safety decisions.**
> Every number here comes from a file in [`results/`](results/) made by a script in this repo.

## What it does

* **Forecast per drain.** Give it a rainfall rate (mm/h). It returns water level, flood depth, flood risk and pipe flow for every manhole.
* **Live dashboard.** A flood scene whose water rises with the prediction, a drain map coloured by risk, and a scenario explorer.
* **Honest labels.** Every answer says how far to trust it (`model_status`) and where the rain data came from.

## How it works

```
SWMM simulator ──400 storms──> train a neural network ──> FastAPI ──> React dashboard
```

We have no real Mumbai drainage data, so the main test network is **synthetic** (257 manholes) and the "truth" is SWMM, not observed floods. There is also an **approximate** Navi Mumbai network (1,045 manholes) built from OpenStreetMap and a terrain model.

## How good is it?

Tested on 60 storms the model had never seen (synthetic network):

| Model | Water-level error | Flood detection (F1) |
|---|---|---|
| **Graph neural network, served** | **0.45 m** | **0.95** |
| Simple per-manhole network | 0.50 m | 0.93 |
| Straight-line baseline (ridge) | 0.76 m | 0.90 |

Checked against SWMM under steady rain, it agrees on flooded or not for 96% of drains from 0 to 50 mm/h. It is **not faster than SWMM on this small network** (about 250 ms per call against about 2 s per storm); a speed-up would only matter on much bigger networks.

**Why flooding switches on suddenly:** in the simulator this network floods nothing up to 30 mm/h, then floods almost everywhere at 40 to 50 mm/h as the pipes fill. The model follows that switch but under-predicts depth once it starts (1.18 m against 2.29 m at 40 mm/h). The "depth" is water above the manhole rim, not street depth.

**Navi Mumbai is experimental.** Its model fits held-out storms well (flow NSE 0.96) but over-reports flooding at 20 to 40 mm/h compared with SWMM. It is opt-in (`?city=navi_mumbai`) and labelled approximate.

Full tables and all the weaker models: [`results/eval.json`](results/eval.json), [`results/eval_navi_mumbai.json`](results/eval_navi_mumbai.json), [`results/steady_rain_check.json`](results/steady_rain_check.json).

## Run it

```bash
pip install -r requirements.txt -r requirements-dev.txt
uvicorn app.main:app --reload                  # API on http://localhost:8000 (needs data/graph/)
cd dashboard && npm install && npm run dev     # dashboard on http://localhost:3000
```

Tests: `pytest tests -q`. Manual checks: [`docs/TESTING.md`](docs/TESTING.md). Deploying: [`docs/DEPLOY.md`](docs/DEPLOY.md).

The trained model files are not in git (they are large). Rebuild them with the scripts in `training/` and `scripts/`, or download a packed bundle as described in the deploy guide.

## API

* `POST /api/v1/predict`: rain in, per-manhole results out
* `POST /api/v1/scenarios`: many rain levels at once
* `GET /api/v1/cities`, `/health`, `/readyz`

Interactive docs at `/docs` while the API runs.

## Project layout

| Folder | Contents |
|---|---|
| `app/` | FastAPI service |
| `training/`, `swmm/`, `scripts/` | Models, SWMM network builders, dataset and evaluation scripts |
| `dashboard/` | React landing page and live demo |
| `results/` | Every measured result the docs quote |
| `docs/`, `deploy/` | Guides, Docker and Caddy setup |

## Known gaps

* No real drainage data and no observed floods: networks are synthetic or approximate.
* Models were trained on shaped storms; steady rain above about 75 mm/h is far outside that.
* Not deployed anywhere yet.

## Contributing

Pull requests are welcome, especially new cities and better evaluation. See [CONTRIBUTING.md](CONTRIBUTING.md). If this is useful to you, a star helps others find it.

## Credits and licence

Rain: [Open-Meteo](https://open-meteo.com). Map data: OpenStreetMap contributors. Simulator: [EPA SWMM](https://www.epa.gov/water-research/storm-water-management-model-swmm). MIT, see [LICENSE](LICENSE).
