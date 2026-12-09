# Handoff: read this first (new Claude thread)

You are joining a project that is already built and tested. This file is everything you need to continue without
the earlier conversation. Written 2026-12-09. Two Claude threads now work in parallel; their areas must not overlap.

## 0. The two threads
| Thread | Owns | Do not touch |
|---|---|---|
| **A: "model thread"** (the original, compute-heavy) | `swmm/`, `training/`, `scripts/gen_swmm_dataset.py`, `data/`, `results/*.json`, model selection and serving of checkpoints | `dashboard/`, `../citytwin/` |
| **B: "you"** (this handoff) | The user-facing parts, see section 5 (assigned task) | the files in the left column |

If you need a model result or an API change, ask the user to relay it to thread A. Do not retrain or regenerate data.
The user runs all `git commit` / `git push` themselves: give commands, never run them. Never edit git config.

## 1. The user's plan (decided 2026-12-09): two independent projects
1. **FloodSense** = a flood-FORECAST product: rain in (live forecast or typed) -> predicted flooding per manhole out,
   shown on a dashboard with a simple stylised, cartoon-like **motion graphic** of water rising in a city street scene
   (cool, light, NOT a 3D render), plus numbers.
2. **CityTwin** = a separate 3D "what would Navi Mumbai look like in a flood" simulation. It is improved on its own and
   is **no longer integrated with FloodSense** (no shared data format, no API calls). Do not merge them again.

## 2. Repos (both local, both on GitHub, user pushes)
* `C:\Users\aarya\OneDrive\Desktop\CODING\floodsense` (GitHub `Aarya-Mhatre69/Flood-sense`): Python/FastAPI backend, React
  dashboard, training code, results. This is the folder both threads work in.
* `C:\Users\aarya\OneDrive\Desktop\CODING\citytwin` (GitHub `Aarya-Mhatre69/citytwin`, private): Python data pipeline +
  TypeScript/Three.js viewer.
* `city-3D-reference` in the CODING folder: frozen snapshot. Never edit.
* Windows 11, PowerShell/Git Bash. FloodSense Python is in `.venv-swmm` (`.venv-swmm\Scripts\python.exe`).
  Disk C: is nearly full (watch free space before big writes; do not delete the user's files without asking).

## 3. Standing rules (the user cares about these)
* **Honesty:** every number in docs/UI must come from a file in `results/*.json` produced by a script. No unmeasured
  claims ("700x faster" was removed for this reason). If something is bad, say so. Everything is a research prototype,
  **not a flood warning**; that disclaimer must stay visible.
* **Privacy:** never put the user's name, email or local paths containing their username into files, requests or messages.
* Open data only; credit data in the UI. Nothing from employers' projects.
* **Do not publish the CityTwin terrain tiles** until the Copernicus licence is confirmed.
* Ask before: committing, pushing, creating accounts, deploying, installing software, deleting things.
* Keep replies short and plain. Use they/them for people unless told.
* The user does not know details of web tooling: explain simply, give copy-paste commands (one per code block, PowerShell).

## 4. What exists today (facts)
**FloodSense (backend, thread A's area, you only consume it)**
* SWMM 5.2 ground truth on a *synthetic* 257-node network (`synthnet`), 400 invented storms -> trained models.
  Real-area network work (Navi Mumbai, 1,045 nodes inferred from OSM roads + DEM, `swmm/osm_network.py`) is in
  progress in thread A; its dataset run crashed at storm 341/400 and is being redone with incremental saving. Until a Navi Mumbai
  model is installed, the API only knows `synthnet`.
* Served model for synthnet: GNN (40 epochs x 3 seeds, best on val): head RMSE 0.45 m, flow NSE 0.88, flood F1 0.95,
  PR-AUC 0.992 (`results/eval.json`). Chosen by `python -m training.select_serving` (`results/serving_model.json`).
  Against real SWMM under steady rain it floods nothing up to 30 mm/h like SWMM (`results/steady_rain_check.json`).
  Above 75 mm/h sustained it badly under-predicts ponded depth (out of training range).
* API (`app/`, FastAPI, run `uvicorn app.main:app --port 8000`; docs at `/docs`), base `/api/v1`:
  `POST /predict` `{city_name, rainfall_mm_per_hour | use_live_data(+lat,lon), ...}` -> per-node `depth_m`, `flood_risk`,
  `head_m`, `flow_ls`, plus `model_status`, `disclaimer`, `data_source`, `degraded`; `POST /scenarios` (several rain
  levels at once); `POST /flood-result` (same prediction in the "FloodResult v1" format; **now legacy**, keep working but
  the new dashboard should use `/predict` and `/scenarios`); `GET /cities`, `/cities/{name}`, `/health`, `/readyz`.
  `model_status` is one of `validated | unvalidated | underperforms_baseline | failed_sanity | unavailable`.
  A model is only used for the city it was trained on (per-city checkpoints `data/graph/<city>.model.pt`); other cities
  answer 503 "No model has been trained". Live rain comes from Open-Meteo (real-coordinate cities only; synthnet needs a
  typed rain value). Units: rain mm/h; depth metres; flow L/s.
* The model predicts depth at **manholes (nodes)**, with an assumed 8 h constant-rain window. It does NOT predict
  "mm of flood" as a city-wide number; do not invent one. Honest summaries available from the API: how many manholes
  flood, deepest depth, mean risk, per-node depth.
* Dashboard `dashboard/` (React 18 + Vite + Tailwind + Recharts + mapbox-gl): `App.jsx`, components `AlertBanner`,
  `FloodMap`, `SchematicMap`, `RainfallControl`, `RiskTimeline`, `ScenarioPanel`, `StatsBar`, `StatusBanners`; hooks
  `useFloodData`, `useScenarios`. It already shows the synthetic-network banner and warning banners. Dev: `cd dashboard;
  npm install; npm run dev` (port 3001, `VITE_API_URL=http://localhost:8000`, API needs `CORS_ORIGINS` for that origin).
* Run everything locally: `powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1` (starts API, dashboard and the
  CityTwin viewer in three windows). Manual test list: `docs/TESTING.md` (has some CityTwin-integration steps that become
  obsolete when you decouple; update them).
* Tests: `.venv-swmm\Scripts\python.exe -m pytest tests -q` -> 97 pass, 1 skipped. CI is green on both repos.
* Deployment is prepared (not deployed): `docs/DEPLOY.md`, `deploy/compose.yml` (Caddy + API on one domain; tested
  locally), `scripts/pack_artifacts.py`.

**CityTwin (3D viewer)**
* Open-data 3D model of Navi Mumbai (Vashi to Nerul, 22,716 buildings, ~5 x 7 km), Three.js, tiles produced by a Python
  pipeline (Overture + OSM + Copernicus DEM). Quality tiers lite/balanced/high/ultra; sun shadows on high/ultra; time of
  day; GPU shallow-water flood scenario (`web/src/sim/`, **uncalibrated**, labelled "SCENARIO DEMO, not a forecast").
  Tests: web 89 + pipeline 75. Demo video `docs/media/demo.mp4`. Details: its `README.md`, `docs/design.md`.
* Known weaknesses: 99.6% of building heights are estimated; flood scenario is not checked against any real event; no
  drains/pumps/sea walls; tested on one GPU (phones/integrated GPU only emulated).
* Coupling to remove when decoupling (all added for FloodSense integration): `web/src/contract/floodresult.ts` (+ tests),
  `web/src/sim/source.ts`, the "Data source" box in `web/src/sim/hud.ts` and its CSS, `loadDepth`/`loadExternal`/
  `markers`/`exportResult` in `web/src/sim/index.ts` and `gpuSolver.ts` (`LOAD_FRAG`), the `/api` proxy in
  `web/vite.config.ts`, README sections and the mermaid diagram that link to FloodSense. "Save/Open water" can stay if
  you want it, but without the FloodSense contract wording.

## 5. YOUR ASSIGNED TASK
The user will tell you which project you own in this thread. If they have not said, ask once: "Dashboard (FloodSense
cartoon UI) or CityTwin?" Then follow the matching plan. Do the first steps, then report briefly.

### 5A. If you own the FloodSense dashboard (recommended default)
Goal: a clear forecast dashboard + a simple animated graphic of flood hitting a city.
1. Read `dashboard/src/App.jsx`, the hooks and components; run the API + dashboard locally and see what exists.
2. Design the **cartoon flood scene** (a React component, SVG or canvas, no heavy libraries, runs on phones):
   * A stylised street cross-section / skyline with buildings, a road and a storm drain; rain streaks whose density follows
     the rain rate (mm/h); a water level that rises and falls with the predicted depth; calm, friendly flat colours.
   * Driven by real API output: rain (mm/h) in, predicted depth (cm) and number of flooded manholes out. Show the numbers next
     to it. Label it "Illustrative, not to scale" and keep the research-prototype disclaimer.
   * Use `/scenarios` to animate "if rain keeps going": e.g. a slider over 0-100 mm/h or a play button that steps through
     scenarios, with a small timeline of how many manholes flood.
   * Respect `model_status` (show the existing warning banners; if not `validated`, make that obvious).
3. Keep the existing map/schematic view; make the cartoon the hero of the page, the map secondary. Mobile friendly.
4. Add small component tests if the project has a test setup for the dashboard (it has none yet: keep it simple, or add
   vitest only if the user agrees); at minimum verify with a build (`npm run build`) and by driving the page in the browser
   tool (screenshot desktop and mobile).
5. Update `README.md` (FloodSense) so it describes FloodSense as a standalone forecast project, remove the "How the
   pieces fit" CityTwin diagram and the integration wording, and update `docs/TESTING.md` accordingly.
6. When a Navi Mumbai model appears in the API (`GET /api/v1/cities` lists `navi_mumbai` with `model_loaded: true`), make
   the dashboard use it by default and show a clear "approximate drain network, inferred from open data, not the real
   system" label (the API's `/cities` and responses already carry this: `data_source`, `synthetic`, display name).
7. Give the user commit/push commands at the end.

### 5B. If you own CityTwin
1. Decouple from FloodSense (list in section 4); delete the dead code and its tests, keep everything else green
   (`cd web; npm test; npm run build`; size budget must still pass). Update README and docs to say it is standalone.
2. Then pick accuracy work with the user. Candidates, most valuable first: real building heights (open global height
   datasets, check licences), real-event validation of the flood scenario (e.g. known waterlogging spots; no ground truth
   today), drainage/sea-level handling in the sim, real phone/integrated-GPU testing, deployment (blocked on the
   Copernicus terrain licence; see `docs/RELEASE_CHECKLIST.md`).
3. Give commit/push commands at the end.

## 6. Pointers
`README.md` (FloodSense), `context.md` (short running state), `docs/DEPLOY.md`, `docs/TESTING.md`, `docs/BACKEND_PLAN.md`
(serving contract), `docs/FLOOD_RESULT_CONTRACT.md` (legacy), `results/` (all measured numbers).
