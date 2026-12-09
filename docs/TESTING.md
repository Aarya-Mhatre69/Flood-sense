# Testing the whole system by hand

About 15 minutes. Start everything with:
```powershell
cd path\to\floodsense
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```
If a port is busy the script says so; pick others, e.g. `-ApiPort 8010 -TwinPort 5175`.

## 1. API (http://localhost:8000/docs)
- [ ] `GET /api/v1/readyz` → `ready: true`, `model_loaded: true`.
- [ ] `POST /api/v1/predict` with `{"city_name": "synthnet", "rainfall_mm_per_hour": 0}` → 0 flooded nodes, `model_status: validated`.
- [ ] Same with `50` → about 256 of 257 flooded.
- [ ] `POST /api/v1/flood-result` with the same body → JSON with `"schema": "floodresult/1"` and `provenance.synthetic_network: true`.
- [ ] `{"city_name": "navi_mumbai", ...}` → 404 "not registered" (there is no Navi Mumbai drainage data).

## 2. Dashboard (http://localhost:3000)
- [ ] First screen is a full-screen flood scene with a giant depth number (e.g. "1.98 m" at 45 mm/h) cut by the waterline. The panel at the bottom says "Synthetic test network" and shows the research-prototype disclaimer.
- [ ] Drag the "Set the rain" slider and release: the number, the water level, "Flooding" and "Critical" update. At 0 mm/h the number is "0 cm" and nothing floods.
- [ ] Scroll: How it works, drain map (open the scenario explorer on the right and run a sweep), Evidence, Plans, FAQ (each question opens), Footer. No console errors (F12), no sideways scrolling at 375 px wide.
- [ ] Evidence numbers match `results/eval.json` (F1 0.95, head error 0.45 m) and `results/steady_rain_check.json` (96 % agreement).

## 3. 3D twin (http://localhost:5174/?flood=1)
- [ ] City loads; credits visible at the bottom; "Heights estimated for 99.6%" chip visible.
- [ ] Flood panel opens, banner says SCENARIO DEMO. Water spreads; "Mass check" stays near 0 %.
- [ ] Data source → **Save current water**: a `floodresult_navi_mumbai_scenario_*.json` downloads (~1 MB).
- [ ] **Reset**, then **Open FloodResult file** and pick that file: the same water comes back, banner says LOADED RESULT.
- [ ] **Play**: simulation continues from it; banner returns to SCENARIO DEMO.
- [ ] **Ask FloodSense API**: message "FloodSense has no drainage network for navi_mumbai (it has: synthnet)". That refusal is correct.
- [ ] Open a FloodSense result for `synthnet` (save the `/flood-result` response from step 1 as a .json): it is refused as "for synthnet, not this map".
- [ ] Try Lite and Ultra in Controls → Quality; zoom out and in: buildings thin out smoothly with distance (no sudden pop).

## 4. Automated checks (optional)
```powershell
.venv-swmm\Scripts\python.exe -m pytest tests -q          # FloodSense: 93 tests
cd ..\citytwin\web; npm test; npm run build                  # CityTwin web: 89 tests
cd ..; python -m pytest tests/pipeline -q                    # CityTwin pipeline: 75 tests
```

Report anything that does not match, with a screenshot.
