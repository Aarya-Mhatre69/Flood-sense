# Testing the whole system by hand

About 15 minutes. Start everything with:
```powershell
cd C:\Users\aarya\OneDrive\Desktop\CODING\floodsense
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```
If a port is busy the script says so; pick others, e.g. `-ApiPort 8010 -TwinPort 5175`.

## 1. API (http://localhost:8000/docs)
- [ ] `GET /api/v1/readyz` → `ready: true`, `model_loaded: true`.
- [ ] `POST /api/v1/predict` with `{"city_name": "synthnet", "rainfall_mm_per_hour": 0}` → 0 flooded nodes, `model_status: validated`.
- [ ] Same with `50` → about 256 of 257 flooded.
- [ ] `POST /api/v1/flood-result` with the same body → JSON with `"schema": "floodresult/1"` and `provenance.synthetic_network: true`.
- [ ] `{"city_name": "navi_mumbai", ...}` → 404 "not registered" (there is no Navi Mumbai drainage data).

## 2. Dashboard (http://localhost:3001)
- [ ] Orange banner says SYNTHETIC NETWORK; no CORS errors in the browser console (F12).
- [ ] Move the rainfall control: flooded count goes up with rain; 0 mm/h shows no flooding.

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
