# Testing the whole system by hand

About 15 minutes. Start the API and the dashboard in two terminals:
```powershell
uvicorn app.main:app --port 8000
```
```powershell
cd dashboard; npm install; npm run dev
```

## 1. API (http://localhost:8000/docs)
- [ ] `GET /api/v1/readyz` → `ready: true`, `model_loaded: true`.
- [ ] `POST /api/v1/predict` with `{"city_name": "synthnet", "rainfall_mm_per_hour": 0}` → 0 flooded nodes, `model_status: validated`.
- [ ] Same with `50` → about 256 of 257 flooded.
- [ ] `POST /api/v1/flood-result` with the same body → JSON with `"schema": "floodresult/1"` and `provenance.synthetic_network: true`.
- [ ] `GET /api/v1/cities` lists `synthnet` and `navi_mumbai`; `navi_mumbai` has `data_source: approximate_osm` and 1045 nodes.
- [ ] `{"city_name": "navi_mumbai", "rainfall_mm_per_hour": 0}` → 0 flooded nodes; an unknown city name → 404.

## 2. Dashboard (http://localhost:3000)
- [ ] First screen is a full-screen flood scene with a giant depth number (e.g. "1.98 m" at 45 mm/h) cut by the waterline. The panel at the bottom says "Synthetic test network" and shows the research-prototype disclaimer.
- [ ] Drag the "Set the rain" slider and release: the number, the water level, "Flooding" and "Critical" update. At 0 mm/h the number is "0 cm" and nothing floods.
- [ ] Scroll: How it works, drain map (open the scenario explorer on the right and run a sweep), Evidence, Plans, FAQ (each question opens), Footer. No console errors (F12), no sideways scrolling at 375 px wide.
- [ ] `http://localhost:3000/?city=navi_mumbai` shows the "Approximate drain network ... Experimental" note in the hero panel; with no `?city` the default is `synthnet`.
- [ ] Evidence numbers match `results/eval.json` (F1 0.95, head error 0.45 m) and `results/steady_rain_check.json` (96 % agreement).

## 3. Automated checks (optional)
```powershell
.venv-swmm\Scripts\python.exe -m pytest tests -q          
```

Report anything that does not match, with a screenshot.
