# Deploying FloodSense + CityTwin

One system on one domain: the browser loads the CityTwin 3D viewer (static files) and talks to the FloodSense API
under `/api` on the same origin, so the viewer's strict CSP (`connect-src 'self'`) holds and no CORS is needed.

```
browser ──https──> Caddy ──/api/*──> FloodSense API container (FastAPI + model files)
                     └──── /* ─────> CityTwin web/dist (static: HTML, JS, building + terrain tiles)
```

Files: [`deploy/compose.yml`](../deploy/compose.yml), [`deploy/Caddyfile`](../deploy/Caddyfile),
[`scripts/pack_artifacts.py`](../scripts/pack_artifacts.py), [`scripts/fetch_artifacts.py`](../scripts/fetch_artifacts.py).

## Blockers before going PUBLIC
* **Copernicus terrain licence.** CityTwin's `web/dist` includes the terrain tiles. Whether they may be redistributed
  is not confirmed (CityTwin `docs/RELEASE_CHECKLIST.md`). Until it is, run this only privately (localhost, a VPN, or
  behind a login). A release build refuses to run unless `CITYTWIN_TERRAIN_LICENCE_OK=1` is set by a person who checked.
* **Labels.** Every response and the viewer banner already say "research prototype / not a forecast"; keep them.
* Work through CityTwin `docs/RELEASE_CHECKLIST.md` (attribution, notices, headers).

## Local or private test (works today)
```powershell
cd ..\citytwin\web; npm ci; npm run build; cd ..\..\floodsense
docker compose -f deploy/compose.yml up -d --build
# open http://localhost/?flood=1 , then "Ask FloodSense API" in the flood panel
```
The API reads model and graph files from `data/graph` (mounted). Stop with `docker compose -f deploy/compose.yml down`.

## On a server (any VM with Docker)
1. Point a domain's DNS at the server.
2. Pack the model files on your machine: `python scripts/pack_artifacts.py`. Upload `dist/floodsense-artifacts.tar.gz`
   where the server can download it over https (e.g. a GitHub release asset) and note the printed sha256.
3. On the server: clone both repos side by side, build the viewer (`citytwin/web`: `npm ci && npm run build`), then
   ```bash
   cd floodsense
   SITE_ADDRESS=your.domain ARTIFACT_URL=https://... ARTIFACT_SHA256=<hash> docker compose -f deploy/compose.yml up -d --build
   ```
   Caddy gets an HTTPS certificate automatically. The API downloads, verifies and unpacks the artifacts on start.
4. Check `https://your.domain/api/v1/readyz` (200 = model and graphs loaded) and `https://your.domain/?flood=1`.

## What is served
* `data/graph/model_weights.pt`: the model for the synthetic network (`synthnet`), chosen by `training.select_serving`.
* `data/graph/<city>.model.pt`: a model for one real area, e.g. `navi_mumbai.model.pt`. A model is only ever used for
  the network it was trained on; other cities answer 503 "no model trained".
* `data/graph/<city>.npz` + `.json`: the drainage graph per city.

## Updating the model
Retrain (README "Run it"), run `python -m training.select_serving [--net <city>]`, repack, upload, restart with the new
`ARTIFACT_URL`/`ARTIFACT_SHA256`.

## Not done
* Not deployed anywhere yet; this setup has been run locally only (see the checks in docs/TESTING.md).
* No database is needed; Supabase (history) is optional and off unless `SUPABASE_URL` is set.
