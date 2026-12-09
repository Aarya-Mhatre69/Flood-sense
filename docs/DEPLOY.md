# Deploying FloodSense

Two parts, hosted separately:

```
browser ──> Vercel (static React dashboard) ──VITE_API_URL──> API host (FastAPI + model files, Docker)
```

Vercel serves the dashboard. The API needs PyTorch and the model files, which do not fit Vercel's function size limit, so it runs as a Docker container on any host (Railway, Render, Fly.io or your own VM).

## 1. Pack the model files

Model files are not in git. On the machine that trained them:

```powershell
python scripts/pack_artifacts.py
```

Upload `dist/floodsense-artifacts.tar.gz` somewhere the API host can download over https (a GitHub release asset works) and note the printed sha256. The bundle holds, per city, `<city>.npz` + `<city>.json` (the drain graph) and the served model (`model_weights.pt` for `synthnet`, `<city>.model.pt` for others). A model is only used for the network it was trained on.

## 2. Deploy the API

Use the repo `Dockerfile`. On Render, create a **Blueprint** from the repo: `render.yaml` sets everything except the three values below, which you enter in the Render dashboard (`railway.toml` is the equivalent for Railway). The free plan has 512 MB of RAM and sleeps when idle, so the first request after a pause is slow. Variables:

| Variable | Value |
|---|---|
| `ENV` | `production` |
| `ARTIFACT_URL`, `ARTIFACT_SHA256` | the bundle from step 1 |
| `CORS_ORIGINS` | the Vercel dashboard origin, e.g. `https://your-app.vercel.app` |
| `TRUST_PROXY` | `1` (the host terminates TLS) |

On start the API downloads, verifies and unpacks the bundle. Check `https://<api-host>/api/v1/readyz`: 200 means model and graphs loaded. Keep one replica; rate limits live in process memory.

## 3. Deploy the dashboard on Vercel

Import the GitHub repo. `vercel.json` already sets the build (`cd dashboard && npm ci && npm run build`) and output (`dashboard/dist`). Add one environment variable:

* `VITE_API_URL` = `https://<api-host>` (no trailing slash). Production builds refuse to run without it.

Optional: `VITE_MAPBOX_TOKEN` (a public token) for the real map; without it the dashboard draws the schematic network.

## 4. Check it

Open the Vercel URL: the flood scene loads, the slider changes the number, and the drain map shows nodes. `?city=navi_mumbai` shows the approximate-network note.

## Self-host on one machine

```bash
cd dashboard && VITE_API_URL=https://your.domain npm ci && VITE_API_URL=https://your.domain npm run build && cd ..
SITE_ADDRESS=your.domain CITYTWIN_DIST=../dashboard/dist ARTIFACT_URL=https://... ARTIFACT_SHA256=<hash> docker compose -f deploy/compose.yml up -d --build
```

Caddy adds HTTPS, serves the built dashboard and proxies `/api` to the API container. (`CITYTWIN_DIST` is just the name of the folder variable in the compose file.)

## Updating a model

Retrain, run `python -m training.select_serving [--net <city>]`, repack, upload, and restart the API with the new `ARTIFACT_URL` and `ARTIFACT_SHA256`.

## Notes

* No database is needed. Supabase history is optional and off unless `SUPABASE_URL` is set.
* Keep the research-prototype and approximate-network labels; they are part of every response.
