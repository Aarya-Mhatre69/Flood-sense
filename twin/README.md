# FloodSense Twin

Cinematic 3D flood demo on a procedurally generated, Navi Mumbai-inspired city (three.js + custom GLSL, TypeScript, Vite). Uses synthetic stand-in data, not real drainage data or model output.
Rain, a rising-water shader, a glowing drainage network and a storm clock, all driven by
per-node predictions in the FloodSense schema (`hydraulic_head_m`, `flood_risk`, `flowrate_ls`).

```powershell
python ../scripts/gen_navi_mumbai_demo.py   # regenerate public/data/*
npm install
npm run dev                                  # http://localhost:5173
```

Useful URL params: `?skip=1` (skip intro), `?cam=free`, `?rain=120`.

> **Data honesty:** `public/data/` is a procedural stand-in (synthetic terrain, synthetic drains,
> heuristic surcharge). It is NOT SWMM and NOT trained-GNN output. Swap in a real export with the
> same schema (see `src/data.ts`) to make the twin model-driven.
