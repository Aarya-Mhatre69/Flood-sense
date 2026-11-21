export interface Dataset {
  meta: {
    city: string; source: string; note: string; grid: number;
    size_km: [number, number];
    height_encoding: { offset_m: number; scale: number };
    inference_ms: number | null;
  };
  districts: { name: string; u: number; v: number }[];
  n: number;
  u: Float32Array; v: Float32Array; elev: Float32Array; cap: Float32Array;
  edges: Uint32Array;                 // flat pairs
  rains: number[];
  head: Float32Array[]; risk: Float32Array[]; flow: Float32Array[];   // [scenario][node]
  heights: Float32Array;              // G*G metres, row j = south->north
}

export async function loadDataset(base = import.meta.env.BASE_URL): Promise<Dataset> {
  const [json, bin] = await Promise.all([
    fetch(`${base}data/navi-mumbai.json`).then((r) => r.json()),
    fetch(`${base}data/heightmap.bin`).then((r) => r.arrayBuffer()),
  ]);
  const raw = new Uint16Array(bin);
  const enc = json.meta.height_encoding;
  const heights = new Float32Array(raw.length);
  for (let i = 0; i < raw.length; i++) heights[i] = raw[i] / enc.scale - enc.offset_m;
  const f = (a: number[]) => Float32Array.from(a);
  return {
    meta: json.meta,
    districts: json.districts,
    n: json.nodes.u.length,
    u: f(json.nodes.u), v: f(json.nodes.v), elev: f(json.nodes.elev), cap: f(json.nodes.cap),
    edges: Uint32Array.from(json.edges),
    rains: json.rains,
    head: json.scenarios.head.map(f),
    risk: json.scenarios.risk.map(f),
    flow: json.scenarios.flow.map(f),
    heights,
  };
}

/** Linear interpolation of per-node scenario arrays at an arbitrary rainfall. */
export function interpScenario(ds: Dataset, rain: number, out: { head: Float32Array; risk: Float32Array; flow: Float32Array }) {
  const r = ds.rains;
  const x = Math.min(Math.max(rain, r[0]), r[r.length - 1]);
  let k = 0;
  while (k < r.length - 2 && x > r[k + 1]) k++;
  const t = (x - r[k]) / (r[k + 1] - r[k]);
  for (let i = 0; i < ds.n; i++) {
    out.head[i] = ds.head[k][i] * (1 - t) + ds.head[k + 1][i] * t;
    out.risk[i] = ds.risk[k][i] * (1 - t) + ds.risk[k + 1][i] * t;
    out.flow[i] = ds.flow[k][i] * (1 - t) + ds.flow[k + 1][i] * t;
  }
}
