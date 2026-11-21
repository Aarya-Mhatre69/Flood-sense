import * as THREE from "three";
import type { Dataset } from "./data";

/** World-space conventions: x = east, z = -north, y = up. */
export class World {
  readonly W = 100;                 // world units across (east-west)
  readonly H: number;               // north-south
  readonly YS = 0.045;              // metres -> world units (vertical exaggeration ~7x)
  readonly WATER_X = 2.6;           // extra exaggeration applied to flood depth
  readonly G: number;
  constructor(public ds: Dataset) {
    this.H = this.W * (ds.meta.size_km[1] / ds.meta.size_km[0]);
    this.G = ds.meta.grid;
  }
  x(u: number) { return (u - 0.5) * this.W; }
  z(v: number) { return -(v - 0.5) * this.H; }
  u(x: number) { return x / this.W + 0.5; }
  v(z: number) { return 0.5 - z / this.H; }

  /** bilinear terrain height in metres at (u,v) */
  heightM(u: number, v: number) {
    const G = this.G, h = this.ds.heights;
    const fx = Math.min(Math.max(u, 0), 1) * (G - 1), fy = Math.min(Math.max(v, 0), 1) * (G - 1);
    const x0 = Math.min(Math.floor(fx), G - 2), y0 = Math.min(Math.floor(fy), G - 2);
    const tx = fx - x0, ty = fy - y0;
    const a = h[y0 * G + x0], b = h[y0 * G + x0 + 1], c = h[(y0 + 1) * G + x0], d = h[(y0 + 1) * G + x0 + 1];
    return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
  }
  /** terrain surface y at world (x,z), never below sea level */
  surfaceY(x: number, z: number) {
    return Math.max(0, this.heightM(this.u(x), this.v(z))) * this.YS;
  }

  /** height texture (metres, half float) shared by terrain-aware shaders */
  makeHeightTexture() {
    const G = this.G, src = this.ds.heights;
    const data = new Uint16Array(G * G);
    for (let i = 0; i < data.length; i++) data[i] = THREE.DataUtils.toHalfFloat(src[i]);
    const t = new THREE.DataTexture(data, G, G, THREE.RedFormat, THREE.HalfFloatType);
    t.minFilter = t.magFilter = THREE.LinearFilter;
    t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
    t.needsUpdate = true;
    return t;
  }
}
