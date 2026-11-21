import * as THREE from "three";
import type { World } from "./world";

const K = 6;

/**
 * Turns per-node water-surface levels into a dense flood-depth grid.
 * Sparse inverse-distance weights are precomputed once, so each update is
 * ~G*G*K multiply-adds (a few ms) and the texture can follow the slider live.
 */
export class FloodField {
  readonly G: number;
  readonly depth: Float32Array;
  readonly texture: THREE.DataTexture;
  private half: Uint16Array;
  private idx: Int32Array;
  private wgt: Float32Array;
  private cov: Float32Array;
  private eIdw: Float32Array;
  private terr: Float32Array;
  private sea: Uint8Array;
  readonly cellKm2: number;

  constructor(private world: World) {
    const ds = world.ds, G = (this.G = world.G);
    this.depth = new Float32Array(G * G);
    this.half = new Uint16Array(G * G);
    this.idx = new Int32Array(G * G * K);
    this.wgt = new Float32Array(G * G * K);
    this.cov = new Float32Array(G * G);
    this.eIdw = new Float32Array(G * G);
    this.terr = ds.heights;
    this.sea = new Uint8Array(G * G);
    this.cellKm2 = (ds.meta.size_km[0] / (G - 1)) * (ds.meta.size_km[1] / (G - 1));

    // spatial hash of nodes
    const B = 48, buckets: number[][] = Array.from({ length: B * B }, () => []);
    for (let i = 0; i < ds.n; i++) {
      const bx = Math.min(B - 1, Math.floor(ds.u[i] * B)), by = Math.min(B - 1, Math.floor(ds.v[i] * B));
      buckets[by * B + bx].push(i);
    }
    const bd = new Float32Array(K), bi = new Int32Array(K);
    for (let j = 0; j < G; j++) {
      for (let i = 0; i < G; i++) {
        const u = i / (G - 1), v = j / (G - 1), c = j * G + i;
        this.sea[c] = this.terr[c] < 0.05 ? 1 : 0;
        bd.fill(1e9); bi.fill(-1);
        const bx = Math.min(B - 1, Math.floor(u * B)), by = Math.min(B - 1, Math.floor(v * B));
        for (let r = 2; r <= 6; r += 2) {
          for (let yy = Math.max(0, by - r); yy <= Math.min(B - 1, by + r); yy++)
            for (let xx = Math.max(0, bx - r); xx <= Math.min(B - 1, bx + r); xx++)
              for (const n of buckets[yy * B + xx]) {
                const d = (ds.u[n] - u) ** 2 + (ds.v[n] - v) ** 2;
                if (d < bd[K - 1]) {
                  let p = K - 1;
                  while (p > 0 && bd[p - 1] > d) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; }
                  bd[p] = d; bi[p] = n;
                }
              }
          if (bi[K - 1] >= 0) break;
        }
        let ws = 0;
        for (let k = 0; k < K; k++) {
          const w = bi[k] >= 0 ? 1 / (bd[k] + 2e-5) : 0;
          this.idx[c * K + k] = Math.max(bi[k], 0); this.wgt[c * K + k] = w; ws += w;
        }
        let e = 0;
        for (let k = 0; k < K; k++) { this.wgt[c * K + k] /= ws || 1; e += this.wgt[c * K + k] * ds.elev[this.idx[c * K + k]]; }
        this.eIdw[c] = e;
        this.cov[c] = Math.exp(-(bd[0] / (0.05 * 0.05)));
      }
    }
    this.texture = new THREE.DataTexture(this.half as unknown as BufferSource, G, G, THREE.RedFormat, THREE.HalfFloatType);
    this.texture.minFilter = this.texture.magFilter = THREE.LinearFilter;
    this.texture.wrapS = this.texture.wrapT = THREE.ClampToEdgeWrapping;
  }

  /**
   * surcharge = per-node water depth above ground (head - elevation, metres).
   * Ponding: the interpolated surcharge fills local lows (terrain below the
   * interpolated node-ground surface), and only where drains are surcharging.
   * returns { areaKm2, maxDepth }
   */
  update(surcharge: Float32Array) {
    const n = this.G * this.G;
    let cells = 0, maxD = 0;
    for (let c = 0; c < n; c++) {
      let d = 0;
      if (!this.sea[c]) {
        let s = 0;
        for (let k = 0; k < K; k++) s += this.wgt[c * K + k] * surcharge[this.idx[c * K + k]];
        const gate = Math.min(1, Math.max(0, s / 0.12));
        if (gate > 0) {
          const low = Math.min(1.2, this.eIdw[c] - this.terr[c]);
          d = Math.max(0, s + low) * gate * gate * (3 - 2 * gate) * this.cov[c];
        }
        if (d < 0.01) d = 0;
      }
      this.depth[c] = d;
      this.half[c] = THREE.DataUtils.toHalfFloat(d);
      if (d > 0.05) cells++;
      if (d > maxD) maxD = d;
    }
    this.texture.needsUpdate = true;
    return { areaKm2: cells * this.cellKm2, maxDepth: maxD };
  }

  depthAt(u: number, v: number) {
    const G = this.G;
    const i = Math.min(G - 1, Math.max(0, Math.round(u * (G - 1)))), j = Math.min(G - 1, Math.max(0, Math.round(v * (G - 1))));
    return this.depth[j * G + i];
  }
}
