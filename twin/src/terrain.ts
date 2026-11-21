import * as THREE from "three";
import type { World } from "./world";

const S = 2048;

function hash(x: number, y: number) {
  let h = (x * 374761393 + y * 668265263) | 0;
  h = (h ^ (h >>> 13)) * 1274126177;
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const ss = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** Albedo + emissive (street grid, lit blocks) painted from the heightfield. */
function paint(world: World) {
  const albedo = document.createElement("canvas"), emis = document.createElement("canvas");
  albedo.width = albedo.height = emis.width = emis.height = S;
  const ca = albedo.getContext("2d")!, ce = emis.getContext("2d")!;
  const ia = ca.createImageData(S, S), ie = ce.createImageData(S, S);
  const ang = 0.38, cs = Math.cos(ang), sn = Math.sin(ang);
  for (let py = 0; py < S; py++) {
    for (let px = 0; px < S; px++) {
      const u = px / (S - 1), v = 1 - py / (S - 1);
      const h = world.heightM(u, v);
      const g = hash(px, py), p = (py * S + px) * 4;
      let r: number, gr: number, b: number, er = 0, eg = 0, eb = 0;
      if (h < 0) {                                   // sea floor
        const t = ss(-8, 0, h);
        r = mix(4, 10, t); gr = mix(12, 36, t); b = mix(24, 50, t);
      } else {
        const beach = 1 - ss(0.2, 1.4, h);
        const hill = ss(14, 70, h);
        const mang = ss(-0.1, 0.8, h) * (1 - ss(1.4, 3.2, h));
        // urban plain
        r = 40 + g * 10; gr = 43 + g * 10; b = 48 + g * 10;
        r = mix(r, 22, mang * 0.7); gr = mix(gr, 50, mang * 0.7); b = mix(b, 30, mang * 0.7);
        r = mix(r, 72, beach * 0.6); gr = mix(gr, 66, beach * 0.6); b = mix(b, 48, beach * 0.6);
        r = mix(r, 20 + g * 12, hill); gr = mix(gr, 40 + g * 18, hill); b = mix(b, 24 + g * 8, hill);
        // street grid on the plain, rotated to follow the coast
        const urban = (1 - ss(14, 30, h)) * ss(0.9, 1.6, h);
        if (urban > 0.05) {
          const X = (px * cs - py * sn) / 64, Y = (px * sn + py * cs) / 64;
          const fx = Math.abs(X - Math.round(X)) * 64, fy = Math.abs(Y - Math.round(Y)) * 64;
          const major = (Math.round(X) % 4 === 0 && fx < 1.8) || (Math.round(Y) % 4 === 0 && fy < 1.8);
          const minor = fx < 1.0 || fy < 1.0;
          if (major || minor) {
            const k = major ? 1 : 0.45;
            r = mix(r, 18, 0.7 * urban); gr = mix(gr, 20, 0.7 * urban); b = mix(b, 24, 0.7 * urban);
            er = 255 * 0.34 * k * urban; eg = 160 * 0.34 * k * urban; eb = 60 * 0.34 * k * urban;
          } else {
            const bid = hash(Math.floor(X + 500), Math.floor(Y + 500));
            if (bid > 0.45 && g > 0.9) { er = 255 * urban * 0.9; eg = 205 * urban * 0.9; eb = 140 * urban * 0.9; }
            else { er = (12 + bid * 40) * urban; eg = (16 + bid * 46) * urban; eb = (28 + bid * 70) * urban; }
          }
        }
      }
      ia.data[p] = r; ia.data[p + 1] = gr; ia.data[p + 2] = b; ia.data[p + 3] = 255;
      ie.data[p] = er; ie.data[p + 1] = eg; ie.data[p + 2] = eb; ie.data[p + 3] = 255;
    }
  }
  ca.putImageData(ia, 0, 0); ce.putImageData(ie, 0, 0);
  const mk = (c: HTMLCanvasElement) => {
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; t.generateMipmaps = true;
    t.minFilter = THREE.LinearMipmapLinearFilter;
    return t;
  };
  return { map: mk(albedo), emissiveMap: mk(emis) };
}

export function buildTerrain(world: World) {
  const G = world.G;
  const geo = new THREE.PlaneGeometry(world.W, world.H, G - 1, G - 1);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const uv = geo.attributes.uv as THREE.BufferAttribute;
  for (let k = 0; k < pos.count; k++) {
    const i = Math.round(uv.getX(k) * (G - 1)), j = Math.round(uv.getY(k) * (G - 1));
    pos.setY(k, world.ds.heights[j * G + i] * world.YS);
  }
  geo.computeVertexNormals();
  const { map, emissiveMap } = paint(world);
  const mat = new THREE.MeshStandardMaterial({
    map, emissiveMap, emissive: new THREE.Color(1, 1, 1), emissiveIntensity: 1.35,
    roughness: 0.92, metalness: 0.0,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.receiveShadow = false;
  return mesh;
}
