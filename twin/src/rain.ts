import * as THREE from "three";
import type { WaterUniforms } from "./water";

const N = 30000;

const VERT = /* glsl */ `
  uniform float uTime, uIntensity;
  uniform vec3 uCenter, uBox;
  uniform vec2 uWind;
  attribute float aSeed, aEnd;
  varying float vA;
  void main(){
    vec3 base = position * uBox;
    float vel = 38.0 * (0.85 + 0.3*aSeed);
    base.y -= uTime * vel;
    vec3 rel = mod(base - uCenter + 0.5*uBox, uBox) - 0.5*uBox;
    vec3 w = uCenter + rel;
    vec3 dir = normalize(vec3(uWind.x, -1.0, uWind.y));
    w.xz += uWind * (rel.y / uBox.y) * 8.0;
    w -= aEnd * dir * (0.35 + 0.5*uIntensity);
    float keep = step(fract(aSeed*91.7), uIntensity);
    float edge = smoothstep(0.5, 0.35, abs(rel.y)/uBox.y) * smoothstep(0.5, 0.3, length(rel.xz)/uBox.x);
    vA = keep * edge * (0.04 + 0.10*(1.0-aEnd));
    vec4 mv = modelViewMatrix * vec4(w, 1.0);
    gl_Position = projectionMatrix * mv;
    if (keep < 0.5) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  }
`;
const FRAG = /* glsl */ `
  varying float vA;
  void main(){ gl_FragColor = vec4(vec3(0.62, 0.75, 0.95), vA); }
`;

export function buildRain(shared: WaterUniforms) {
  const pos = new Float32Array(N * 2 * 3), seed = new Float32Array(N * 2), end = new Float32Array(N * 2);
  for (let i = 0; i < N; i++) {
    const x = Math.random(), y = Math.random(), z = Math.random(), s = Math.random();
    for (let k = 0; k < 2; k++) {
      const o = (i * 2 + k);
      pos[o * 3] = x; pos[o * 3 + 1] = y; pos[o * 3 + 2] = z;
      seed[o] = s; end[o] = k;
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("aSeed", new THREE.BufferAttribute(seed, 1));
  g.setAttribute("aEnd", new THREE.BufferAttribute(end, 1));
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: shared.uTime, uIntensity: { value: 0 },
      uCenter: { value: new THREE.Vector3() }, uBox: { value: new THREE.Vector3(70, 40, 70) },
      uWind: { value: new THREE.Vector2(0.25, 0.1) },
    },
    vertexShader: VERT, fragmentShader: FRAG,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  const lines = new THREE.LineSegments(g, mat);
  lines.frustumCulled = false;
  lines.renderOrder = 6;
  return lines;
}
