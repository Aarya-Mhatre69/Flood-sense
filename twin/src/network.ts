import * as THREE from "three";
import type { World } from "./world";
import type { FloodField } from "./flood";
import type { WaterUniforms } from "./water";

const RISK_GLSL = /* glsl */ `
  vec3 riskRamp(float r){
    vec3 c0 = vec3(0.10,0.75,1.00), c1 = vec3(1.00,0.72,0.12), c2 = vec3(1.00,0.14,0.10);
    return r < 0.5 ? mix(c0, c1, r*2.0) : mix(c1, c2, (r-0.5)*2.0);
  }
`;

/** Drainage pipes as flowing light + nodes as risk-coloured beacons. */
export function buildNetwork(world: World, shared: WaterUniforms) {
  const ds = world.ds, n = ds.n, E = ds.edges.length / 2;

  const nodeY = (i: number) => Math.max(0, ds.elev[i]) * world.YS + 0.06;

  // ── pipes
  const pPos = new Float32Array(E * 2 * 3), aT = new Float32Array(E * 2), aSeed = new Float32Array(E * 2);
  const aRisk = new Float32Array(E * 2), aFlow = new Float32Array(E * 2);
  for (let e = 0; e < E; e++) {
    const a = ds.edges[e * 2], b = ds.edges[e * 2 + 1];
    // flow direction: high -> low
    const [s, t] = ds.elev[a] >= ds.elev[b] ? [a, b] : [b, a];
    const sd = Math.random();
    [[s, 0], [t, 1]].forEach(([nid, tt], k) => {
      const o = e * 2 + k;
      pPos[o * 3] = world.x(ds.u[nid]); pPos[o * 3 + 1] = nodeY(nid); pPos[o * 3 + 2] = world.z(ds.v[nid]);
      aT[o] = tt; aSeed[o] = sd;
    });
  }
  const pg = new THREE.BufferGeometry();
  pg.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
  pg.setAttribute("aT", new THREE.BufferAttribute(aT, 1));
  pg.setAttribute("aSeed", new THREE.BufferAttribute(aSeed, 1));
  const riskAttr = new THREE.BufferAttribute(aRisk, 1); riskAttr.setUsage(THREE.DynamicDrawUsage);
  const flowAttr = new THREE.BufferAttribute(aFlow, 1); flowAttr.setUsage(THREE.DynamicDrawUsage);
  pg.setAttribute("aRisk", riskAttr);
  pg.setAttribute("aFlow", flowAttr);
  const pipes = new THREE.LineSegments(pg, new THREE.ShaderMaterial({
    uniforms: { uTime: shared.uTime, uFogColor: shared.uFogColor, uFogDensity: shared.uFogDensity, uVis: { value: 1 } },
    vertexShader: /* glsl */ `
      attribute float aT, aSeed, aRisk, aFlow;
      varying float vT, vSeed, vRisk, vFlow; varying float vDist;
      void main(){
        vT = aT; vSeed = aSeed; vRisk = aRisk; vFlow = aFlow;
        vec4 mv = modelViewMatrix * vec4(position,1.0);
        vDist = length(mv.xyz);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: /* glsl */ `
      ${RISK_GLSL}
      uniform float uTime, uFogDensity, uVis; uniform vec3 uFogColor;
      varying float vT, vSeed, vRisk, vFlow, vDist;
      void main(){
        float speed = 0.25 + vFlow*0.012;
        float pulse = smoothstep(0.78, 1.0, fract(vT*2.0 - uTime*speed + vSeed*5.0));
        vec3 c = riskRamp(vRisk) * (0.28 + 0.9*vRisk + pulse*1.6);
        float fog = 1.0 - exp(-uFogDensity*uFogDensity*vDist*vDist);
        c = mix(c, uFogColor, fog);
        gl_FragColor = vec4(c, (0.55 + 0.45*pulse) * uVis);
      }`,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  }));
  pipes.renderOrder = 5;

  // ── nodes
  const nPos = new Float32Array(n * 3), nRisk = new Float32Array(n), nSeed = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    nPos[i * 3] = world.x(ds.u[i]); nPos[i * 3 + 1] = nodeY(i) + 0.02; nPos[i * 3 + 2] = world.z(ds.v[i]);
    nSeed[i] = Math.random();
  }
  const ng = new THREE.BufferGeometry();
  ng.setAttribute("position", new THREE.BufferAttribute(nPos, 3));
  const nRiskAttr = new THREE.BufferAttribute(nRisk, 1); nRiskAttr.setUsage(THREE.DynamicDrawUsage);
  ng.setAttribute("aRisk", nRiskAttr);
  ng.setAttribute("aSeed", new THREE.BufferAttribute(nSeed, 1));
  const nodes = new THREE.Points(ng, new THREE.ShaderMaterial({
    uniforms: {
      uTime: shared.uTime, uPx: { value: 600 }, uFogColor: shared.uFogColor, uFogDensity: shared.uFogDensity, uVis: { value: 1 },
    },
    vertexShader: /* glsl */ `
      attribute float aRisk, aSeed; uniform float uPx, uTime;
      varying float vRisk, vDist, vSeed;
      void main(){
        vRisk = aRisk; vSeed = aSeed;
        vec4 mv = modelViewMatrix * vec4(position,1.0);
        vDist = length(mv.xyz);
        float pulse = 1.0 + step(0.75, aRisk) * 0.45 * sin(uTime*5.0 + aSeed*20.0);
        gl_PointSize = clamp((0.09 + 0.34*aRisk) * pulse * uPx / -mv.z, 1.5, 48.0);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: /* glsl */ `
      ${RISK_GLSL}
      uniform float uFogDensity, uVis; uniform vec3 uFogColor;
      varying float vRisk, vDist, vSeed;
      void main(){
        float d = length(gl_PointCoord - 0.5) * 2.0;
        if (d > 1.0) discard;
        float core = smoothstep(1.0, 0.0, d);
        vec3 c = riskRamp(vRisk) * (0.35 + 1.2*vRisk) * (core*core + 0.1);
        float fog = 1.0 - exp(-uFogDensity*uFogDensity*vDist*vDist);
        c = mix(c, uFogColor, fog);
        gl_FragColor = vec4(c, core * (0.35 + 0.65*vRisk + 0.15) * uVis);
      }`,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  }));
  nodes.renderOrder = 7;
  nodes.frustumCulled = false;

  const group = new THREE.Group();
  group.add(pipes, nodes);

  return {
    group,
    setVisible(v: boolean) { group.visible = v; },
    setPixelScale(px: number) { (nodes.material as THREE.ShaderMaterial).uniforms.uPx.value = px; },
    update(risk: Float32Array, flow: Float32Array) {
      for (let i = 0; i < n; i++) nRisk[i] = risk[i];
      nRiskAttr.needsUpdate = true;
      for (let e = 0; e < E; e++) {
        const a = ds.edges[e * 2], b = ds.edges[e * 2 + 1];
        const r = Math.max(risk[a], risk[b]), f = (flow[a] + flow[b]) * 0.5;
        aRisk[e * 2] = aRisk[e * 2 + 1] = r;
        aFlow[e * 2] = aFlow[e * 2 + 1] = f;
      }
      riskAttr.needsUpdate = true; flowAttr.needsUpdate = true;
    },
  };
}

/** Thousands of window lights; they turn alarm-red when the water reaches them. */
export function buildCityLights(world: World, flood: FloodField, shared: WaterUniforms) {
  const ds = world.ds, pts: number[] = [], seeds: number[] = [], uvs: number[] = [];
  let tries = 0;
  // deterministic LCG so reloads look identical
  let s = 12345; const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  while (pts.length / 3 < 9000 && tries++ < 400000) {
    const u = rnd() * 0.9 + 0.05, v = rnd() * 0.9 + 0.05, h = world.heightM(u, v);
    if (h < 1.1 || h > 26) continue;
    // clustered density: favour places near nodes' sectors via cheap noise
    const dn = Math.sin(u * 61 + 1.7) * Math.sin(v * 47 + 0.3) + Math.sin(u * 23 - v * 31);
    if (dn < -0.2 && rnd() < 0.8) continue;
    pts.push(world.x(u), h * world.YS + 0.03 + rnd() * 0.05, world.z(v));
    seeds.push(rnd()); uvs.push(u, v);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
  g.setAttribute("aSeed", new THREE.Float32BufferAttribute(seeds, 1));
  g.setAttribute("aUv", new THREE.Float32BufferAttribute(uvs, 2));
  const m = new THREE.ShaderMaterial({
    uniforms: {
      uTime: shared.uTime, uPx: { value: 600 }, uDepthTex: { value: flood.texture },
      uFogColor: shared.uFogColor, uFogDensity: shared.uFogDensity,
    },
    vertexShader: /* glsl */ `
      attribute float aSeed; attribute vec2 aUv;
      uniform float uPx, uTime; uniform sampler2D uDepthTex;
      varying float vSeed, vFlood, vDist;
      void main(){
        vSeed = aSeed;
        vFlood = smoothstep(0.05, 0.5, texture2D(uDepthTex, aUv).r);
        vec4 mv = modelViewMatrix * vec4(position,1.0);
        vDist = length(mv.xyz);
        float tw = 0.85 + 0.15*sin(uTime*(1.0+aSeed*3.0) + aSeed*40.0);
        gl_PointSize = clamp((0.055 + 0.04*aSeed) * tw * uPx / -mv.z, 1.0, 7.0);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: /* glsl */ `
      uniform float uFogDensity, uTime; uniform vec3 uFogColor;
      varying float vSeed, vFlood, vDist;
      void main(){
        float d = length(gl_PointCoord - 0.5) * 2.0;
        if (d > 1.0) discard;
        vec3 warm = mix(vec3(1.0,0.78,0.45), vec3(0.75,0.85,1.0), step(0.85, vSeed));
        vec3 alarm = vec3(1.0, 0.18, 0.10) * (0.9 + 0.5*sin(uTime*6.0 + vSeed*30.0));
        vec3 c = mix(warm, alarm, vFlood) * (1.0 - d*d) * 1.2;
        float fog = 1.0 - exp(-uFogDensity*uFogDensity*vDist*vDist);
        c = mix(c, uFogColor, fog);
        gl_FragColor = vec4(c, 0.85 - d*0.5);
      }`,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  const p = new THREE.Points(g, m);
  p.renderOrder = 4;
  p.frustumCulled = false;
  return { points: p, setPixelScale(px: number) { m.uniforms.uPx.value = px; } };
}
