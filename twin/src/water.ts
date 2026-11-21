import * as THREE from "three";
import type { World } from "./world";
import type { FloodField } from "./flood";

const COMMON_FRAG = /* glsl */ `
  uniform float uTime, uRain, uFlash;
  uniform vec3 uMoonDir, uFogColor;
  uniform float uFogDensity;
  uniform sampler2D uHeightTex;
  uniform vec2 uWorld;           // W, H
  varying vec3 vWorld;

  float h21(vec2 p){ p = fract(p*vec2(123.34, 456.21)); p += dot(p, p+45.32); return fract(p.x*p.y); }
  float vn(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f);
    return mix(mix(h21(i),h21(i+vec2(1,0)),f.x), mix(h21(i+vec2(0,1)),h21(i+vec2(1,1)),f.x), f.y); }
  float wave(vec2 p, float t, float rough){
    float a = vn(p*0.9 + vec2(t*0.12, t*0.07)) * 0.6;
    a += vn(p*2.3 - vec2(t*0.19, t*0.11)) * 0.3;
    a += vn(p*6.1 + vec2(t*0.31, -t*0.23)) * (0.12 + rough*0.25);
    return a;
  }
  vec3 skyCol(vec3 r){
    float y = clamp(r.y, 0., 1.);
    vec3 c = mix(vec3(0.07,0.10,0.17), vec3(0.012,0.02,0.05), pow(y, 0.5));
    c += vec3(0.5,0.6,0.8) * uFlash * 0.7;
    return c;
  }
  // concentric rain-drop ripples
  float ripples(vec2 p, float t, float amt){
    float acc = 0.;
    for (int i = 0; i < 2; i++){
      float sc = i == 0 ? 6.5 : 10.5;
      vec2 q = p*sc + float(i)*17.3;
      vec2 id = floor(q), f = fract(q) - 0.5;
      float rnd = h21(id), rnd2 = h21(id + 9.1);
      float ph = fract(t*(0.9 + rnd*0.6) + rnd2);
      float ring = smoothstep(0.05, 0.0, abs(length(f) - ph*0.5)) * (1. - ph);
      acc += ring * step(rnd, amt);
    }
    return acc;
  }
  vec3 shade(vec2 p, float depth, float sea, float hT){
    float rough = uRain;
    float e = 0.04;
    float h0 = wave(p, uTime, rough);
    float hx = wave(p + vec2(e,0.), uTime, rough);
    float hz = wave(p + vec2(0.,e), uTime, rough);
    float rp = ripples(p, uTime, uRain*0.9);
    vec3 n = normalize(vec3((h0-hx)*(0.9+rough*1.2) - rp*0.12, 1.0, (h0-hz)*(0.9+rough*1.2) + rp*0.08));
    vec3 V = normalize(cameraPosition - vWorld);
    float F = 0.03 + 0.97*pow(1. - max(dot(n, V), 0.), 5.);
    vec3 R = reflect(-V, n);
    vec3 refl = skyCol(R) * 1.4;
    float spec = pow(max(dot(R, uMoonDir), 0.), 220.) * 6.0 + pow(max(dot(R, uMoonDir), 0.), 18.) * 0.35;
    vec3 body;
    if (sea > 0.5){
      float dd = smoothstep(0.0, 6.0, -hT);
      body = mix(vec3(0.03,0.13,0.17), vec3(0.01,0.045,0.08), dd);
    } else {
      float dm = smoothstep(0.02, 1.4, depth);
      body = mix(vec3(0.11,0.10,0.07), vec3(0.03,0.10,0.12), smoothstep(0.0,0.35,depth));
      body = mix(body, vec3(0.02,0.08,0.11), dm);
    }
    vec3 col = mix(body, refl, F) + vec3(0.8,0.9,1.0) * spec;
    col += rp * vec3(0.5,0.65,0.8) * 0.18 * (0.3 + uRain);
    return col;
  }
`;

const FLOOD_VERT = /* glsl */ `
  uniform sampler2D uDepthTex, uHeightTex;
  uniform vec2 uWorld;
  uniform float uYS, uWX;
  varying vec3 vWorld; varying vec2 vUv;
  void main(){
    vUv = uv;
    float h = texture2D(uHeightTex, uv).r;
    float d = texture2D(uDepthTex, uv).r;
    vec3 p = position;
    p.y = max(h, 0.0)*uYS + d*uYS*uWX + step(0.01, d)*0.012;
    vec4 w = modelMatrix * vec4(p, 1.0);
    vWorld = w.xyz;
    gl_Position = projectionMatrix * viewMatrix * w;
  }
`;

const FLOOD_FRAG = /* glsl */ `
  ${COMMON_FRAG}
  uniform sampler2D uDepthTex;
  varying vec2 vUv;
  void main(){
    float d = texture2D(uDepthTex, vUv).r;
    if (d < 0.012) discard;
    vec3 col = shade(vWorld.xz, d, 0.0, 0.0);
    float foam = smoothstep(0.10, 0.0, d) * (0.45 + 0.55*vn(vWorld.xz*7. + uTime*0.4));
    col += vec3(0.55,0.62,0.66) * foam * 0.3;
    // warning glow where it is deep: gives bloom something to chew on
    float deep = smoothstep(0.5, 1.5, d);
    col += vec3(0.9,0.22,0.12) * deep * (0.18 + 0.1*sin(uTime*3.0 + vWorld.x*0.2));
    // faint self-glow so flood extent reads clearly against the dark city (and blooms)
    col += vec3(0.04,0.30,0.42) * smoothstep(0.03, 0.5, d) * (0.30 + 0.25*vn(vWorld.xz*3.0 + uTime*0.15));
    col += vec3(0.30,0.65,0.85) * smoothstep(0.35, 0.0, d) * smoothstep(0.012, 0.05, d) * 0.35;   // lit shoreline
    float alpha = smoothstep(0.012, 0.12, d) * (0.72 + 0.25*smoothstep(0.1, 1.0, d));
    float fog = 1. - exp(-uFogDensity*uFogDensity * dot(vWorld-cameraPosition, vWorld-cameraPosition));
    col = mix(col, uFogColor, fog);
    gl_FragColor = vec4(col, alpha);
  }
`;

const SEA_VERT = /* glsl */ `
  varying vec3 vWorld;
  uniform float uTide;
  void main(){
    vec4 w = modelMatrix * vec4(position.x, uTide, position.z, 1.0);
    vWorld = w.xyz;
    gl_Position = projectionMatrix * viewMatrix * w;
  }
`;

const SEA_FRAG = /* glsl */ `
  ${COMMON_FRAG}
  uniform float uYS;
  void main(){
    vec2 tuv = vec2(vWorld.x/uWorld.x + 0.5, 0.5 - vWorld.z/uWorld.y);
    float hT = texture2D(uHeightTex, tuv).r;
    vec3 col = shade(vWorld.xz, 1.0, 1.0, hT);
    float inside = step(0.0, tuv.x) * step(tuv.x, 1.0) * step(0.0, tuv.y) * step(tuv.y, 1.0);
    float shore = smoothstep(0.7, -0.4, hT) * smoothstep(-1.2, 0.0, hT) * inside;
    float fm = vn(vWorld.xz*5. + uTime*0.35) * vn(vWorld.xz*11. - uTime*0.2);
    col += vec3(0.6,0.7,0.75) * shore * (0.25 + fm*1.2) * 0.6;
    float fog = 1. - exp(-uFogDensity*uFogDensity * dot(vWorld-cameraPosition, vWorld-cameraPosition));
    col = mix(col, uFogColor, fog);
    gl_FragColor = vec4(col, 0.94);
  }
`;

export interface WaterUniforms { [k: string]: THREE.IUniform }

export function buildWater(world: World, flood: FloodField, heightTex: THREE.Texture, shared: WaterUniforms) {
  const G = world.G;
  const geo = new THREE.PlaneGeometry(world.W, world.H, G - 1, G - 1);
  geo.rotateX(-Math.PI / 2);

  const floodMat = new THREE.ShaderMaterial({
    uniforms: {
      ...shared,
      uDepthTex: { value: flood.texture },
      uHeightTex: { value: heightTex },
      uWorld: { value: new THREE.Vector2(world.W, world.H) },
      uYS: { value: world.YS }, uWX: { value: world.WATER_X },
    },
    vertexShader: FLOOD_VERT, fragmentShader: FLOOD_FRAG,
    transparent: true, depthWrite: false,
  });
  const floodMesh = new THREE.Mesh(geo, floodMat);
  floodMesh.renderOrder = 3;

  const seaMat = new THREE.ShaderMaterial({
    uniforms: {
      ...shared,
      uHeightTex: { value: heightTex },
      uWorld: { value: new THREE.Vector2(world.W, world.H) },
      uYS: { value: world.YS },
    },
    vertexShader: SEA_VERT, fragmentShader: SEA_FRAG,
    transparent: true, depthWrite: true,
  });
  const sea = new THREE.Mesh(new THREE.PlaneGeometry(1600, 1600, 1, 1).rotateX(-Math.PI / 2), seaMat);
  sea.renderOrder = 1;
  return { floodMesh, sea };
}

export function sharedUniforms(): WaterUniforms {
  return {
    uTime: { value: 0 }, uRain: { value: 0 }, uFlash: { value: 0 },
    uMoonDir: { value: new THREE.Vector3(-0.35, 0.55, -0.6).normalize() },
    uFogColor: { value: new THREE.Color(0x0b1424) },
    uFogDensity: { value: 0.0045 },
    uTide: { value: 0.0 },
  };
}
