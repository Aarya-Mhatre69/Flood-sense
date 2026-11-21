import * as THREE from "three";
import type { WaterUniforms } from "./water";

const VERT = /* glsl */ `
  varying vec3 vDir;
  void main(){ vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }
`;
const FRAG = /* glsl */ `
  uniform float uTime, uRain, uFlash;
  uniform vec3 uMoonDir;
  varying vec3 vDir;
  float h21(vec2 p){ p = fract(p*vec2(123.34, 456.21)); p += dot(p, p+45.32); return fract(p.x*p.y); }
  float vn(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f);
    return mix(mix(h21(i),h21(i+vec2(1,0)),f.x), mix(h21(i+vec2(0,1)),h21(i+vec2(1,1)),f.x), f.y); }
  float fbm(vec2 p){ float a=0.5, s=0.; for(int i=0;i<5;i++){ s+=a*vn(p); p=p*2.03+7.1; a*=0.5; } return s; }
  void main(){
    vec3 d = normalize(vDir);
    float y = max(d.y, 0.0);
    vec3 horizon = vec3(0.075, 0.105, 0.17), zenith = vec3(0.008, 0.014, 0.035);
    vec3 col = mix(horizon, zenith, pow(y, 0.45));
    // stars, hidden as the storm thickens
    vec2 sp = d.xz / (d.y + 0.25) * 60.;
    float st = step(0.9965, h21(floor(sp))) * smoothstep(0.1, 0.5, d.y);
    // moon
    float md = dot(d, uMoonDir);
    vec3 moon = vec3(0.75,0.85,1.0) * (smoothstep(0.9993, 0.9998, md) * 1.4 + pow(max(md,0.), 90.) * 0.18);
    // clouds
    vec2 cp = d.xz / (d.y + 0.22) * 1.4 + vec2(uTime*0.012, uTime*0.006);
    float c = fbm(cp * 1.2);
    float dens = smoothstep(0.30 - uRain*0.12, 0.78, c) * smoothstep(-0.02, 0.18, d.y);
    vec3 cloudLit = vec3(0.10,0.13,0.20) * (0.6 + 0.8*pow(max(md,0.),6.)) ;
    cloudLit += vec3(0.55,0.65,0.95) * uFlash * (0.4 + 0.6*fbm(cp*3.+uTime));
    cloudLit = mix(cloudLit, vec3(0.03,0.04,0.06), uRain*0.5);
    col += (st + 0.0) * (1.0 - dens) * 0.9;
    col += moon * (1.0 - dens*0.92);
    col = mix(col, cloudLit, dens * (0.55 + 0.4*uRain));
    col += vec3(0.4,0.5,0.8) * uFlash * 0.25 * (1.0 - y);
    // below horizon: fade into fog colour
    col = mix(col, vec3(0.045,0.07,0.115), smoothstep(0.05, -0.15, d.y));
    gl_FragColor = vec4(col, 1.0);
  }
`;

export function buildSky(shared: WaterUniforms) {
  const mat = new THREE.ShaderMaterial({
    uniforms: { uTime: shared.uTime, uRain: shared.uRain, uFlash: shared.uFlash, uMoonDir: shared.uMoonDir },
    vertexShader: VERT, fragmentShader: FRAG, side: THREE.BackSide, depthWrite: false, fog: false,
  });
  const m = new THREE.Mesh(new THREE.SphereGeometry(1000, 48, 24), mat);
  m.renderOrder = -10;
  m.frustumCulled = false;
  return m;
}
