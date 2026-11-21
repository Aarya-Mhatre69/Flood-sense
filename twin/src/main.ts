import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { ShaderPass } from "three/examples/jsm/postprocessing/ShaderPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";

import { loadDataset, interpScenario } from "./data";
import { World } from "./world";
import { FloodField } from "./flood";
import { buildTerrain } from "./terrain";
import { buildWater, sharedUniforms } from "./water";
import { buildSky } from "./sky";
import { buildRain } from "./rain";
import { buildNetwork, buildCityLights } from "./network";
import { StormAudio } from "./audio";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const params = new URLSearchParams(location.search);

const STORM_SECONDS = 48, STORM_PEAK = 225;

async function main() {
  const ds = await loadDataset();
  const world = new World(ds);
  $("srcnote").textContent =
    ds.meta.source === "surrogate-standin"
      ? "Terrain, drains and flood levels are procedurally generated stand-ins — not SWMM, not the trained GNN. Same schema as the API."
      : `Source: ${ds.meta.source}`;

  // ── renderer / scene
  const canvas = $<HTMLCanvasElement>("gl");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.toneMapping = THREE.NoToneMapping;

  const scene = new THREE.Scene();
  const shared = sharedUniforms();
  scene.fog = new THREE.FogExp2(0x0b1424, 0.0045);

  const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 3000);
  camera.position.set(-78, 26, 70);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true; controls.dampingFactor = 0.06;
  controls.maxPolarAngle = 1.5; controls.minDistance = 2; controls.maxDistance = 260;
  controls.target.set(-10, 0, 0);

  // ── lights
  scene.add(new THREE.HemisphereLight(0x2a3a66, 0x0a0e18, 0.55));
  const moon = new THREE.DirectionalLight(0x8fa8ff, 1.0);
  moon.position.copy(shared.uMoonDir.value as THREE.Vector3).multiplyScalar(200);
  scene.add(moon);
  const flashLight = new THREE.DirectionalLight(0xbcd0ff, 0);
  flashLight.position.set(30, 120, 20);
  scene.add(flashLight);

  // ── world content
  const heightTex = world.makeHeightTexture();
  const flood = new FloodField(world);
  scene.add(buildSky(shared));
  scene.add(buildTerrain(world));
  const { floodMesh, sea } = buildWater(world, flood, heightTex, shared);
  scene.add(sea, floodMesh);
  const net = buildNetwork(world, shared);
  scene.add(net.group);
  const lights = buildCityLights(world, flood, shared);
  scene.add(lights.points);
  const rain = buildRain(shared);
  scene.add(rain);

  // ── post
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(window.innerWidth, window.innerHeight), 0.8, 0.65, 0.62);
  composer.addPass(bloom);
  composer.addPass(new ShaderPass({
    uniforms: { tDiffuse: { value: null }, uTime: shared.uTime, uFlash: shared.uFlash },
    vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
    fragmentShader: `
      uniform sampler2D tDiffuse; uniform float uTime, uFlash; varying vec2 vUv;
      float h(vec2 p){ return fract(sin(dot(p, vec2(12.9898,78.233))) * 43758.5453); }
      void main(){
        vec2 c = vUv - 0.5;
        float r2 = dot(c, c);
        vec2 off = c * r2 * 0.012;
        vec3 col = vec3(texture2D(tDiffuse, vUv + off).r, texture2D(tDiffuse, vUv).g, texture2D(tDiffuse, vUv - off).b);
        col *= 1.0 - smoothstep(0.12, 0.62, r2) * 0.65;
        col = mix(col, col * vec3(0.92, 1.02, 1.12), 0.5);          // cold grade
        col += (h(vUv * 900.0 + uTime) - 0.5) * 0.018;               // film grain
        gl_FragColor = vec4(col, 1.0);
      }`,
  }));
  composer.addPass(new OutputPass());

  function resize() {
    const w = window.innerWidth, h = window.innerHeight;
    camera.aspect = w / h; camera.updateProjectionMatrix();
    renderer.setSize(w, h, false); composer.setSize(w, h);
    const px = renderer.getPixelRatio() * h / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
    net.setPixelScale(px); lights.setPixelScale(px);
  }
  window.addEventListener("resize", resize);
  resize();

  // ── simulation state
  const buf = { head: new Float32Array(ds.n), risk: new Float32Array(ds.n), flow: new Float32Array(ds.n) };
  const surcharge = new Float32Array(ds.n);
  let targetRain = Number(params.get("rain") ?? 0), effRain = targetRain, lastApplied = -1;
  let stormT = -1;                               // seconds into storm, -1 = idle
  const audio = new StormAudio();

  function applyRain(force = false) {
    if (!force && Math.abs(effRain - lastApplied) < 0.15) return;
    lastApplied = effRain;
    interpScenario(ds, effRain, buf);
    for (let i = 0; i < ds.n; i++) surcharge[i] = Math.max(0, buf.head[i] - ds.elev[i]);
    const f = flood.update(surcharge);
    net.update(buf.risk, buf.flow);
    let at = 0, crit = 0;
    for (let i = 0; i < ds.n; i++) { if (buf.risk[i] > 0.7) at++; if (buf.risk[i] > 0.9) crit++; }
    $("s-rain").textContent = `${effRain.toFixed(0)} mm/h`;
    $("s-area").textContent = `${f.areaKm2.toFixed(1)} km²`;
    $("s-depth").textContent = `${f.maxDepth.toFixed(2)} m`;
    $("s-risk").textContent = String(at);
    $("s-crit").textContent = String(crit);
    $("crit").style.opacity = crit > 0 ? "1" : "0.7";
  }

  // ── UI
  const rainInput = $<HTMLInputElement>("rain");
  rainInput.value = String(targetRain);
  const setRainLabel = (v: number) => { $("rainval").innerHTML = `${v.toFixed(0)}<small>mm/h</small>`; };
  setRainLabel(targetRain);
  rainInput.addEventListener("input", () => {
    stormT = -1; $("storm").classList.remove("on"); $("storm").textContent = "▶ Cloudburst";
    targetRain = Number(rainInput.value); setRainLabel(targetRain); $("phase").textContent = "MANUAL";
  });
  $("storm").addEventListener("click", () => {
    if (stormT >= 0) { stormT = -1; $("storm").classList.remove("on"); $("storm").textContent = "▶ Cloudburst"; return; }
    stormT = 0; effRain = 0; targetRain = 0; $("storm").classList.add("on"); $("storm").textContent = "■ Stop";
  });
  $("mute").addEventListener("click", () => { audio.start(); $("mute").classList.toggle("on", !audio.toggleMute()); });
  $("net").addEventListener("click", () => { $("net").classList.toggle("on"); net.setVisible($("net").classList.contains("on")); });

  // ── camera: cinematic path + fly-to
  const camPts = [[-78, 26, 70], [-48, 11, 38], [-26, 5.5, 12], [-34, 7, -22], [-12, 9, -46], [14, 12, -38], [22, 6, -6], [8, 5, 26], [-20, 14, 50]]
    .map((p) => new THREE.Vector3(...(p as [number, number, number])));
  const tgtPts = [[-10, 0, 0], [-24, 0, 10], [-12, 0, -6], [-8, 0, -18], [0, 0, -10], [8, 0, -8], [0, 0, 2], [-8, 0, 8], [-6, 0, 4]]
    .map((p) => new THREE.Vector3(...(p as [number, number, number])));
  const camCurve = new THREE.CatmullRomCurve3(camPts, true, "centripetal");
  const tgtCurve = new THREE.CatmullRomCurve3(tgtPts, true, "centripetal");
  let cinematic = params.get("cam") !== "free", camT = 0.0;
  const setCinematic = (on: boolean) => { cinematic = on; controls.enabled = !on; $("cam").classList.toggle("on", on); $("cam").textContent = on ? "Free camera" : "Cinematic"; };
  $("cam").addEventListener("click", () => setCinematic(!cinematic));
  controls.addEventListener("start", () => { if (cinematic) setCinematic(false); fly = null; });
  setCinematic(cinematic);

  let fly: { t: number; p0: THREE.Vector3; p1: THREE.Vector3; t0: THREE.Vector3; t1: THREE.Vector3 } | null = null;
  const chips = $("chips");
  for (const d of ds.districts) {
    const b = document.createElement("button");
    b.className = "ghost"; b.textContent = d.name;
    b.addEventListener("click", () => {
      setCinematic(false);
      const x = world.x(d.u), z = world.z(d.v), y = world.surfaceY(x, z);
      fly = {
        t: 0, p0: camera.position.clone(), t0: controls.target.clone(),
        p1: new THREE.Vector3(x + 4, y + 7, z + 15), t1: new THREE.Vector3(x, y, z),
      };
    });
    chips.appendChild(b);
  }

  // district labels
  const labelsEl = $("labels");
  const labels = ds.districts.map((d) => {
    const el = document.createElement("div"); el.textContent = d.name; labelsEl.appendChild(el);
    const x = world.x(d.u), z = world.z(d.v);
    return { el, pos: new THREE.Vector3(x, world.surfaceY(x, z) + 0.6, z) };
  });
  const tmp = new THREE.Vector3();

  // ── intro
  $("loadmsg").classList.add("hide"); $("enter").classList.remove("hide");
  const enter = () => { $("intro").classList.add("gone"); audio.start(); $("mute").classList.add("on"); };
  $("enter").addEventListener("click", enter);
  if (params.get("skip") === "1") { $("intro").classList.add("gone"); }

  // ── lightning
  let flash = 0, nextFlash = 4, flashQueue = 0;

  // ── loop
  const clock = new THREE.Clock();
  let hudTimer = 0, bootFrames = 0;
  applyRain(true);

  function frame() {
    const dt = Math.min(clock.getDelta(), 0.05), t = clock.elapsedTime;
    shared.uTime.value = t;

    if (stormT >= 0) {
      stormT += dt;
      const p = stormT / STORM_SECONDS;
      targetRain = STORM_PEAK * Math.exp(-(((p - 0.38) / 0.19) ** 2)) + 6;
      if (p >= 1) { stormT = -1; targetRain = 0; $("storm").classList.remove("on"); $("storm").textContent = "▶ Cloudburst"; }
      rainInput.value = String(Math.round(targetRain)); setRainLabel(targetRain);
      const mins = Math.floor(p * 360), clk = `${String(Math.floor(mins / 60)).padStart(2, "0")}:${String(mins % 60).padStart(2, "0")}`;
      $("clk").textContent = `STORM CLOCK ${clk}`;
      $("phase").textContent = p < 0.25 ? "BUILDING" : p < 0.55 ? "PEAK CLOUDBURST" : p < 0.8 ? "DRAINS SURCHARGED" : "RECEDING";
      ($("bar").firstElementChild as HTMLElement).style.width = `${Math.min(100, p * 100)}%`;
    } else if ($("phase").textContent !== "MANUAL") {
      $("phase").textContent = "IDLE";
    }

    // water follows rain with lag: rises quickly, drains slowly
    const tau = targetRain > effRain ? 3.2 : 9.0;
    effRain += (targetRain - effRain) * (1 - Math.exp(-dt / tau));
    if (Math.abs(effRain - targetRain) < 0.05) effRain = targetRain;
    applyRain(bootFrames++ < 2);

    const intensity = Math.min(1, targetRain / 110);
    shared.uRain.value = intensity;
    (rain.material as THREE.ShaderMaterial).uniforms.uIntensity.value = intensity;
    audio.setRain(intensity);
    shared.uFogDensity.value = 0.0042 + intensity * 0.0035;
    (scene.fog as THREE.FogExp2).density = shared.uFogDensity.value;

    // lightning
    if (intensity > 0.4) {
      nextFlash -= dt;
      if (nextFlash <= 0) { flash = 1; flashQueue = Math.random() < 0.5 ? 1 : 0; nextFlash = 3 + Math.random() * 6; audio.thunder(0.4 + Math.random() * 2.2); }
    }
    flash = Math.max(0, flash - dt * (flashQueue > 0 ? 7 : 3.2));
    if (flash < 0.35 && flashQueue > 0) { flash = 0.9; flashQueue--; }
    shared.uFlash.value = flash;
    flashLight.intensity = flash * 2.2;
    bloom.strength = 0.8 + flash * 0.6;

    // camera
    if (fly) {
      fly.t = Math.min(1, fly.t + dt / 2.4);
      const e = fly.t < 0.5 ? 2 * fly.t * fly.t : 1 - Math.pow(-2 * fly.t + 2, 2) / 2;
      camera.position.lerpVectors(fly.p0, fly.p1, e); controls.target.lerpVectors(fly.t0, fly.t1, e);
      if (fly.t >= 1) fly = null;
    } else if (cinematic) {
      camT = (camT + dt / 85) % 1;
      camCurve.getPoint(camT, tmp); camera.position.lerp(tmp, 0.08 + 0.0 * dt);
      tgtCurve.getPoint(camT, controls.target);
    }
    const minY = world.surfaceY(camera.position.x, camera.position.z) + 1.4;
    if (camera.position.y < minY) camera.position.y = minY;
    controls.update();

    // rain volume follows the view
    const fwd = new THREE.Vector3(); camera.getWorldDirection(fwd);
    (rain.material as THREE.ShaderMaterial).uniforms.uCenter.value.copy(camera.position).addScaledVector(fwd, 18);

    // labels (10 Hz)
    hudTimer += dt;
    if (hudTimer > 0.05) {
      hudTimer = 0;
      for (const l of labels) {
        tmp.copy(l.pos).project(camera);
        const vis = tmp.z < 1 && Math.abs(tmp.x) < 1.1 && Math.abs(tmp.y) < 1.1 && l.pos.distanceTo(camera.position) < 150;
        l.el.style.opacity = vis ? "1" : "0";
        l.el.style.left = `${(tmp.x * 0.5 + 0.5) * window.innerWidth}px`;
        l.el.style.top = `${(-tmp.y * 0.5 + 0.5) * window.innerHeight}px`;
      }
    }

    composer.render();
    requestAnimationFrame(frame);
  }
  frame();

  // debug hooks (also used for automated screenshots)
  (window as unknown as Record<string, unknown>).__twin = {
    setRain: (v: number) => { targetRain = effRain = v; setRainLabel(v); rainInput.value = String(v); applyRain(true); },
    setCam: (p: number[], t: number[]) => { setCinematic(false); camera.position.set(p[0], p[1], p[2]); controls.target.set(t[0], t[1], t[2]); },
    world, flood,
  };
}

main().catch((e) => {
  console.error(e);
  $("loadmsg").textContent = "FAILED TO LOAD: " + (e as Error).message;
});
