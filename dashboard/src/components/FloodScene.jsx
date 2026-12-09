import { useMemo } from "react";

/**
 * FloodScene: full-bleed cartoon street scene, pure SVG + CSS (no canvas, no libraries).
 *
 * ILLUSTRATIVE: the water level follows the model's predicted peak ponded depth at a manhole
 * (summary.max_flood_depth_m) on a fixed 0-3 m scale, and rain density follows the rain rate.
 * The giant number sits on the waterline: dark above the water, pale below it.
 */

const W = 1600;
const H = 900;
const GROUND = 660;
const WATER_MIN_Y = 650;   // waterline with no flooding (street level)
const WATER_MAX_Y = 340;   // waterline at the top of the scale
export const SCALE_MAX_M = 3;

export function waterLineY(depthM) {
  const t = Math.max(0, Math.min(1, (Number(depthM) || 0) / SCALE_MAX_M));
  return WATER_MIN_Y - t * (WATER_MIN_Y - WATER_MAX_Y);
}

export function formatDepth(depthM) {
  const d = Number(depthM) || 0;
  if (d <= 0.005) return { value: "0", unit: "cm" };
  if (d < 1) return { value: String(Math.round(d * 100)), unit: "cm" };
  return { value: d.toFixed(2), unit: "m" };
}

const NUM_Y = 545;   // baseline of the giant number (scene units)
const S = 1.6;
const BUILDINGS = [
  { x: 20,  w: 150, h: 250, body: "#f0a79d", roof: "#c9737f", win: "#fde6d8" },
  { x: 185, w: 180, h: 190, body: "#ecd9a6", roof: "#6f9f8a", win: "#fff3d1", gable: true },
  { x: 380, w: 150, h: 300, body: "#eba097", roof: "#d68a8c", win: "#fde6d8" },
  { x: 550, w: 170, h: 215, body: "#bcdcd4", roof: "#6c97ad", win: "#effaf6", gable: true },
  { x: 735, w: 130, h: 270, body: "#f2c6a0", roof: "#c97d6d", win: "#fff0dc" },
  { x: 875, w: 110, h: 185, body: "#cbd9a6", roof: "#86a077", win: "#f6f9e4", gable: true },
];
const TREES = [{ x: 178, s: 1.5 }, { x: 540, s: 1.7 }, { x: 868, s: 1.4 }];
const BUBBLES = Array.from({ length: 18 }, (_, i) => ({ x: (i * 277) % W, y: 80 + ((i * 59) % 300), r: 4 + (i % 4) * 3, d: (i * 0.9) % 7, t: 5 + (i % 5) }));

function Building({ b }) {
  const x = b.x * S, w = b.w * S, h = b.h * 1.15, top = GROUND - h;
  const cols = Math.max(2, Math.floor(w / 78));
  const rows = Math.max(2, Math.floor(h / 92));
  const cw = (w - 44) / cols;
  const wins = [];
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    wins.push(<rect key={`${r}-${c}`} x={x + 22 + c * cw} y={top + 34 + r * 88} width={cw - 16} height="52" rx="9" fill={b.win} opacity="0.95" />);
  }
  return (
    <g>
      <rect x={x} y={top} width={w} height={h + 30} rx="12" fill={b.body} />
      {b.gable
        ? <path d={`M${x - 12} ${top + 6} L${x + w / 2} ${top - 72} L${x + w + 12} ${top + 6} Z`} fill={b.roof} />
        : <rect x={x - 12} y={top - 22} width={w + 24} height="30" rx="9" fill={b.roof} />}
      {wins}
    </g>
  );
}

function Tree({ x, s }) {
  return (
    <g transform={`translate(${x * S} ${GROUND - 18}) scale(${s})`}>
      <rect x="-6" y="-30" width="12" height="52" rx="5" fill="#6b5a4c" />
      <circle cx="0" cy="-64" r="36" fill="#6fa77f" /><circle cx="-28" cy="-42" r="26" fill="#5f9672" /><circle cx="28" cy="-44" r="26" fill="#7cb58c" />
    </g>
  );
}

export function FloodScene({ depthM, rainMmHr, className = "", children }) {
  const waterY = waterLineY(depthM);
  const depth = formatDepth(depthM);
  const drops = useMemo(() => Array.from({ length: 120 }, (_, i) => ({
    x: (i * 131) % W, delay: ((i * 37) % 100) / 100, len: 22 + ((i * 13) % 22), dur: 0.6 + ((i * 7) % 30) / 100,
  })), []);
  const rainShown = Math.round(Math.min(Math.max(Number(rainMmHr) || 0, 0), 120) / 120 * drops.length);
  const wave1 = "M-300 0 q75 -22 150 0" + " t150 0".repeat(16) + " V40 H-300 Z";
  const wave2 = "M-300 16 q90 -18 180 0" + " t180 0".repeat(13) + " V44 H-300 Z";

  return (
    <div className={`relative w-full overflow-hidden lg:bg-[#7fa9c4] ${className}`}>
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="xMidYMid slice" className="block w-full aspect-[16/10] lg:aspect-auto lg:h-full lg:absolute lg:inset-0"
        role="img" aria-label={`Illustration: flooded street. Predicted peak depth ${depth.value} ${depth.unit}. Illustrative only.`}>
        <defs>
          <linearGradient id="fs-sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#6f9bb8" /><stop offset="1" stopColor="#cfe5ea" /></linearGradient>
          <linearGradient id="fs-tint" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#2ab4c8" /><stop offset="0.35" stopColor="#0f7c9b" /><stop offset="1" stopColor="#06304d" />
          </linearGradient>
          <clipPath id="fs-body"><rect x="-300" y="8" width="2200" height="1200" /></clipPath>
          <clipPath id="fs-refl"><rect x="-300" y="6" width="2200" height="300" /></clipPath>
          <clipPath id="fs-above"><rect x="-1000" y="-600" width="4000" height="600" /></clipPath>
          <clipPath id="fs-below"><rect x="-1000" y="0" width="4000" height="900" /></clipPath>
          <filter id="fs-blur"><feGaussianBlur stdDeviation="3" /></filter>
          <filter id="fs-raysblur"><feGaussianBlur stdDeviation="26" /></filter>
        </defs>

        <rect width={W} height={H} fill="url(#fs-sky)" />
        <g opacity="0.4" fill="#5d8aa3"><rect x="150" y="260" width="38" height="400" rx="19" /><rect x="980" y="220" width="34" height="440" rx="17" /><ellipse cx="520" cy="560" rx="200" ry="110" /><ellipse cx="1300" cy="570" rx="230" ry="120" /></g>
        <g fill="#f3fafb" opacity="0.85"><ellipse cx="320" cy="150" rx="140" ry="36" /><ellipse cx="400" cy="128" rx="90" ry="34" /><ellipse cx="1240" cy="190" rx="160" ry="38" /><ellipse cx="1330" cy="166" rx="100" ry="34" /></g>

        <g id="fs-town">
          {BUILDINGS.map((b) => <Building key={b.x} b={b} />)}
          {TREES.map((t) => <Tree key={t.x} {...t} />)}
          <rect x="0" y={GROUND} width={W} height="40" fill="#b9a98f" />
        </g>

        <g stroke="#eaf7fb" strokeWidth="2.5" strokeLinecap="round" opacity="0.7">
          {drops.slice(0, rainShown).map((d, i) => (
            <line key={i} className="fs-drop" x1={d.x} y1="-30" x2={d.x - 7} y2={-30 + d.len}
              style={{ animationDelay: `${-d.delay * 2}s`, animationDuration: `${d.dur}s` }} />
          ))}
        </g>

        <g className="fs-water" style={{ transform: `translateY(${waterY}px)` }}>
          <g clipPath="url(#fs-body)">
            <rect x="-300" y="0" width="2200" height="1200" fill="url(#fs-tint)" />
          </g>
          <g clipPath="url(#fs-refl)"><g opacity="0.2" filter="url(#fs-blur)" className="fs-refl" style={{ transform: `translateY(${waterY}px) scaleY(-1)` }}><use href="#fs-town" /></g></g>
          <g className="fs-wave" opacity="0.85"><path d={wave1} fill="#3cbccd" /></g>
          <g className="fs-wave2" opacity="0.6"><path d={wave2} fill="#c6f5fb" /></g>

          {/* giant number: fixed on screen (clear of the headline and the panel); the waterline sweeps through it,
              dark above the water, pale below. The text counter-translates so it stays put while the clip moves. */}
          <g textAnchor="middle">
            <g clipPath="url(#fs-above)"><g className="fs-refl" style={{ transform: `translateY(${-waterY}px)` }}><text x={W / 2} y={NUM_Y} className="fs-bigtext" fill="#082f4a">{depth.value}<tspan className="fs-bigunit"> {depth.unit}</tspan></text></g></g>
            <g clipPath="url(#fs-below)"><g className="fs-refl" style={{ transform: `translateY(${-waterY}px)` }}><text x={W / 2} y={NUM_Y} className="fs-bigtext" fill="#e3fbff">{depth.value}<tspan className="fs-bigunit"> {depth.unit}</tspan></text></g></g>
          </g>
        </g>
      </svg>
      <div className="relative z-10 lg:h-full">{children}</div>
    </div>
  );
}
