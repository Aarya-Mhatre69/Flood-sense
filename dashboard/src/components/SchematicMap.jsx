/**
 * SchematicMap - non-geographic canvas view of the drainage network.
 *
 * Used when node coordinates are a local frame (coords_are_local, e.g. the synthetic SWMM
 * network) or when no Mapbox token is configured. Nodes are drawn at their relative
 * positions (equal-scale, north up) with pipes as lines; it makes no claim about a place and
 * needs no token. Hover shows node details.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";
import { API_BASE } from "../config";
import { riskToColor, riskToLabel } from "../utils/riskColors";

const PAD = 28;

function useGraph(city) {
  const [graph, setGraph] = useState(null);
  useEffect(() => {
    if (!city) return;
    const ctrl = new AbortController();
    axios.get(`${API_BASE}/api/v1/cities/${city}/graph`, { signal: ctrl.signal })
      .then((r) => setGraph(r.data))
      .catch(() => {});
    return () => ctrl.abort();
  }, [city]);
  return graph;
}

export function SchematicMap({ city, predictions, reason }) {
  const graph = useGraph(city);
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [hover, setHover] = useState(null);

  const nodes = graph?.nodes;
  const byId = useMemo(() => {
    const m = new Map();
    (predictions || []).forEach((p) => m.set(p.node_id, p));
    return m;
  }, [predictions]);

  const proj = useMemo(() => {
    if (!nodes?.length) return null;
    const lat0 = nodes.reduce((s, n) => s + n.lat, 0) / nodes.length;
    const kx = Math.cos((lat0 * Math.PI) / 180);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const n of nodes) {
      const x = n.lon * kx;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (n.lat < minY) minY = n.lat;
      if (n.lat > maxY) maxY = n.lat;
    }
    return { kx, minX, maxX, minY, maxY };
  }, [nodes]);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    setSize({ w: el.clientWidth, h: el.clientHeight });
    return () => ro.disconnect();
  }, []);

  const pts = useMemo(() => {
    if (!nodes || !proj || !size.w) return null;
    const spanX = Math.max(proj.maxX - proj.minX, 1e-9);
    const spanY = Math.max(proj.maxY - proj.minY, 1e-9);
    const s = Math.min((size.w - 2 * PAD) / spanX, (size.h - 2 * PAD - 80) / spanY);
    const ox = (size.w - spanX * s) / 2;
    const oy = (size.h - spanY * s) / 2 + 20;
    return nodes.map((n) => ({
      id: n.id,
      x: ox + (n.lon * proj.kx - proj.minX) * s,
      y: size.h - oy - (n.lat - proj.minY) * s,
      elev: n.elevation_m,
    }));
  }, [nodes, proj, size]);

  useEffect(() => {
    const c = canvasRef.current;
    if (!c || !pts || !graph) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = size.w * dpr;
    c.height = size.h * dpr;
    const g = c.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, size.w, size.h);
    g.strokeStyle = "rgba(148,163,184,0.45)";
    g.lineWidth = 1;
    g.beginPath();
    for (const [a, b] of graph.edges) {
      if (!pts[a] || !pts[b]) continue;
      g.moveTo(pts[a].x, pts[a].y);
      g.lineTo(pts[b].x, pts[b].y);
    }
    g.stroke();
    const r = Math.max(2.5, Math.min(7, 150 / Math.sqrt(pts.length)));
    for (const p of pts) {
      const pred = byId.get(p.id);
      g.fillStyle = pred ? riskToColor(pred.flood_risk) : "#475569";
      g.beginPath();
      g.arc(p.x, p.y, r, 0, Math.PI * 2);
      g.fill();
      if (pred && pred.flood_depth_m > 0.01) {
        g.strokeStyle = "#60a5fa";
        g.lineWidth = 1.5;
        g.stroke();
      }
    }
  }, [pts, graph, byId, size]);

  const onMove = (e) => {
    if (!pts) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    let best = null;
    let bd = 144; // 12 px pick radius, squared
    for (const p of pts) {
      const d = (p.x - x) ** 2 + (p.y - y) ** 2;
      if (d < bd) { bd = d; best = p; }
    }
    setHover(best ? { p: best, pred: byId.get(best.id), x, y } : null);
  };

  const fmt = (v, d) => (v == null || isNaN(Number(v)) ? "-" : Number(v).toFixed(d));
  return (
    <div ref={wrapRef} className="relative w-full h-full bg-[#08263c]" data-testid="schematic-map">
      <canvas
        ref={canvasRef}
        style={{ width: size.w, height: size.h }}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
        role="img"
        aria-label="Schematic drainage network coloured by flood risk"
      />
      <div className="absolute top-3 left-3 max-w-xs px-3 py-2 rounded bg-[#0a3150]/85 backdrop-blur border border-white/20 text-xs text-cyan-50">
        <div className="font-semibold text-white">Schematic network view</div>
        <div>{reason} Positions are relative (north up); this is not a map of a real place.</div>
      </div>
      {!graph && (
        <div className="absolute inset-0 flex items-center justify-center text-sm text-cyan-100/80">Loading network...</div>
      )}
      <div className="absolute bottom-16 left-3 flex gap-3 text-xs text-cyan-50 bg-[#0a3150]/80 backdrop-blur px-2 py-1 rounded">
        {[0.1, 0.45, 0.75, 0.95].map((r) => (
          <span key={r} className="flex items-center gap-1">
            <i className="inline-block w-2.5 h-2.5 rounded-full" style={{ background: riskToColor(r) }} />
            {riskToLabel(r)}
          </span>
        ))}
        <span className="flex items-center gap-1">
          <i className="inline-block w-2.5 h-2.5 rounded-full border-2 border-blue-400" />
          flooded
        </span>
      </div>
      {hover && (
        <div
          className="absolute pointer-events-none z-10 px-2 py-1.5 rounded bg-[#0a3150]/90 backdrop-blur border border-white/20 text-xs font-mono text-cyan-50"
          style={{ left: Math.max(4, Math.min(hover.x + 12, size.w - 190)), top: Math.max(hover.y - 10, 4) }}
        >
          <div className="font-semibold text-white">{hover.p.id}</div>
          {hover.pred ? (
            <>
              <div>Risk {fmt(hover.pred.flood_risk * 100, 1)}% ({hover.pred.risk_level})</div>
              <div>Flood depth {fmt(hover.pred.flood_depth_m, 2)} m</div>
              <div>Flow {fmt(hover.pred.flowrate_ls, 1)} L/s</div>
            </>
          ) : (
            <div>No prediction yet</div>
          )}
          <div>Elev {fmt(hover.p.elev, 1)} m</div>
        </div>
      )}
    </div>
  );
}
