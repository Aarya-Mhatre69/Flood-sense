/**
 * FloodMap - Mapbox GL JS map component.
 *
 * Layers:
 *   1. heatmap  - visible at zoom < 12, weighted by flood_risk
 *   2. circles  - visible at zoom >= 12, one per node coloured by risk
 *
 * Updates via map.getSource().setData() - no React re-render on data change.
 */

import { useEffect, useRef, useState } from "react";
import mapboxgl from "mapbox-gl";
import "mapbox-gl/dist/mapbox-gl.css";
import { MAPBOX_RISK_COLOR_EXPRESSION, riskToColor } from "../utils/riskColors";
import { MAPBOX_TOKEN } from "../config";

mapboxgl.accessToken = MAPBOX_TOKEN;

const SOURCE_ID     = "flood-nodes";

function predictionsToGeoJSON(predictions) {
  if (!predictions) return { type: "FeatureCollection", features: [] };
  return {
    type: "FeatureCollection",
    features: predictions.map((n) => ({
      type: "Feature",
      geometry: { type: "Point", coordinates: [n.lon, n.lat] },
      properties: {
        node_id:          n.node_id,
        flood_risk:       n.flood_risk,
        hydraulic_head_m: n.hydraulic_head_m,
        flowrate_ls:      n.flowrate_ls,
        elevation_m:      n.elevation_m,
        risk_level:       n.risk_level,
        flood_depth_m:    n.flood_depth_m ?? null,
      },
    })),
  };
}

function row(label, value, color) {
  const div = document.createElement("div");
  div.append(`${label}: `);
  const span = document.createElement("span");
  span.style.color = color;
  span.textContent = value;
  div.appendChild(span);
  return div;
}

// Built with DOM text nodes only: node_id and other fields are never parsed as HTML.
function buildPopup(props) {
  const root = document.createElement("div");
  root.style.cssText = "font-family:monospace;font-size:12px;color:#e5e7eb;min-width:180px";
  const title = document.createElement("div");
  title.style.cssText = "font-weight:600;margin-bottom:6px;color:#f9fafb";
  title.textContent = String(props.node_id);
  root.appendChild(title);
  const num = (v, d) => (v == null || v === "null" || isNaN(Number(v)) ? "-" : Number(v).toFixed(d));
  root.appendChild(row("Risk", `${num(props.flood_risk * 100, 1)}% (${props.risk_level})`, riskToColor(Number(props.flood_risk))));
  root.appendChild(row("Flood depth", `${num(props.flood_depth_m, 2)} m`, "#f87171"));
  root.appendChild(row("Head", `${num(props.hydraulic_head_m, 2)} m`, "#60a5fa"));
  root.appendChild(row("Flow", `${num(props.flowrate_ls, 1)} L/s`, "#34d399"));
  root.appendChild(row("Elev", `${num(props.elevation_m, 1)} m`, "#d9f2f8"));
  return root;
}

export function FloodMap({ predictions, center, synthetic }) {
  const mapContainerRef = useRef(null);
  const mapRef          = useRef(null);
  const [mapError, setMapError] = useState(null);
  const predictionsRef  = useRef(predictions);
  predictionsRef.current = predictions;

  // Initialise map once
  useEffect(() => {
    if (mapRef.current || !MAPBOX_TOKEN) return;

    const map = new mapboxgl.Map({
      container: mapContainerRef.current,
      style:     "mapbox://styles/mapbox/dark-v11",
      center:    center,
      zoom:      synthetic ? 14 : 11,
    });

    map.on("error", (e) => setMapError(e?.error?.message || "Map failed to load"));
    map.addControl(new mapboxgl.NavigationControl(), "top-left");
    map.addControl(new mapboxgl.ScaleControl(), "bottom-left");

    map.on("load", () => {
      // Add GeoJSON source
      map.addSource(SOURCE_ID, {
        type: "geojson",
        data: predictionsToGeoJSON(predictionsRef.current),
      });

      // ── Heatmap layer (low zoom) ──────────────────────────────────────────
      map.addLayer({
        id:     "flood-heatmap",
        type:   "heatmap",
        source: SOURCE_ID,
        maxzoom: 12,
        paint: {
          "heatmap-weight":    ["interpolate", ["linear"], ["get", "flood_risk"], 0, 0, 1, 1],
          "heatmap-intensity": ["interpolate", ["linear"], ["zoom"], 0, 1, 12, 3],
          "heatmap-color": [
            "interpolate", ["linear"], ["heatmap-density"],
            0,    "rgba(34,197,94,0)",
            0.3,  "rgba(34,197,94,0.6)",
            0.5,  "rgba(234,179,8,0.8)",
            0.8,  "rgba(249,115,22,0.9)",
            1.0,  "rgba(239,68,68,1)",
          ],
          "heatmap-radius":   ["interpolate", ["linear"], ["zoom"], 0, 20, 12, 35],
          "heatmap-opacity":  ["interpolate", ["linear"], ["zoom"], 10, 1, 12, 0],
        },
      });

      // ── Circle layer (high zoom) ──────────────────────────────────────────
      map.addLayer({
        id:     "flood-circles",
        type:   "circle",
        source: SOURCE_ID,
        minzoom: 10,
        paint: {
          "circle-color":   MAPBOX_RISK_COLOR_EXPRESSION,
          "circle-radius":  ["interpolate", ["linear"], ["zoom"], 10, 3, 14, 8, 16, 14],
          "circle-opacity": ["interpolate", ["linear"], ["zoom"], 10, 0, 12, 0.85],
          "circle-stroke-width": 0.5,
          "circle-stroke-color": "rgba(255,255,255,0.3)",
        },
      });

      // Click popup
      map.on("click", "flood-circles", (e) => {
        const props = e.features[0].properties;
        new mapboxgl.Popup({ closeButton: true, closeOnClick: true })
          .setLngLat(e.lngLat)
          .setDOMContent(buildPopup(props))
          .addTo(map);
      });

      map.on("mouseenter", "flood-circles", () => {
        map.getCanvas().style.cursor = "pointer";
      });
      map.on("mouseleave", "flood-circles", () => {
        map.getCanvas().style.cursor = "";
      });
    });

    mapRef.current = map;
    return () => { map.remove(); mapRef.current = null; };
  }, []);

  // Update source data when predictions change
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    // If the style/source is not ready yet, the map `load` handler seeds the source
    // from predictionsRef, so nothing is dropped.
    const source = map.getSource(SOURCE_ID);
    if (source) source.setData(predictionsToGeoJSON(predictions));
  }, [predictions]);

  if (!MAPBOX_TOKEN) {
    return (
      <div role="alert" className="w-full h-full flex items-center justify-center bg-[#0a3150]/90 backdrop-blur p-6 text-center">
        <p className="text-orange-300 text-sm max-w-md">
          Map unavailable: VITE_MAPBOX_TOKEN is not set. Add a Mapbox public token to the
          dashboard environment and rebuild.
        </p>
      </div>
    );
  }

  return (
    <div className="relative w-full h-full">
      <div ref={mapContainerRef} className="w-full h-full" />
      {mapError && (
        <div role="alert" className="absolute top-3 left-1/2 -translate-x-1/2 z-20 px-3 py-1 rounded bg-rose-900/80 border border-rose-300/40 text-rose-100 text-xs">
          Map error: {mapError}
        </div>
      )}
    </div>
  );
}

