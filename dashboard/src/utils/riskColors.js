/**
 * Risk colour and label utilities for FloodSense dashboard.
 * Maps a 0–1 flood risk probability to a hex colour and human label.
 */

export function riskToColor(risk) {
  if (risk < 0.3)  return "#22c55e";   // green  — low
  if (risk < 0.6)  return "#eab308";   // yellow — medium
  if (risk < 0.9)  return "#f97316";   // orange — high
  return "#ef4444";                     // red    — critical
}

export function riskToLabel(risk) {
  if (risk < 0.3)  return "low";
  if (risk < 0.6)  return "medium";
  if (risk < 0.9)  return "high";
  return "critical";
}

/** Returns a Mapbox interpolate expression for circle-color based on flood_risk */
export const MAPBOX_RISK_COLOR_EXPRESSION = [
  "interpolate", ["linear"], ["get", "flood_risk"],
  0.0,  "#22c55e",
  0.3,  "#eab308",
  0.6,  "#f97316",
  0.9,  "#ef4444",
  1.0,  "#b91c1c",
];
