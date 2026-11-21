/**
 * RiskTimeline — shows flood risk and flooded node count over recent predictions.
 * Rendered in a collapsible bottom panel.
 */

import { useState } from "react";
import {
  LineChart, Line, XAxis, YAxis, Tooltip,
  ResponsiveContainer, CartesianGrid, Legend,
} from "recharts";

function formatTime(isoStr) {
  if (!isoStr) return "";
  return new Date(isoStr).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function RiskTimeline({ history }) {
  const [open, setOpen] = useState(false);

  const chartData = (Array.isArray(history) ? history : []).map((row) => ({
    time:          formatTime(row.requested_at),
    rainfall:      row.rainfall_mm_hr,
    flooded:       row.flooded_nodes,
    max_risk_pct:  parseFloat(((row.max_flood_risk ?? 0) * 100).toFixed(1)),
  }));

  return (
    <div className={`
      absolute bottom-0 left-0 right-0
      bg-gray-900 border-t border-gray-700 transition-all duration-300
      ${open ? "h-52" : "h-9"}
    `}>
      <button
        type="button"
        aria-expanded={open}
        aria-label={open ? "Collapse risk timeline" : "Expand risk timeline"}
        onClick={() => setOpen(o => !o)}
        className="w-full h-9 flex items-center justify-between px-4 text-sm text-gray-400
                   hover:text-white hover:bg-gray-800 transition-colors"
      >
        <span className="flex items-center gap-2">
          <span>📈</span>
          <span>Risk timeline</span>
          {chartData.length > 0 && (
            <span className="text-gray-600 text-xs">({chartData.length} readings)</span>
          )}
        </span>
        <span>{open ? "▼" : "▲"}</span>
      </button>

      {open && (
        <div className="px-4 pb-2" style={{ height: "calc(100% - 36px)" }}>
          {chartData.length === 0 ? (
            <p className="text-gray-600 text-sm text-center pt-6">
              No history yet (kept in server memory; resets on restart).
            </p>
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 4, right: 20, bottom: 0, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis dataKey="time" tick={{ fill: "#6b7280", fontSize: 10 }} />
                <YAxis yAxisId="left"  tick={{ fill: "#6b7280", fontSize: 10 }} />
                <YAxis yAxisId="right" orientation="right" tick={{ fill: "#6b7280", fontSize: 10 }} />
                <Tooltip
                  contentStyle={{ background: "#111827", border: "1px solid #374151", fontSize: 12 }}
                  labelStyle={{ color: "#9ca3af" }}
                />
                <Legend wrapperStyle={{ fontSize: 11, color: "#9ca3af" }} />
                <Line
                  yAxisId="left" type="monotone" dataKey="max_risk_pct"
                  stroke="#ef4444" dot={false} strokeWidth={2} name="Max risk (%)"
                />
                <Line
                  yAxisId="right" type="monotone" dataKey="rainfall"
                  stroke="#3b82f6" dot={false} strokeWidth={1.5} name="Rainfall (mm/hr)"
                />
                <Line
                  yAxisId="left" type="monotone" dataKey="flooded"
                  stroke="#eab308" dot={false} strokeWidth={1.5} name="Flooded nodes"
                  strokeDasharray="4 2"
                />
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>
      )}
    </div>
  );
}
