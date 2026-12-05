import { useState } from "react";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, ReferenceLine } from "recharts";
import { useScenarios } from "../hooks/useScenarios";

export function ScenarioPanel({ cityName, totalNodes }) {
  const [open,     setOpen]     = useState(false);
  const [sliderMm, setSliderMm] = useState(50);
  const { results, meta, loading, error, threshold, runSingleScenario, runFullSweep } = useScenarios(cityName);

  // Run only on release / keyboard commit / button: dragging must not fire a request per stop
  // (the API allows only a few sweeps per minute).
  const commit = () => { if (!loading) { runSingleScenario(sliderMm); } };

  return (
    <div className={`
      relative h-full flex flex-col
      bg-gray-900 border-l border-gray-700 transition-all duration-300 z-10
      ${open ? "w-80" : "w-10"}
    `}>
      {/* Toggle button */}
      <button
        type="button"
        onClick={() => setOpen(o => !o)}
        aria-expanded={open}
        aria-controls="scenario-panel-body"
        aria-label={open ? "Collapse scenario explorer" : "Expand scenario explorer"}
        className="absolute -left-8 top-1/2 -translate-y-1/2 bg-gray-800 border border-gray-700
                   rounded-l px-1.5 py-4 text-gray-400 hover:text-white transition-colors"
      >
        {open ? "›" : "‹"}
      </button>

      {open && (
        <div id="scenario-panel-body" className="flex flex-col h-full p-4 overflow-y-auto">
          <h2 className="text-white font-semibold mb-4">Scenario explorer</h2>

          {/* Rainfall slider */}
          <div className="mb-4">
            <div className="flex justify-between text-xs text-gray-400 mb-1">
              <span>Rainfall intensity</span>
              <span className="text-blue-400 font-mono">{sliderMm} mm/hr</span>
            </div>
            <input
              aria-label="Rainfall intensity in mm per hour"
              type="range" min={0} max={200} value={sliderMm}
              aria-valuetext={`${sliderMm} millimetres per hour`}
              onChange={(e) => setSliderMm(Number(e.target.value))}
              onPointerUp={commit}
              onKeyUp={(e) => { if (e.key.startsWith("Arrow") || e.key === "Home" || e.key === "End") commit(); }}
              className="w-full accent-blue-500"
            />
            <div className="flex justify-between text-xs text-gray-500 mt-0.5">
              <span>0</span><span>100</span><span>200</span>
            </div>
          </div>

          {/* Single scenario result */}
          {results && results.length === 1 && (
            <div className="mb-4 p-3 bg-gray-800 rounded-lg text-sm">
              <div className="text-gray-400">
                Flooded: <span className="text-yellow-400">{results[0].flooded_nodes}</span>
                <span className="text-gray-500 mx-1">/</span>
                <span className="text-gray-500">{meta?.total_nodes ?? totalNodes}</span>
              </div>
              <div className="text-gray-400">
                Critical: <span className="text-red-400">{results[0].critical_nodes}</span>
              </div>
              <div className="text-gray-400">
                Max risk: <span className="text-orange-400">{((results[0].max_risk ?? 0) * 100).toFixed(1)}%</span>
              </div>
              {results[0].max_flood_depth_m != null && (
                <div className="text-gray-400">
                  Max depth: <span className="text-blue-400">{Number(results[0].max_flood_depth_m).toFixed(2)} m</span>
                </div>
              )}
            </div>
          )}

          {meta?.model_status && meta.model_status !== "validated" && (
            <p role="note" className="mb-3 text-xs text-orange-300">
              Model {meta.model_status}: scenario outputs are not validated.
            </p>
          )}

          <button
            type="button" onClick={commit} disabled={loading}
            className="mb-2 w-full py-1.5 bg-gray-700 hover:bg-gray-600 disabled:bg-gray-800 text-white rounded text-sm"
          >
            Run {sliderMm} mm/hr
          </button>

          {/* Full sweep button */}
          <button
            type="button"
            onClick={runFullSweep}
            disabled={loading}
            className="mb-4 w-full py-2 bg-blue-600 hover:bg-blue-500 disabled:bg-gray-700
                       text-white rounded text-sm transition-colors"
          >
            {loading ? "Running…" : "Run full sweep (0–200 mm/hr)"}
          </button>

          {error && <p role="alert" className="text-red-400 text-xs mb-2">{error}</p>}

          {/* Sweep chart */}
          {results && results.length > 1 && (
            <div>
              {threshold != null && (
                <p className="text-xs text-gray-400 mb-2">
                  10% flood threshold:{" "}
                  <span className="text-orange-400 font-mono">{threshold} mm/hr</span>
                </p>
              )}
              <ResponsiveContainer width="100%" height={200}>
                <LineChart data={results} margin={{ top: 4, right: 4, bottom: 4, left: 0 }}>
                  <XAxis dataKey="rainfall_mm_hr" tick={{ fill: "#6b7280", fontSize: 10 }} />
                  <YAxis tick={{ fill: "#6b7280", fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{ background: "#111827", border: "1px solid #374151", fontSize: 12 }}
                    labelStyle={{ color: "#9ca3af" }}
                  />
                  {threshold != null && (
                    <ReferenceLine x={threshold} stroke="#f97316" strokeDasharray="3 3" />
                  )}
                  <Line
                    type="monotone" dataKey="flooded_nodes"
                    stroke="#eab308" dot={false} strokeWidth={2}
                    name="Flooded nodes"
                  />
                  <Line
                    type="monotone" dataKey="critical_nodes"
                    stroke="#ef4444" dot={false} strokeWidth={1.5}
                    name="Critical nodes"
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
