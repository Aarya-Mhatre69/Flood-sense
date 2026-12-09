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
      bg-[#0a3150]/90 backdrop-blur border-l border-white/20 transition-all duration-300 z-10
      ${open ? "w-80" : "w-10"}
    `}>
      {/* Toggle button */}
      <button
        type="button"
        onClick={() => setOpen(o => !o)}
        aria-expanded={open}
        aria-controls="scenario-panel-body"
        aria-label={open ? "Collapse scenario explorer" : "Expand scenario explorer"}
        className="absolute -left-8 top-1/2 -translate-y-1/2 bg-white/10 border border-white/20
                   rounded-l-xl px-1.5 py-4 text-cyan-100/80 hover:text-white transition-colors"
      >
        {open ? "›" : "‹"}
      </button>

      {open && (
        <div id="scenario-panel-body" className="flex flex-col h-full p-4 overflow-y-auto">
          <h2 className="text-white font-semibold mb-4">Scenario explorer</h2>

          {/* Rainfall slider */}
          <div className="mb-4">
            <div className="flex justify-between text-xs text-cyan-100/80 mb-1">
              <span>Rainfall intensity</span>
              <span className="text-cyan-200 font-mono">{sliderMm} mm/hr</span>
            </div>
            <input
              aria-label="Rainfall intensity in mm per hour"
              type="range" min={0} max={200} value={sliderMm}
              aria-valuetext={`${sliderMm} millimetres per hour`}
              onChange={(e) => setSliderMm(Number(e.target.value))}
              onPointerUp={commit}
              onKeyUp={(e) => { if (e.key.startsWith("Arrow") || e.key === "Home" || e.key === "End") commit(); }}
              className="w-full accent-cyan-300"
            />
            <div className="flex justify-between text-xs text-cyan-100/60 mt-0.5">
              <span>0</span><span>100</span><span>200</span>
            </div>
          </div>

          {/* Single scenario result */}
          {results && results.length === 1 && (
            <div className="mb-4 p-3 bg-white/10 rounded-lg text-sm">
              <div className="text-cyan-100/80">
                Flooded: <span className="text-yellow-400">{results[0].flooded_nodes}</span>
                <span className="text-cyan-100/60 mx-1">/</span>
                <span className="text-cyan-100/60">{meta?.total_nodes ?? totalNodes}</span>
              </div>
              <div className="text-cyan-100/80">
                Critical: <span className="text-red-400">{results[0].critical_nodes}</span>
              </div>
              <div className="text-cyan-100/80">
                Max risk: <span className="text-orange-400">{((results[0].max_risk ?? 0) * 100).toFixed(1)}%</span>
              </div>
              {results[0].max_flood_depth_m != null && (
                <div className="text-cyan-100/80">
                  Max depth: <span className="text-cyan-200">{Number(results[0].max_flood_depth_m).toFixed(2)} m</span>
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
            className="mb-2 w-full py-1.5 bg-white/15 hover:bg-white/25 disabled:bg-white/10 text-white rounded-full text-sm active:scale-[0.98]"
          >
            Run {sliderMm} mm/hr
          </button>

          {/* Full sweep button */}
          <button
            type="button"
            onClick={runFullSweep}
            disabled={loading}
            className="mb-4 w-full py-2 bg-cyan-300 !text-slate-900 font-semibold hover:bg-cyan-200 disabled:bg-white/10
                       text-white rounded-full text-sm active:scale-[0.98] transition-colors"
          >
            {loading ? "Running…" : "Run full sweep (0–200 mm/hr)"}
          </button>

          {error && <p role="alert" className="text-red-400 text-xs mb-2">{error}</p>}

          {/* Sweep chart */}
          {results && results.length > 1 && (
            <div>
              {threshold != null && (
                <p className="text-xs text-cyan-100/80 mb-2">
                  10% flood threshold:{" "}
                  <span className="text-orange-400 font-mono">{threshold} mm/hr</span>
                </p>
              )}
              <ResponsiveContainer width="100%" height={200}>
                <LineChart data={results} margin={{ top: 4, right: 4, bottom: 4, left: 0 }}>
                  <XAxis dataKey="rainfall_mm_hr" tick={{ fill: "#bfe6f2", fontSize: 10 }} />
                  <YAxis tick={{ fill: "#bfe6f2", fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{ background: "#0a3150", border: "1px solid rgba(255,255,255,0.25)", fontSize: 12 }}
                    labelStyle={{ color: "#d9f2f8" }}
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
