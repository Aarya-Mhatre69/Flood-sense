import { useState } from "react";
import { FloodScene } from "../components/FloodScene";

function Stat({ label, value, unit, tone = "text-white" }) {
  return (
    <div className="glass rounded-xl px-4 py-3 min-w-0">
      <div className="text-xs font-medium text-cyan-100/80">{label}</div>
      <div className={`mono text-2xl sm:text-3xl font-semibold mt-0.5 ${tone}`}>
        {value}<span className="text-sm font-medium text-cyan-100/70 ml-1">{unit}</span>
      </div>
    </div>
  );
}

export function Hero({ summary, rainfall, manualOnly, manualRain, onRain, loading, modelStatus, cityName, notes = [], disclaimer }) {
  const [draft, setDraft] = useState(manualRain ?? 45);
  const validated = modelStatus === "validated";
  const commit = () => { if (manualOnly && draft !== manualRain) onRain(draft); };
  const rain = manualOnly ? draft : (rainfall ?? 0);
  return (
    <section id="top">
      <FloodScene depthM={summary?.max_flood_depth_m ?? 0} rainMmHr={rain} className="lg:min-h-[880px] lg:h-[100dvh] lg:max-h-[1000px]">
        <div className="h-full max-w-[1240px] mx-auto px-5 flex flex-col lg:justify-between gap-5 pt-24 lg:pt-28 pb-5">
          <h1 className="text-center text-[2.5rem] sm:text-6xl lg:text-7xl font-semibold leading-[1.04] tracking-tight text-white lg:text-[#082f4a]">
            See which drains flood,<br />before the rain arrives
          </h1>

          <div className="glass rounded-2xl p-4 sm:p-5 grid lg:grid-cols-[2fr_3fr] gap-x-5 gap-y-4 items-center" id="demo">
            <div>
              <p className="text-cyan-50 text-lg max-w-[36ch]">Enter a rainfall rate. FloodSense predicts water depth at every drain in a fraction of a second.</p>
              <div className="mt-4 flex flex-wrap gap-3">
                <a href="#product" className="btn btn-primary">See the drain map</a>
                <a href="#how" className="btn btn-ghost">How it works</a>
              </div>
            </div>
            <div>
              <div className="grid grid-cols-3 gap-2.5">
                <Stat label="Rain" value={rain} unit="mm/h" tone="text-sky-200" />
                <Stat label={`Flooding${validated ? "" : " (demo)"}`} value={(summary?.flooded_nodes ?? 0).toLocaleString()} unit={`/ ${summary?.total_nodes ?? "-"}`} tone="text-amber-200" />
                <Stat label="Critical" value={(summary?.critical_nodes ?? 0).toLocaleString()} unit="drains" tone={(summary?.critical_nodes ?? 0) > 0 ? "text-rose-300" : "text-white"} />
              </div>
              {manualOnly ? (
                <div className="mt-3 flex items-center gap-4">
                  <label htmlFor="rain" className="text-sm font-semibold whitespace-nowrap text-white">Set the rain</label>
                  <input id="rain" type="range" min="0" max="120" step="1" value={draft}
                    onChange={(e) => setDraft(Number(e.target.value))} onPointerUp={commit}
                    onKeyUp={(e) => { if (e.key.startsWith("Arrow") || e.key === "Home" || e.key === "End") commit(); }}
                    aria-valuetext={`${draft} millimetres per hour`} className="flex-1 accent-cyan-300" />
                  <span className="mono text-sm w-20 text-right text-white">{draft} mm/h</span>
                  {loading && <span className="text-xs text-cyan-100/70">updating</span>}
                </div>
              ) : (
                <p className="mt-3 text-sm text-cyan-100/80">Live rainfall for {cityName.replace(/_/g, " ")} from Open-Meteo.</p>
              )}
            </div>
            <div role="note" className="lg:col-span-2 border-t border-white/15 pt-3 text-xs text-cyan-100/80 space-y-0.5">
              {notes.map((n) => <p key={n} role="alert" className="font-medium text-amber-200">{n}</p>)}
              <p>{(disclaimer || "Research prototype. Not validated for operational use and must not be used for emergency or evacuation decisions").replace(/\.$/, "")}. The big number is the predicted water level above the worst manhole's rim, on a 0 to 3 m scale, after 8 hours of steady rain. It is not street flood depth. Flooding switches on sharply around 30 mm/h because the pipes fill up, as in the simulator. The scene is an illustration, not a map.</p>
            </div>
          </div>
        </div>
      </FloodScene>
    </section>
  );
}
