import { Reveal } from "./Reveal";

// Every number below comes from results/eval.json, results/serving_model.json and results/steady_rain_check.json
// (3-seed means on 60 held-out simulated storms; synthetic 257-node network).
export function Evidence() {
  return (
    <section id="evidence" className="band band-teal max-w-[1240px] mx-auto px-5 pt-20 pb-20 sm:py-28">
      <Reveal className="max-w-[48ch]">
        <h2 className="text-4xl sm:text-5xl font-semibold tracking-tight leading-[1.05]">Measured against the simulator</h2>
        <p className="mt-4 text-[var(--muted)] text-lg">Scores on 60 storms the model never saw, compared with SWMM. Simple baselines score lower on every row.</p>
      </Reveal>

      <div className="mt-10 grid lg:grid-cols-3 gap-4">
        <Reveal className="lg:row-span-2 rounded-2xl p-8 text-white bg-[#1457b8] border border-white/20 flex flex-col justify-between min-h-[300px]">
          <p className="font-semibold text-cyan-50/90">Flood detection (F1)</p>
          <div>
            <div className="mono text-7xl font-semibold leading-none">0.95</div>
            <p className="mt-3 text-cyan-50/90 max-w-[30ch]">How well it separates flooding from non-flooding drains. A simple linear baseline scores 0.90.</p>
          </div>
        </Reveal>
        <Reveal className="card p-6">
          <p className="font-semibold text-[var(--muted)]">Water level error</p>
          <div className="mono text-5xl font-semibold mt-3">0.45<span className="text-xl text-[var(--muted)] ml-1">m</span></div>
          <p className="mt-2 text-[var(--muted)]">Typical gap between predicted and simulated water level. The linear baseline misses by 0.76 m.</p>
        </Reveal>
        <Reveal className="card p-6 !bg-[#0b5a7a]/60">
          <p className="font-semibold text-[var(--muted)]">Agreement under steady rain</p>
          <div className="mono text-5xl font-semibold mt-3">96<span className="text-xl text-[var(--muted)] ml-1">%</span></div>
          <p className="mt-2 text-[var(--muted)]">Flood or no flood matches a real SWMM run for steady rain from 0 to 50 mm/h.</p>
        </Reveal>
        <Reveal className="lg:col-span-2 rounded-2xl p-6 sm:p-8 card">
          <p className="font-semibold text-xl">What this does not prove</p>
          <ul className="mt-3 space-y-2 text-cyan-50/85 list-disc pl-5">
            <li>The network is a generated test network, not a real city's drains. The Navi Mumbai network is an approximation inferred from open map data.</li>
            <li>Storms were invented by us. No real flood event has been used to check it.</li>
            <li>Above about 75 mm/h for hours, the model under-predicts depth. That is outside what it was trained on.</li>
          </ul>
        </Reveal>
      </div>
    </section>
  );
}
