import { Reveal } from "./Reveal";

const QA = [
  ["Is this a flood warning system?", "No. It is a research prototype. Do not use it for evacuation or emergency decisions. Follow your local authority's warnings."],
  ["Which cities does it cover?", "Today the live model runs on a generated test network. A Navi Mumbai network inferred from OpenStreetMap roads and a terrain model is being trained. It is an approximation, not the real drainage system."],
  ["Where does the rainfall come from?", "For cities with real coordinates, FloodSense reads the current rainfall from Open-Meteo. For the test network you set the rain yourself."],
  ["Why not just run the simulator?", "You can, and engineers do. A SWMM run takes seconds to minutes. The model answers in about a quarter of a second, which suits exploring many rain levels quickly."],
  ["How accurate is it?", "On held-out simulated storms, flood detection scores 0.95 F1. That compares against the simulator, not against real floods. See the evidence section for limits."],
  ["Can I add my own city?", "Yes. Build a SWMM network, generate storms, train, and the API loads the model for that city. The repository has scripts for each step."],
];

export function Faq() {
  return (
    <section id="faq" className="max-w-[900px] mx-auto px-5 pt-20 pb-20 sm:py-28">
      <Reveal><h2 className="text-4xl sm:text-5xl font-semibold tracking-tight leading-[1.05]">Questions</h2></Reveal>
      <div className="mt-8 divide-y divide-[var(--line)] border-y border-[var(--line)]">
        {QA.map(([q, a]) => (
          <details key={q} className="group py-5">
            <summary className="flex cursor-pointer list-none items-center justify-between gap-4 text-lg sm:text-xl font-semibold">
              {q}
              <span aria-hidden="true" className="shrink-0 w-8 h-8 rounded-full border border-[var(--line)] grid place-items-center text-xl transition-transform group-open:rotate-45">+</span>
            </summary>
            <p className="mt-3 text-[var(--muted)] text-lg max-w-[62ch]">{a}</p>
          </details>
        ))}
      </div>
    </section>
  );
}
