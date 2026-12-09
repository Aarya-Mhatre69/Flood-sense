import { Reveal } from "./Reveal";

const STEPS = [
  ["Enter the rain", "Type a rainfall rate, or let FloodSense read the live forecast for a city. Rain is measured in millimetres per hour."],
  ["Read the network", "A graph neural network, trained on thousands of simulated storms, passes water along the pipes from drain to drain."],
  ["See what floods", "You get water depth and flood risk at every drain, on a map, in about a quarter of a second."],
];

export function HowItWorks() {
  return (
    <section id="how" className="band band-navy max-w-[1240px] mx-auto px-5 py-20 sm:py-28 grid lg:grid-cols-[4fr_7fr] gap-10 lg:gap-20">
      <Reveal className="lg:sticky lg:top-28 self-start">
        <h2 className="text-4xl sm:text-5xl font-semibold tracking-tight leading-[1.05]">A drainage simulator, without the wait</h2>
        <p className="mt-4 text-[var(--muted)] max-w-[40ch]">
          Engineers simulate storms with EPA SWMM, which is accurate and slow. FloodSense learns from those simulations so answers come back at once.
        </p>
      </Reveal>
      <div>
        {STEPS.map(([t, d], i) => (
          <Reveal key={t} className="py-8 border-t border-[var(--line)] first:border-t-0 first:pt-0">
            <h3 className="text-2xl sm:text-3xl font-semibold tracking-tight">{t}</h3>
            <p className="mt-2 text-[var(--muted)] max-w-[52ch] text-lg">{d}</p>
          </Reveal>
        ))}
      </div>
    </section>
  );
}
