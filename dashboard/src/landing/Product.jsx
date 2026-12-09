import { Reveal } from "./Reveal";

/** The real map + scenario explorer, shown as an app window. `children` is the live panel. */
export function Product({ children }) {
  return (
    <section id="product" className="band band-indigo max-w-[1240px] mx-auto px-5 pt-20 pb-20 sm:py-28">
      <Reveal className="max-w-[46ch]">
        <h2 className="text-4xl sm:text-5xl font-semibold tracking-tight leading-[1.05]">Every drain, on one map</h2>
        <p className="mt-4 text-[var(--muted)] text-lg">Colour shows flood risk. Open the scenario explorer to sweep rainfall from 0 to 200 mm/h and see where flooding starts.</p>
      </Reveal>
      <Reveal className="mt-10 rounded-2xl overflow-hidden border border-white/20 bg-[var(--deep)] shadow-[0_40px_90px_-40px_rgba(8,38,60,0.9)]">
        <div className="h-10 px-4 flex items-center gap-2 bg-[#0a3150] border-b border-white/10">
          <span className="w-2.5 h-2.5 rounded-full bg-white/25" /><span className="w-2.5 h-2.5 rounded-full bg-white/25" /><span className="w-2.5 h-2.5 rounded-full bg-white/25" />
          <span className="ml-3 text-xs text-cyan-100/70 mono">floodsense / drainage map</span>
        </div>
        <div className="flex h-[72dvh] min-h-[460px]">{children}</div>
      </Reveal>
    </section>
  );
}
