const LINKS = [["How it works", "#how"], ["Product", "#product"], ["Evidence", "#evidence"], ["FAQ", "#faq"]];

/** Small floating pill so the hero scene gets the whole screen. */
export function Nav() {
  return (
    <header className="fixed top-3 left-0 right-0 z-40 px-3 pointer-events-none">
      <nav aria-label="Main" className="pointer-events-auto mx-auto max-w-[760px] h-14 pl-4 pr-2 rounded-2xl flex items-center justify-between gap-4 glass">
        <a href="#top" className="flex items-center gap-2 font-semibold text-lg tracking-tight text-white">
          <svg width="24" height="24" viewBox="0 0 26 26" aria-hidden="true"><rect width="26" height="26" rx="8" fill="#26c6de" /><path d="M4 15c3-4 5 4 9 0s5 4 9 0" stroke="#05283b" strokeWidth="2.4" fill="none" strokeLinecap="round" /></svg>
          FloodSense
        </a>
        <ul className="hidden md:flex items-center gap-6 text-sm font-medium text-cyan-50/90">
          {LINKS.map(([t, h]) => <li key={h}><a href={h} className="hover:text-white">{t}</a></li>)}
        </ul>
        <a href="#product" className="btn btn-primary !py-2 !px-4 text-sm">Drain map</a>
      </nav>
    </header>
  );
}
