const REPO = "https://github.com/Aarya-Mhatre69/Flood-sense";

export function Footer({ disclaimer }) {
  return (
    <footer className="border-t border-white/15 bg-black/20">
      <div className="max-w-[1240px] mx-auto px-5 py-12 grid md:grid-cols-[2fr_1fr_1fr] gap-10 text-sm">
        <div>
          <p className="text-xl font-semibold tracking-tight">FloodSense</p>
          <p className="mt-3 text-[var(--muted)] max-w-[46ch]">{disclaimer || "Research prototype. Not validated for operational use and must not be used for emergency or evacuation decisions."}</p>
        </div>
        <div>
          <p className="font-semibold">Project</p>
          <ul className="mt-3 space-y-2 text-[var(--muted)]">
            <li><a className="hover:text-[var(--ink)]" href={REPO}>GitHub</a></li>
            <li><a className="hover:text-[var(--ink)]" href={`${REPO}/blob/main/docs/DEPLOY.md`}>Deploy guide</a></li>
            <li><a className="hover:text-[var(--ink)]" href={`${REPO}/blob/main/LICENSE`}>MIT licence</a></li>
          </ul>
        </div>
        <div>
          <p className="font-semibold">Data and tools</p>
          <ul className="mt-3 space-y-2 text-[var(--muted)]">
            <li>Rainfall: Open-Meteo</li>
            <li>Maps: OpenStreetMap contributors</li>
            <li>Drainage simulation: EPA SWMM</li>
          </ul>
        </div>
      </div>
    </footer>
  );
}
