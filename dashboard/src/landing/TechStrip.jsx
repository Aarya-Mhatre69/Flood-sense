const LOGOS = [
  ["PyTorch", "pytorch"], ["OpenStreetMap", "openstreetmap"], ["FastAPI", "fastapi"], ["React", "react"],
];
export function TechStrip() {
  return (
    <section aria-label="Built with" className="border-y border-white/15 bg-white/5">
      <div className="max-w-[1240px] mx-auto px-5 py-7 flex flex-wrap items-center justify-center gap-x-12 gap-y-5">
        <p className="text-sm font-semibold text-[var(--muted)]">Built on open tools and data</p>
        {LOGOS.map(([name, slug]) => (
          <img key={slug} src={`https://cdn.simpleicons.org/${slug}/a3c9d8`} alt={name} height="28" width="28" loading="lazy" className="h-7 w-auto opacity-80" />
        ))}
      </div>
    </section>
  );
}
