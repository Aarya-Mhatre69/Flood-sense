import { Reveal } from "./Reveal";

const REPO = "https://github.com/Aarya-Mhatre69/Flood-sense";

export function Plans() {
  return (
    <section className="band band-cobalt max-w-[1240px] mx-auto px-5 pt-20 pb-20 sm:py-28">
      <Reveal className="max-w-[44ch]">
        <h2 className="text-4xl sm:text-5xl font-semibold tracking-tight leading-[1.05]">Run it on your own city</h2>
        <p className="mt-4 text-[var(--muted)] text-lg">FloodSense is open source under the MIT licence. You need a drainage network and a few hours of simulation time.</p>
      </Reveal>
      <div className="mt-10 grid lg:grid-cols-[3fr_2fr] gap-4">
        <Reveal className="rounded-2xl p-8 text-white bg-[#1457b8] border border-white/20">
          <h3 className="text-3xl font-semibold">Self-host</h3>
          <p className="mt-1 text-cyan-50/90">Free</p>
          <ul className="mt-6 space-y-2 text-cyan-50/90 list-disc pl-5">
            <li>API, dashboard and training code</li>
            <li>One-command deploy with Docker and Caddy</li>
            <li>Bring your own SWMM model or build one from OpenStreetMap</li>
          </ul>
          <div className="mt-8 flex flex-wrap gap-3">
            <a href={REPO} className="btn !bg-white !text-[#05283b] hover:!bg-cyan-100">View on GitHub</a>
            <a href={`${REPO}/blob/main/docs/DEPLOY.md`} className="btn border border-white/30 text-white hover:bg-white/10">Read the deploy guide</a>
          </div>
        </Reveal>
        <Reveal className="card p-8">
          <h3 className="text-2xl font-semibold">Hosted</h3>
          <p className="mt-1 text-[var(--muted)]">Not available yet</p>
          <p className="mt-6 text-[var(--muted)]">There is no hosted service or support plan today. If you want one, open an issue on GitHub and say what you need.</p>
        </Reveal>
      </div>
    </section>
  );
}
