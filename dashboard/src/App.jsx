import { lazy, Suspense, useState, useEffect } from "react";
import axios from "axios";
import { SchematicMap }  from "./components/SchematicMap";
import { Nav } from "./landing/Nav";
import { Hero } from "./landing/Hero";
import { TechStrip } from "./landing/TechStrip";
import { HowItWorks } from "./landing/HowItWorks";
import { Product } from "./landing/Product";
import { Evidence } from "./landing/Evidence";
import { Plans } from "./landing/Plans";
import { Faq } from "./landing/Faq";
import { Footer } from "./landing/Footer";
import { statusNotes } from "./components/StatusBanners";
import { useFloodData }  from "./hooks/useFloodData";
import { API_BASE, CONFIG_ERROR, MAPBOX_TOKEN } from "./config";

// Heavy chunks (mapbox-gl, recharts) load on demand.
const FloodMap      = lazy(() => import("./components/FloodMap").then((m) => ({ default: m.FloodMap })));
const ScenarioPanel = lazy(() => import("./components/ScenarioPanel").then((m) => ({ default: m.ScenarioPanel })));
const RiskTimeline  = lazy(() => import("./components/RiskTimeline").then((m) => ({ default: m.RiskTimeline })));

// Pick the city from the API (first registered one, or ?city=<name> if it exists). Never hard-code a place.
export default function App() {
  const [cities, setCities] = useState(null);
  const [cityErr, setCityErr] = useState(null);
  useEffect(() => {
    if (CONFIG_ERROR) return;
    const ctrl = new AbortController();
    axios.get(`${API_BASE}/api/v1/cities`, { signal: ctrl.signal })
      .then((r) => setCities(Array.isArray(r.data) ? r.data : []))
      .catch((e) => { if (!ctrl.signal.aborted) setCityErr(e?.message || "Could not reach the API"); });
    return () => ctrl.abort();
  }, []);
  if (CONFIG_ERROR) return <div role="alert" className="notice m-6">{CONFIG_ERROR}</div>;
  if (cityErr) return <div role="alert" className="notice m-6">API unreachable: {cityErr}</div>;
  if (!cities) return <div className="p-6 text-[var(--muted)]">Connecting to API...</div>;
  if (!cities.length) return <div role="alert" className="notice m-6">No cities are registered on the API.</div>;
  const wanted = new URLSearchParams(window.location.search).get("city");
  // Default to a fully synthetic-ground-truth city; approximate real-area networks are opt-in via ?city=
  const city = cities.find((c) => c.name === wanted) || cities.find((c) => c.data_source !== "approximate_osm") || cities[0];
  return <Dashboard key={city.name} CITY={city.name} cityInfo={city} />;
}

function Dashboard({ CITY, cityInfo }) {
  // Cities without a real-world rainfall location (synthetic / local-frame networks) take a
  // manual rainfall; the API refuses live weather for them.
  const manualOnly = cityInfo.live_rainfall_available === false;
  const [manualRain, setManualRain] = useState(manualOnly ? 45 : null);
  const schematic = !!cityInfo.coords_are_local || !MAPBOX_TOKEN;
  const schematicReason = cityInfo.coords_are_local
    ? "This network uses a local coordinate frame, so no basemap is shown."
    : "No Mapbox token is configured, so no basemap is shown.";
  const {
    predictions, summary, rainfall, dataSource, modelStatus, disclaimer, degraded,
    loading, error, outage, lastUpdated, isStale, ageMs, refetch,
  } = useFloodData(CITY, manualRain);
  const [history, setHistory] = useState([]);

  // Prediction history for timeline (server keeps it in memory only)
  useEffect(() => {
    if (CONFIG_ERROR) return;
    const ctrl = new AbortController();
    const fetchHistory = async () => {
      try {
        const resp = await axios.get(`${API_BASE}/api/v1/cities/${CITY}/history`, { signal: ctrl.signal });
        setHistory(Array.isArray(resp.data) ? resp.data : []);
      } catch {
        // history is non-critical
      }
    };
    fetchHistory();
    const id = setInterval(fetchHistory, 5 * 60 * 1000);
    return () => { clearInterval(id); ctrl.abort(); };
  }, [CITY]);

  return (
    <div>
      <Nav />
      {CONFIG_ERROR && <div role="alert" className="notice notice-red">{CONFIG_ERROR}</div>}

      <main>
        <Hero summary={summary} rainfall={rainfall} manualOnly={manualOnly} manualRain={manualRain} onRain={setManualRain}
          loading={loading} modelStatus={modelStatus} cityName={CITY} disclaimer={disclaimer}
          notes={statusNotes({ modelStatus, degraded, synthetic: !!cityInfo.synthetic, approximate: cityInfo.data_source === "approximate_osm", outage })} />
        <TechStrip />
        <HowItWorks />
        <Product>
          <div className="flex-1 relative min-w-0">
            {loading && !predictions && !outage && !CONFIG_ERROR && (
              <div className="absolute inset-0 z-20 flex items-center justify-center bg-[#08263c]/80">
                <p className="text-cyan-50 text-sm">Loading flood model...</p>
              </div>
            )}
            {(error || outage) && !predictions && (
              <div className="absolute inset-0 z-20 flex items-center justify-center bg-[#08263c]/90">
                <div className="text-center max-w-sm">
                  <p className="text-rose-200 mb-3">{outage ? "No prediction available: live rainfall data is unavailable." : error}</p>
                  {!CONFIG_ERROR && <button type="button" onClick={refetch} className="btn btn-primary !py-2">Retry</button>}
                </div>
              </div>
            )}
            <div className="absolute inset-0">
              {schematic ? (
                <SchematicMap city={CITY} predictions={predictions} reason={schematicReason} />
              ) : (
                <Suspense fallback={null}>
                  <FloodMap predictions={predictions} center={[cityInfo.center_lon, cityInfo.center_lat]} synthetic={!!cityInfo.synthetic} />
                </Suspense>
              )}
            </div>
            <div className="absolute bottom-0 left-0 right-0 z-10">
              <Suspense fallback={null}><RiskTimeline history={history} /></Suspense>
            </div>
            {isStale && predictions && (
              <div className="absolute top-3 left-1/2 -translate-x-1/2 z-20 bg-amber-300 text-slate-900 px-3 py-1 rounded-full text-xs flex items-center gap-2">
                <span>{error ? "Refresh failed, showing older data" : "Stale data"}</span>
                <button type="button" onClick={refetch} className="underline">Refresh</button>
              </div>
            )}
          </div>
          <Suspense fallback={null}><ScenarioPanel cityName={CITY} totalNodes={summary?.total_nodes} /></Suspense>
        </Product>
        <Evidence />
        <Plans />
        <Faq />
      </main>
      <Footer disclaimer={disclaimer} />
    </div>
  );
}
