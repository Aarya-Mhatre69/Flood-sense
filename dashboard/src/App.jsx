import { lazy, Suspense, useState, useEffect } from "react";
import axios from "axios";
import { SchematicMap }  from "./components/SchematicMap";
import { RainfallControl } from "./components/RainfallControl";
import { StatsBar }      from "./components/StatsBar";
import { AlertBanner }   from "./components/AlertBanner";
import { DisclaimerBar, ModelStatusBanner, OutageBanner } from "./components/StatusBanners";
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
  if (CONFIG_ERROR) return <div role="alert" className="p-6 text-red-300 bg-gray-950 h-screen">{CONFIG_ERROR}</div>;
  if (cityErr) return <div role="alert" className="p-6 text-orange-200 bg-gray-950 h-screen">API unreachable: {cityErr}</div>;
  if (!cities) return <div className="p-6 text-gray-400 bg-gray-950 h-screen">Connecting to API...</div>;
  if (!cities.length) return <div role="alert" className="p-6 text-orange-200 bg-gray-950 h-screen">No cities are registered on the API.</div>;
  const wanted = new URLSearchParams(window.location.search).get("city");
  const city = cities.find((c) => c.name === wanted) || cities[0];
  return <Dashboard key={city.name} CITY={city.name} cityInfo={city} />;
}

function Dashboard({ CITY, cityInfo }) {
  // Cities without a real-world rainfall location (synthetic / local-frame networks) take a
  // manual rainfall; the API refuses live weather for them.
  const manualOnly = cityInfo.live_rainfall_available === false;
  const [manualRain, setManualRain] = useState(manualOnly ? 20 : null);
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
    <div className="h-screen w-screen bg-gray-950 text-white flex flex-col overflow-hidden">

      <DisclaimerBar text={disclaimer} />

      {CONFIG_ERROR && (
        <div role="alert" className="px-4 py-2 bg-red-950 border-b border-red-700 text-red-200 text-sm font-semibold">
          ⚠ {CONFIG_ERROR}
        </div>
      )}
      <OutageBanner message={outage} />
      <ModelStatusBanner modelStatus={modelStatus} degraded={degraded} synthetic={!!cityInfo.synthetic} />
      {manualOnly && <RainfallControl value={manualRain} onCommit={setManualRain} busy={loading} />}

      <StatsBar
        summary={summary}
        rainfall={rainfall}
        cityName={CITY}
        lastUpdated={lastUpdated}
        dataSource={dataSource}
        modelStatus={modelStatus}
        isStale={isStale}
        ageMs={ageMs}
      />

      <AlertBanner summary={summary} modelStatus={modelStatus} />

      <div className="flex-1 flex overflow-hidden">
        {/* Map column */}
        <div className="flex-1 relative min-w-0">
          {loading && !predictions && !outage && !CONFIG_ERROR && (
            <div className="absolute inset-0 z-20 flex items-center justify-center bg-gray-950">
              <div className="text-center">
                <div className="w-10 h-10 border-2 border-blue-500 border-t-transparent rounded-full
                                animate-spin mx-auto mb-3" />
                <p className="text-gray-400 text-sm">Loading flood model…</p>
              </div>
            </div>
          )}

          {(error || outage) && !predictions && (
            <div className="absolute inset-0 z-20 flex items-center justify-center bg-gray-950">
              <div className="text-center max-w-sm">
                <p className="text-red-400 mb-3">
                  ⚠ {outage ? "No prediction available: live rainfall data is unavailable." : error}
                </p>
                {!CONFIG_ERROR && (
                  <button
                    type="button"
                    onClick={refetch}
                    className="px-4 py-2 bg-gray-800 hover:bg-gray-700 rounded text-sm"
                  >
                    Retry
                  </button>
                )}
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
            <div className="absolute top-3 left-1/2 -translate-x-1/2 z-20
                            bg-yellow-900 border border-yellow-700 text-yellow-300
                            px-3 py-1 rounded-full text-xs flex items-center gap-2">
              <span>{error ? "Refresh failed — showing older data" : "Stale data"}</span>
              <button type="button" onClick={refetch} className="underline hover:text-yellow-100">
                Refresh
              </button>
            </div>
          )}
        </div>

        {/* Scenario panel: sits beside the map in the flex row, no overlap */}
        <Suspense fallback={null}><ScenarioPanel cityName={CITY} totalNodes={summary?.total_nodes} /></Suspense>
      </div>
    </div>
  );
}
