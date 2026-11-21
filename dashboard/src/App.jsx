import { useState, useEffect } from "react";
import axios from "axios";
import { FloodMap }      from "./components/FloodMap";
import { StatsBar }      from "./components/StatsBar";
import { AlertBanner }   from "./components/AlertBanner";
import { ScenarioPanel } from "./components/ScenarioPanel";
import { RiskTimeline }  from "./components/RiskTimeline";
import { DisclaimerBar, ModelStatusBanner, OutageBanner } from "./components/StatusBanners";
import { useFloodData }  from "./hooks/useFloodData";
import { API_BASE, CONFIG_ERROR } from "./config";

const CITY = "mumbai";

export default function App() {
  const {
    predictions, summary, rainfall, dataSource, modelStatus, disclaimer, degraded,
    loading, error, outage, lastUpdated, isStale, ageMs, refetch,
  } = useFloodData(CITY);
  const [history, setHistory] = useState([]);

  // Prediction history for timeline (server keeps it in memory only)
  useEffect(() => {
    if (CONFIG_ERROR) return;
    const ctrl = new AbortController();
    const fetchHistory = async () => {
      try {
        const resp = await axios.get(`${API_BASE}/api/v1/cities/${CITY}/history`, { signal: ctrl.signal });
        const d = resp.data;
        setHistory(Array.isArray(d) ? d : (Array.isArray(d?.history) ? d.history : []));
      } catch {
        // history is non-critical
      }
    };
    fetchHistory();
    const id = setInterval(fetchHistory, 5 * 60 * 1000);
    return () => { clearInterval(id); ctrl.abort(); };
  }, []);

  return (
    <div className="h-screen w-screen bg-gray-950 text-white flex flex-col overflow-hidden">

      <DisclaimerBar text={disclaimer} />

      {CONFIG_ERROR && (
        <div role="alert" className="px-4 py-2 bg-red-950 border-b border-red-700 text-red-200 text-sm font-semibold">
          ⚠ {CONFIG_ERROR}
        </div>
      )}
      <OutageBanner message={outage} />
      <ModelStatusBanner modelStatus={modelStatus} degraded={degraded} />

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
            <FloodMap predictions={predictions} />
          </div>

          <div className="absolute bottom-0 left-0 right-0 z-10">
            <RiskTimeline history={history} />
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
        <ScenarioPanel cityName={CITY} totalNodes={summary?.total_nodes} />
      </div>
    </div>
  );
}
