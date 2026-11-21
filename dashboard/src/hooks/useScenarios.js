/**
 * useScenarios — calls /api/v1/scenarios. Latest request wins (older ones aborted).
 */

import { useState, useCallback, useRef, useEffect } from "react";
import axios from "axios";
import { API_BASE, CONFIG_ERROR } from "../config";

export function useScenarios(cityName = "mumbai") {
  const [results,   setResults]   = useState(null);
  const [meta,      setMeta]      = useState(null); // total_nodes, model_status, disclaimer
  const [loading,   setLoading]   = useState(false);
  const [error,     setError]     = useState(null);
  const [threshold, setThreshold] = useState(null);
  const abortRef = useRef(null);
  const seqRef   = useRef(0);

  useEffect(() => () => abortRef.current?.abort(), []);

  const runScenarios = useCallback(async (rainfallValues) => {
    if (CONFIG_ERROR) { setError(CONFIG_ERROR); return; }
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const seq = ++seqRef.current;
    setLoading(true);
    setError(null);
    try {
      const resp = await axios.post(`${API_BASE}/api/v1/scenarios`, {
        city_name:          cityName,
        rainfall_scenarios: rainfallValues,
      }, { timeout: 60000, signal: ctrl.signal });
      if (seq !== seqRef.current) return;
      setResults(resp.data.results);
      setThreshold(resp.data.optimal_threshold_mm ?? null);
      setMeta({
        total_nodes:  resp.data.total_nodes,
        model_status: resp.data.model_status,
        disclaimer:   resp.data.disclaimer,
      });
    } catch (err) {
      if (axios.isCancel(err) || seq !== seqRef.current) return;
      const detail = err.response?.data?.detail;
      setError((typeof detail === "string" ? detail : detail?.message) || err.message || "Scenario run failed");
    } finally {
      if (seq === seqRef.current) setLoading(false);
    }
  }, [cityName]);

  const runSingleScenario = useCallback((mm) => runScenarios([mm]), [runScenarios]);

  const runFullSweep = useCallback(() => {
    const values = Array.from({ length: 21 }, (_, i) => i * 10);  // 0-200 step 10 (<=100 allowed)
    return runScenarios(values);
  }, [runScenarios]);

  return { results, meta, loading, error, threshold, runSingleScenario, runFullSweep };
}
