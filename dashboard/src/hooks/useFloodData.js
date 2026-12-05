/**
 * useFloodData - polls /api/v1/predict every 5 minutes (paused while the tab is hidden).
 * Pass manualRain (mm/hr) for cities with no real-world rainfall location; otherwise the
 * API uses live weather. Exposes provenance (data_source, model_status, degraded) and an
 * outage flag for HTTP 503 / detail.data_source === "unavailable" (never shown as zero rain).
 */

import { useState, useEffect, useCallback, useRef } from "react";
import axios from "axios";
import { API_BASE, CONFIG_ERROR } from "../config";
import { apiErrorMessage } from "../utils/apiError";

const POLL_INTERVAL_MS = 5 * 60 * 1000;
// The server caches a prediction for 5 min and we poll every 5 min, so a healthy response
// can be ~10 min old. Anything older than this has missed polls and is stale.
const STALE_AFTER_MS = 15 * 60 * 1000;

export function useFloodData(cityName, manualRain = null) {
  const [data,        setData]        = useState(null);
  const [loading,     setLoading]     = useState(!CONFIG_ERROR);
  const [error,       setError]       = useState(CONFIG_ERROR);
  const [outage,      setOutage]      = useState(null);
  const [lastFetchOk, setLastFetchOk] = useState(null);
  const [now,         setNow]         = useState(() => Date.now());
  const abortRef = useRef(null);

  const fetchData = useCallback(async () => {
    if (CONFIG_ERROR) return;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setLoading(true);
    try {
      const body = manualRain != null
        ? { city_name: cityName, rainfall_mm_per_hour: manualRain, use_live_data: false }
        : { city_name: cityName, use_live_data: true };
      const resp = await axios.post(`${API_BASE}/api/v1/predict`, body, { timeout: 30000, signal: ctrl.signal });
      if (ctrl.signal.aborted) return;
      setData(resp.data);
      setLastFetchOk(new Date());
      setError(null);
      setOutage(null);
    } catch (err) {
      if (axios.isCancel(err) || ctrl.signal.aborted) return;
      const detail = err.response?.data?.detail;
      if (err.response?.status === 503 && detail?.data_source === "unavailable") {
        setOutage(detail.message || detail.error || "Live rainfall data is unavailable; no prediction is shown.");
        setData(null); // do not keep showing old values as if current
        setError(null);
      } else {
        setError(apiErrorMessage(err, "Failed to fetch predictions"));
      }
    } finally {
      if (!ctrl.signal.aborted) setLoading(false);
    }
  }, [cityName, manualRain]);

  const refetch = useCallback(() => { fetchData(); }, [fetchData]);

  useEffect(() => {
    fetchData();
    const tick = () => { if (document.visibilityState !== "hidden") fetchData(); };
    const id = setInterval(tick, POLL_INTERVAL_MS);
    // Catch up when the tab becomes visible again after missing polls.
    const onVis = () => {
      if (document.visibilityState === "visible" && lastRef.current != null
          && Date.now() - lastRef.current > POLL_INTERVAL_MS) fetchData();
    };
    document.addEventListener("visibilitychange", onVis);
    return () => {
      clearInterval(id);
      document.removeEventListener("visibilitychange", onVis);
      abortRef.current?.abort();
    };
  }, [fetchData]);

  const lastRef = useRef(null);
  lastRef.current = lastFetchOk ? lastFetchOk.getTime() : null;

  // tick so data age re-evaluates without a fetch
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 30 * 1000);
    return () => clearInterval(id);
  }, []);

  const generatedAt = data?.timestamp ? new Date(data.timestamp) : null;
  const validTime   = data?.rainfall_valid_time ? new Date(data.rainfall_valid_time) : null;
  // Age of the PREDICTION (when it was computed), not of the rainfall hour it used: that hour
  // can legitimately lie up to 90 min from now.
  const ageMs   = generatedAt && !isNaN(generatedAt) ? now - generatedAt.getTime() : null;
  const isStale = !!data && (!!error || (ageMs != null && ageMs > STALE_AFTER_MS));

  return {
    predictions:  data?.nodes ?? null,
    summary:      data?.summary ?? null,
    rainfall:     data?.current_rainfall_mm_hr ?? null,
    dataSource:   data?.data_source ?? null,
    modelStatus:  data?.model_status ?? null,
    disclaimer:   data?.disclaimer ?? null,
    degraded:     !!data?.degraded,
    rainfallValidTime: validTime,
    lastUpdated:  generatedAt || lastFetchOk,
    ageMs, isStale, loading, error, outage, refetch,
  };
}
