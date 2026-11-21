/**
 * useFloodData — polls /api/v1/predict every 5 minutes.
 * Exposes provenance (data_source, model_status, degraded) and an outage flag
 * for HTTP 503 / detail.data_source === "unavailable" (never rendered as zero rain).
 */

import { useState, useEffect, useCallback, useRef } from "react";
import axios from "axios";
import { API_BASE, CONFIG_ERROR } from "../config";

const POLL_INTERVAL_MS = 5 * 60 * 1000;
const STALE_AFTER_MS   = 15 * 60 * 1000; // data older than this is stale

export function useFloodData(cityName = "mumbai") {
  const [data,        setData]        = useState(null);   // full response
  const [loading,     setLoading]     = useState(!CONFIG_ERROR);
  const [error,       setError]       = useState(CONFIG_ERROR);
  const [outage,      setOutage]      = useState(null);   // string when rainfall unavailable
  const [lastFetchOk, setLastFetchOk] = useState(null);
  const [now,         setNow]         = useState(() => Date.now());
  const abortRef = useRef(null);

  const fetchData = useCallback(async () => {
    if (CONFIG_ERROR) return;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      const resp = await axios.post(`${API_BASE}/api/v1/predict`, {
        city_name:     cityName,
        use_live_data: true,
      }, { timeout: 15000, signal: ctrl.signal });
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
        const msg = typeof detail === "string" ? detail : detail?.message;
        setError(msg || err.message || "Failed to fetch predictions");
      }
    } finally {
      if (!ctrl.signal.aborted) setLoading(false);
    }
  }, [cityName]);

  const refetch = useCallback(() => {
    setLoading(true);
    fetchData();
  }, [fetchData]);

  useEffect(() => {
    fetchData();
    const id = setInterval(fetchData, POLL_INTERVAL_MS);
    return () => { clearInterval(id); abortRef.current?.abort(); };
  }, [fetchData]);

  // tick so data age / staleness re-evaluates without a fetch
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 30 * 1000);
    return () => clearInterval(id);
  }, []);

  const generatedAt = data?.timestamp ? new Date(data.timestamp) : null;
  const validTime   = data?.rainfall_valid_time ? new Date(data.rainfall_valid_time) : null;
  // age based on the data itself (rainfall valid time if given, else generation time)
  const refTime  = validTime || generatedAt;
  const ageMs    = refTime && !isNaN(refTime) ? now - refTime.getTime() : null;
  const isStale  = !!data && (!!error || (ageMs != null && ageMs > STALE_AFTER_MS));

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
