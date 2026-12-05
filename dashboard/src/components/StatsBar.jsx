import { useEffect, useRef, useState } from "react";

function CountUp({ value }) {
  const [display, setDisplay] = useState(value);
  const prev = useRef(value);

  useEffect(() => {
    if (value === prev.current) return;
    const start = prev.current;
    const end   = value;
    const dur   = 600;
    const step  = 16;
    const steps = dur / step;
    let i = 0;
    const timer = setInterval(() => {
      i++;
      setDisplay(Math.round(start + (end - start) * (i / steps)));
      if (i >= steps) { setDisplay(end); clearInterval(timer); }
    }, step);
    prev.current = value;
    return () => { clearInterval(timer); setDisplay(value); };
  }, [value]);

  return <span>{display?.toLocaleString()}</span>;
}

export function StatsBar({ summary, rainfall, cityName, lastUpdated, dataSource, modelStatus, isStale, ageMs }) {
  const critical = summary?.critical_nodes ?? 0;
  const alarm = critical > 0 && modelStatus === "validated";

  return (
    <div className={`
      flex items-center justify-between px-4 py-2 bg-gray-900 border-b
      ${alarm ? "border-l-4 border-l-red-500 animate-pulse-border border-gray-700" : "border-gray-700"}
    `}>
      {/* Left: city info */}
      <div className="flex items-center gap-3 text-sm text-gray-400">
        <span className="font-semibold text-white capitalize">{cityName}</span>
        <span className="text-gray-500">|</span>
        {lastUpdated && (
          <span>{lastUpdated.toLocaleTimeString()}</span>
        )}
        {isStale && (
          <span className="px-1.5 py-0.5 bg-yellow-900 text-yellow-400 rounded text-xs">
            stale data{ageMs != null ? ` (${Math.round(ageMs / 60000)} min old)` : ""}
          </span>
        )}
        <span className="px-1.5 py-0.5 bg-gray-800 text-gray-400 rounded text-xs" title="Rainfall data source">
          {dataSource || "no data"}
        </span>
        <span
          className={`px-1.5 py-0.5 rounded text-xs font-semibold ${
            modelStatus === "validated" ? "bg-green-900 text-green-300" : "bg-orange-900 text-orange-300"
          }`}
          title="Model validation status"
        >
          model: {modelStatus || "unknown"}
        </span>
      </div>

      {/* Center: flood stats */}
      <div className="flex items-center gap-5 text-sm">
        <span className="text-gray-400">
          Flooded{modelStatus !== "validated" ? " (demo)" : ""}:{" "}
          <span className="text-yellow-400 font-mono">
            <CountUp value={summary?.flooded_nodes ?? 0} />
          </span>
          <span className="text-gray-500 mx-0.5">/</span>
          <span className="text-gray-500">{summary?.total_nodes?.toLocaleString() ?? "—"}</span>
        </span>
        <span className="text-gray-400">
          Critical:{" "}
          <span className={`font-mono ${critical > 0 ? "text-red-400" : "text-gray-500"}`}>
            <CountUp value={critical} />
          </span>
        </span>
        <span className="text-gray-400">
          Max risk:{" "}
          <span className="text-orange-400 font-mono">
            {((summary?.max_flood_risk ?? 0) * 100).toFixed(1)}%
          </span>
        </span>
      </div>

      {/* Right: rainfall + inference */}
      <div className="flex items-center gap-4 text-sm text-gray-400">
        <span>
          Rainfall:{" "}
          <span className="text-blue-400 font-mono">
            {rainfall != null ? `${Number(rainfall).toFixed(1)} mm/hr` : "—"}
          </span>
        </span>
        <span>
          Compute:{" "}
          <span className="text-green-400 font-mono">
            {summary?.inference_time_ms?.toFixed(1) ?? "—"}ms
          </span>
        </span>
      </div>
    </div>
  );
}
