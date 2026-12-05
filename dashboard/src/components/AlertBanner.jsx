export function AlertBanner({ summary, modelStatus }) {
  const critical = summary?.critical_nodes ?? 0;
  if (critical === 0) return null;
  // Alerts are only raised from a validated model. Otherwise the numbers are demo output and
  // an alarm banner would present them as a warning.
  if (modelStatus !== "validated") {
    return (
      <div role="note" className="px-4 py-1 bg-gray-900 border-b border-gray-700 text-gray-300 text-xs">
        Demo output: model not validated, so flood alerts are suppressed ({critical} node{critical === 1 ? "" : "s"} above the critical risk level in this run).
      </div>
    );
  }

  return (
    <div role="alert" className="flex items-center gap-3 px-4 py-2 bg-red-950 border-b border-red-800 text-red-300">
      <span className="text-red-400 text-lg" aria-hidden="true">⚠</span>
      <span className="font-semibold">
        Model output — {critical} critical node{critical > 1 ? "s" : ""} flagged
      </span>
      <span className="text-red-400 text-sm">
        Highest risk area: {summary.highest_risk_area}
      </span>
      <span className="ml-auto text-sm text-red-500">
        Max risk: {((summary.max_flood_risk ?? 0) * 100).toFixed(1)}%
        {summary.max_flood_depth_m != null && ` · max depth ${Number(summary.max_flood_depth_m).toFixed(2)} m`}
      </span>
    </div>
  );
}
