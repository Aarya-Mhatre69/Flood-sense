export function AlertBanner({ summary, modelStatus }) {
  const critical = summary?.critical_nodes ?? 0;
  if (critical === 0) return null;
  const caveat = modelStatus && modelStatus !== "validated";

  return (
    <div role="alert" className="flex items-center gap-3 px-4 py-2 bg-red-950 border-b border-red-800 text-red-300">
      <span className="text-red-400 text-lg" aria-hidden="true">⚠</span>
      <span className="font-semibold">
        {caveat ? "MODEL OUTPUT (not validated)" : "Model output"} — {critical} critical node{critical > 1 ? "s" : ""} flagged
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
