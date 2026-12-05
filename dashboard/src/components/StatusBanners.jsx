import { DISCLAIMER_TEXT } from "../config";

export function DisclaimerBar({ text }) {
  return (
    <div role="note" className="px-4 py-1 bg-amber-950 border-b border-amber-800 text-amber-300 text-xs text-center font-medium">
      {DISCLAIMER_TEXT}
      {text && text !== DISCLAIMER_TEXT ? <span className="text-amber-400/80"> — {text}</span> : null}
    </div>
  );
}

export function ModelStatusBanner({ modelStatus, degraded, synthetic }) {
  const items = [];
  if (modelStatus === "unavailable") {
    items.push("MODEL UNAVAILABLE — no trained model is loaded. Displayed values are not predictions.");
  } else if (modelStatus === "unvalidated") {
    items.push("UNVALIDATED MODEL — outputs have not been validated against ground truth. Do not rely on them.");
  } else if (modelStatus === "underperforms_baseline") {
    items.push("EXPERIMENTAL MODEL — on held-out SWMM events it is less accurate than simple baselines. Outputs are for demonstration only.");
  } else if (modelStatus === "failed_sanity") {
    items.push("MODEL FAILED SANITY CHECKS (e.g. flooding at zero rainfall) — outputs are not meaningful predictions.");
  } else if (modelStatus && modelStatus !== "validated") {
    items.push(`Model status: ${modelStatus}`);
  }
  if (synthetic) items.push("SYNTHETIC NETWORK — nodes come from a generated test network, not a real drainage system.");
  if (degraded) items.push("Results are degraded (partial or fallback inputs).");
  if (items.length === 0) return null;
  return (
    <div role="alert" className="px-4 py-2 bg-orange-950 border-b border-orange-700 text-orange-200 text-sm font-semibold">
      {items.map((t) => <div key={t}>⚠ {t}</div>)}
    </div>
  );
}

export function OutageBanner({ message }) {
  if (!message) return null;
  return (
    <div role="alert" className="px-4 py-2 bg-red-950 border-b border-red-700 text-red-200 text-sm font-semibold">
      ⚠ Live rainfall data unavailable — no prediction can be shown. {message}
    </div>
  );
}
