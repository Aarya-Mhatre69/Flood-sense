import { DISCLAIMER_TEXT } from "../config";

export function DisclaimerBar({ text }) {
  return (
    <div role="note" className="px-4 py-1.5 bg-[#041a2c] text-amber-200 text-xs text-center font-medium">
      {text || DISCLAIMER_TEXT}
    </div>
  );
}

export function ModelStatusBanner({ modelStatus, degraded, synthetic }) {
  const items = [];
  if (modelStatus === "unavailable") {
    items.push("MODEL UNAVAILABLE - no trained model is loaded. Displayed values are not predictions.");
  } else if (modelStatus === "unvalidated") {
    items.push("UNVALIDATED MODEL - outputs have not been validated against ground truth. Do not rely on them.");
  } else if (modelStatus === "underperforms_baseline") {
    items.push("EXPERIMENTAL MODEL - on held-out SWMM events it is less accurate than simple baselines. Outputs are for demonstration only.");
  } else if (modelStatus === "failed_sanity") {
    items.push("MODEL FAILED SANITY CHECKS (e.g. flooding at zero rainfall) - outputs are not meaningful predictions.");
  } else if (modelStatus && modelStatus !== "validated") {
    items.push(`Model status: ${modelStatus}`);
  }
  if (synthetic) items.push("SYNTHETIC NETWORK - nodes come from a generated test network, not a real drainage system.");
  if (degraded) items.push("Results are degraded (partial or fallback inputs).");
  if (items.length === 0) return null;
  return (
    <div role="alert" className="notice">
      {items.map((t) => <div key={t}>{t}</div>)}
    </div>
  );
}

export function OutageBanner({ message }) {
  if (!message) return null;
  return (
    <div role="alert" className="notice notice-red">
      Live rainfall data unavailable - no prediction can be shown. {message}
    </div>
  );
}

/** Compact list of everything the user must know about the output (replaces the old full-width banners). */
export function statusNotes({ modelStatus, degraded, synthetic, approximate, outage }) {
  const out = [];
  if (outage) out.push(`Live rainfall data unavailable, no prediction can be shown. ${outage}`);
  if (modelStatus === "unavailable") out.push("Model unavailable: displayed values are not predictions.");
  else if (modelStatus === "unvalidated") out.push("Unvalidated model: outputs have not been checked against ground truth.");
  else if (modelStatus === "underperforms_baseline") out.push("Experimental model: less accurate than simple baselines on held-out storms.");
  else if (modelStatus === "failed_sanity") out.push("Model failed sanity checks: outputs are not meaningful predictions.");
  else if (modelStatus && modelStatus !== "validated") out.push(`Model status: ${modelStatus}`);
  if (synthetic) out.push("Synthetic test network, not a real drainage system.");
  if (approximate) out.push("Approximate drain network inferred from open data, not the real system. Experimental: compared with SWMM it over-reports flooding at moderate rain (20 to 40 mm/h).");
  if (degraded) out.push("Results are degraded (partial or fallback inputs).");
  return out;
}
