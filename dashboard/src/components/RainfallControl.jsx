import { useState } from "react";

/**
 * Manual rainfall input for cities with no real-world rainfall location (synthetic /
 * local-frame networks). Commits on button press (or Enter), so it never spams the API.
 */
export function RainfallControl({ value, onCommit, busy }) {
  const [draft, setDraft] = useState(value);
  const dirty = draft !== value;
  const set = (v) => setDraft(Math.max(0, Math.min(500, Number.isFinite(v) ? v : 0)));
  return (
    <div
      className="flex flex-wrap items-center gap-3 px-4 py-2 bg-gray-900 border-b border-gray-700 text-sm text-gray-300"
      data-testid="rainfall-control"
    >
      <label htmlFor="manual-rain" className="whitespace-nowrap">
        Rainfall (manual). This network has no real-world location, so live weather is not used.
      </label>
      <input
        id="manual-rain" type="range" min={0} max={200} step={1} value={Math.min(draft, 200)}
        aria-valuetext={`${draft} millimetres per hour`}
        onChange={(e) => set(Number(e.target.value))}
        className="w-48 accent-blue-500"
      />
      <input
        type="number" min={0} max={500} step={1} value={draft} aria-label="Rainfall in mm per hour"
        onChange={(e) => set(Number(e.target.value))}
        onKeyDown={(e) => { if (e.key === "Enter" && dirty) onCommit(draft); }}
        className="w-20 px-2 py-0.5 bg-gray-800 border border-gray-600 rounded font-mono text-blue-300"
      />
      <span className="text-gray-400">mm/hr</span>
      <button
        type="button" disabled={!dirty || busy} onClick={() => onCommit(draft)}
        className="px-3 py-1 rounded bg-blue-600 hover:bg-blue-500 disabled:bg-gray-700 disabled:text-gray-400 text-white"
      >
        {busy ? "Running..." : "Apply"}
      </button>
    </div>
  );
}
