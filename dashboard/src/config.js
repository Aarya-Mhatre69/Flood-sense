const RAW = import.meta.env.VITE_API_URL;

// In production builds VITE_API_URL must be set explicitly; never fall back to localhost.
export const CONFIG_ERROR =
  !RAW && import.meta.env.PROD
    ? "VITE_API_URL is not set for this production build. The dashboard cannot reach the API."
    : null;

export const API_BASE = (RAW || (import.meta.env.PROD ? "" : "http://localhost:8000")).replace(/\/+$/, "");

export const MAPBOX_TOKEN = import.meta.env.VITE_MAPBOX_TOKEN || "";
export const DISCLAIMER_TEXT = "Research prototype — not for emergency decisions";
