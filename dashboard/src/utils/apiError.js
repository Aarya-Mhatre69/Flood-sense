/** One place to turn an axios error into a short, human message (API envelope: {error, detail}). */
export function apiErrorMessage(err, fallback = "Request failed") {
  const status = err?.response?.status;
  const data = err?.response?.data;
  const detail = data?.detail;
  let msg = null;
  if (typeof detail === "string") msg = detail;
  else if (detail && typeof detail === "object" && !Array.isArray(detail)) msg = detail.message || detail.error;
  else if (Array.isArray(detail) && detail.length) msg = detail.map((d) => d.msg).filter(Boolean).join("; ");
  if (!msg && typeof data?.error === "string") msg = data.error;
  if (status === 429) {
    const ra = err.response.headers?.["retry-after"];
    return msg || `Rate limited${ra ? `, retry in ${ra}s` : ""}.`;
  }
  return msg || err?.message || fallback;
}
