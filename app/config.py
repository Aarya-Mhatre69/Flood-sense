"""
FloodSense — central configuration.
All constants, environment variables, and project-wide paths live here.
Import this module everywhere; never hardcode values in other files.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── Project root ───────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent

# ── Data paths ─────────────────────────────────────────────────────────────────
DATA_DIR        = ROOT / "data"
RAW_DIR         = DATA_DIR / "raw"
GRAPH_DIR       = DATA_DIR / "graph"

for _d in (RAW_DIR, GRAPH_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:      # read-only filesystem: the API only needs to read GRAPH_DIR
        pass

# ── Model ──────────────────────────────────────────────────────────────────────
MODEL_PATH: Path = Path(os.getenv("MODEL_PATH", str(GRAPH_DIR / "model_weights.pt")))

# ── Supabase ───────────────────────────────────────────────────────────────────
SUPABASE_URL:      str = os.getenv("SUPABASE_URL", "")   # keys are read in app/db/supabase_client.py

# ── Environment ────────────────────────────────────────────────────────────────
ENV: str = os.getenv("ENV", "development")

# ── Open-Meteo ─────────────────────────────────────────────────────────────────
OPEN_METEO_BASE_URL:    str = "https://api.open-meteo.com/v1/forecast"

# ── Known Mumbai flood hotspots ────────────────────────────────────────────────
MUMBAI_FLOOD_HOTSPOTS: list[dict] = [
    {"name": "Kurla",          "lat": 19.0726, "lon": 72.8826},
    {"name": "Sion",           "lat": 19.0395, "lon": 72.8614},
    {"name": "Hindmata",       "lat": 19.0176, "lon": 72.8302},
    {"name": "Andheri Subway", "lat": 19.1197, "lon": 72.8468},
    {"name": "Milan Subway",   "lat": 19.1024, "lon": 72.8368},
    {"name": "Matunga",        "lat": 19.0266, "lon": 72.8583},
    {"name": "King's Circle",  "lat": 19.0356, "lon": 72.8539},
    {"name": "Dharavi",        "lat": 19.0437, "lon": 72.8527},
]

# ── Model input window ────────────────────────────────────────────────────────
MODEL_SEQ_LEN:     int = 12    # input timesteps

# ── Hydraulics ─────────────────────────────────────────────────────────────────
CAPACITY_EPSILON:     float = 1e-6   # guard against div-by-zero in capacity_proxy

# ── Cache ──────────────────────────────────────────────────────────────────────
RAINFALL_CACHE_TTL_SECONDS: int = 15 * 60   # 15 minutes
PREDICT_CACHE_TTL_SECONDS:  int = 5 * 60    # 5 minutes
PREDICT_CACHE_MAXSIZE:      int = 64        # responses are large
SCENARIO_CACHE_MAXSIZE:     int = 32
HISTORY_MAXLEN:             int = 500       # summary rows kept per city (in-memory)

# ── API ────────────────────────────────────────────────────────────────────────
API_VERSION:        str = "1.0.0"
RATE_LIMIT_PREDICT: str = os.getenv("RATE_LIMIT_PREDICT", "60/minute")
RATE_LIMIT_SCENARIOS: str = os.getenv("RATE_LIMIT_SCENARIOS", "5/minute")
RATE_LIMIT_DEFAULT: str = os.getenv("RATE_LIMIT_DEFAULT", "120/minute")
MAX_SCENARIOS:      int = int(os.getenv("MAX_SCENARIOS", "25"))   # 0-200 step 10 = 21 values
SCENARIO_BUDGET_S:  float = float(os.getenv("SCENARIO_BUDGET_S", "12"))  # wall-clock cap per /scenarios call
MAX_NODE_RESULT_SCENARIOS: int = 10     # cap when include_nodes=true
SCENARIO_BATCH_SIZE: int = int(os.getenv("SCENARIO_BATCH_SIZE", "8"))
MAX_RAINFALL_MM_HR: float = 500.0

# CORS: explicit origins only (comma separated). Never wildcard + credentials.
CORS_ORIGINS: list[str] = [
    o.strip()
    for o in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://localhost:3001,http://127.0.0.1:3000,http://127.0.0.1:3001",
    ).split(",")
    if o.strip()
]

# ── Result semantics ───────────────────────────────────────────────────────────
FLOODED_DEPTH_M:      float = 0.01   # node counts as flooded above this surface depth
CRITICAL_RISK:        float = 0.9    # flood_risk above which a node is "critical"
SCENARIO_FLOODED_FRACTION: float = 0.10

# Behind a reverse proxy, number of trusted proxy hops that append to X-Forwarded-For
# (Railway/Vercel edge = 1). 0 ignores the header entirely (it is client-controlled).
# TRUST_PROXY=1 is accepted as a legacy alias for 1 hop.
def _proxy_hops() -> int:
    try:
        n = int(os.getenv("TRUSTED_PROXY_HOPS", "0"))
    except ValueError:
        n = 0
    if n == 0 and os.getenv("TRUST_PROXY") == "1":
        n = 1
    return max(0, n)


# Docs/OpenAPI are on unless ENV=production (override with ENABLE_DOCS=1/0).
ENABLE_DOCS: bool = os.getenv("ENABLE_DOCS", "0" if ENV == "production" else "1") == "1"

# ── Rainfall provider resilience ──────────────────────────────────────────────
RAINFALL_HTTP_TIMEOUT_S:   float = 5.0
RAINFALL_BREAKER_THRESHOLD: int = 3      # consecutive failures before opening
RAINFALL_BREAKER_COOLDOWN_S: float = 60.0
RAINFALL_NEGATIVE_CACHE_S:   float = 30.0
RAINFALL_CACHE_MAXSIZE:      int = 256
RAINFALL_GRID_DEG:           float = 0.1     # user lat/lon snapped to this grid (bounds cache keys)
MAX_LIVE_OFFSET_KM:          float = 50.0    # user lat/lon must lie this close to the city's rainfall point
RAINFALL_UPSTREAM_PER_MIN:   int = int(os.getenv("RAINFALL_UPSTREAM_PER_MIN", "30"))  # global Open-Meteo budget

DISCLAIMER: str = (
    "Research prototype. Not validated for operational use and must not be "
    "used for emergency or evacuation decisions."
)
