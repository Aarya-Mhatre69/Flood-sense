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
PROCESSED_DIR   = DATA_DIR / "processed"
GRAPH_DIR       = DATA_DIR / "graph"

for _d in (RAW_DIR, PROCESSED_DIR, GRAPH_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── Model ──────────────────────────────────────────────────────────────────────
MODEL_PATH: Path = Path(os.getenv("MODEL_PATH", str(GRAPH_DIR / "model_weights.pt")))

# ── Supabase ───────────────────────────────────────────────────────────────────
SUPABASE_URL:      str = os.getenv("SUPABASE_URL", "")
SUPABASE_ANON_KEY: str = os.getenv("SUPABASE_ANON_KEY", "")
SUPABASE_SERVICE_ROLE_KEY: str = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")  # writes only; never exposed

# ── Environment ────────────────────────────────────────────────────────────────
ENV: str = os.getenv("ENV", "development")

# ── Open-Meteo ─────────────────────────────────────────────────────────────────
OPEN_METEO_BASE_URL:    str = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE_URL: str = "https://archive-api.open-meteo.com/v1/archive"

# ── Mumbai bounding box ────────────────────────────────────────────────────────
MUMBAI_BBOX: dict = {
    "north": 19.272,
    "south": 18.894,
    "east":  72.979,
    "west":  72.776,
}

MUMBAI_CENTER_LAT: float = 19.076
MUMBAI_CENTER_LON: float = 72.877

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

# ── Monsoon months (June–September) ───────────────────────────────────────────
MONSOON_MONTHS: list[int] = [6, 7, 8, 9]

# ── GNN hyper-parameters ───────────────────────────────────────────────────────
MODEL_SEQ_LEN:     int = 12    # input timesteps
PRED_STEPS:        int = 4     # output horizon
NODE_FEATURE_DIM:  int = 8
EDGE_FEATURE_DIM:  int = 3
HIDDEN_DIM:        int = 32
GNN_NUM_LAYERS:    int = 3
GNN_NUM_HEADS:     int = 4
DROPOUT:           float = 0.1

# ── Hydraulics ─────────────────────────────────────────────────────────────────
FLOOD_THRESHOLD_MM:   float = 50.0   # mm/hr above which flooding is likely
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
RATE_LIMIT_SCENARIOS: str = os.getenv("RATE_LIMIT_SCENARIOS", "10/minute")
RATE_LIMIT_DEFAULT: str = os.getenv("RATE_LIMIT_DEFAULT", "120/minute")
MAX_SCENARIOS:      int = 100
MAX_NODE_RESULT_SCENARIOS: int = 10     # cap when include_nodes=true
SCENARIO_BATCH_SIZE: int = int(os.getenv("SCENARIO_BATCH_SIZE", "8"))
MAX_RAINFALL_MM_HR: float = 500.0

# CORS: explicit origins only (comma separated). Never wildcard + credentials.
CORS_ORIGINS: list[str] = [
    o.strip()
    for o in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
    ).split(",")
    if o.strip()
]

# ── Result semantics ───────────────────────────────────────────────────────────
FLOODED_DEPTH_M:      float = 0.01   # node counts as flooded above this surface depth
CRITICAL_RISK:        float = 0.9    # flood_risk above which a node is "critical"
SCENARIO_FLOODED_FRACTION: float = 0.10

# ── Rainfall provider resilience ──────────────────────────────────────────────
RAINFALL_HTTP_TIMEOUT_S:   float = 5.0
RAINFALL_BREAKER_THRESHOLD: int = 3      # consecutive failures before opening
RAINFALL_BREAKER_COOLDOWN_S: float = 60.0
RAINFALL_NEGATIVE_CACHE_S:   float = 30.0

DISCLAIMER: str = (
    "Research prototype. Not validated for operational use and must not be "
    "used for emergency or evacuation decisions."
)
