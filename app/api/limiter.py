"""Shared slowapi limiter (separate module to avoid circular imports)."""

import os

from slowapi import Limiter
from slowapi.util import get_remote_address

import app.config as config


def client_key(request) -> str:
    """Client IP for rate limiting. Behind a trusted proxy (set TRUST_PROXY=1, e.g. on
    Railway) use the first X-Forwarded-For hop; otherwise ignore the spoofable header."""
    if os.getenv("TRUST_PROXY") == "1":
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            return xff.split(",")[0].strip()
    return get_remote_address(request)

# Limits are read at request time so env/config changes (and tests) take effect.
limiter = Limiter(
    key_func=client_key,
    default_limits=[lambda: config.RATE_LIMIT_DEFAULT],
)


def predict_limit() -> str:
    return config.RATE_LIMIT_PREDICT


def scenarios_limit() -> str:
    return config.RATE_LIMIT_SCENARIOS
