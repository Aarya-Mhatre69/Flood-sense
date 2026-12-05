"""Shared slowapi limiter (separate module to avoid circular imports)."""

from slowapi import Limiter
from slowapi.util import get_remote_address

import app.config as config


def client_key(request) -> str:
    """Client identity for rate limiting.

    X-Forwarded-For is only trusted when TRUSTED_PROXY_HOPS=n > 0 (n proxies we operate
    each append the address they saw). The client controls everything to the LEFT of
    those entries, so the identity is the n-th entry from the RIGHT. If the header has
    fewer than n entries it did not come through our proxy: use the socket peer.
    """
    hops = config._proxy_hops()
    if hops > 0:
        parts = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
        if len(parts) >= hops:
            return parts[-hops]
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
