"""
Structured logging for FloodSense using loguru.
Import `logger` from this module everywhere in the project.
"""

import sys

from loguru import logger

# Remove default handler
logger.remove()

# Pretty console output (development)
logger.add(
    sys.stderr,
    format=(
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
        "<level>{message}</level>"
    ),
    level="DEBUG",
    colorize=True,
)

# Rotating file log (production)
logger.add(
    "data/logs/floodsense_{time:YYYY-MM-DD}.log",
    rotation="00:00",
    retention="7 days",
    compression="zip",
    level="INFO",
    encoding="utf-8",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} — {message}",
)

__all__ = ["logger"]
