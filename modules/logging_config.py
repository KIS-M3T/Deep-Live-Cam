"""Structured logging configuration for Deep-Live-Cam."""

from __future__ import annotations

import logging
from typing import Dict

ROOT_LOGGER_NAME = "deep_live_cam"

LOG_LEVELS: Dict[str, int] = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}


def configure_logging(level: str = "error") -> logging.Logger:
    """Configure the package root logger idempotently.

    Unknown level strings fall back to ``logging.ERROR``. Repeated calls update
    the level without duplicating stream handlers.
    """
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    resolved = LOG_LEVELS.get(str(level).lower(), logging.ERROR)
    logger.setLevel(resolved)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the Deep-Live-Cam namespace."""
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")
