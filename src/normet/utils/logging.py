"""Logging helpers: :func:`get_logger`, :func:`enable_default_logging`, and progress strings."""

from __future__ import annotations

import logging
import os
import sys
import time
from typing import Literal

_LOGGER_NAME = "normet"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a namespaced ``normet`` logger with a ``NullHandler`` attached."""
    logger = logging.getLogger(f"{_LOGGER_NAME}.{name}" if name else _LOGGER_NAME)
    if not any(isinstance(h, logging.NullHandler) for h in logger.handlers):
        logger.addHandler(logging.NullHandler())
    return logger


def _progress_str(current: int, total: int, start_time: float) -> str:
    """Return a concise progress string ``"i/N | ETA Xm"``."""
    elapsed = time.time() - start_time
    rate = current / elapsed if elapsed > 0 else 0.0
    eta = (total - current) / rate if rate > 0 else 0.0
    eta_str = f"{eta / 60:.1f}m" if eta >= 60 else f"{eta:.1f}s"
    return f"{current}/{total} | ETA {eta_str}"


def enable_default_logging(
    level: int | Literal["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"] | None = None,
    fmt: str | None = None,
    propagate: bool = False,
    *,
    prefer_rich: bool = True,
) -> None:
    """Attach a Rich or StreamHandler to the root ``normet`` logger (idempotent)."""
    logger = get_logger()
    if any(not isinstance(h, logging.NullHandler) for h in logger.handlers):
        return
    env_level = os.getenv("NORMET_LOGLEVEL", "").upper()
    if isinstance(level, str):
        lvl = getattr(logging, level.upper(), logging.INFO)
    elif isinstance(level, int):
        lvl = level
    else:
        lvl = getattr(logging, env_level, logging.INFO) if env_level else logging.INFO

    handler: logging.Handler = logging.StreamHandler(sys.stdout)
    if prefer_rich:
        try:
            from rich.logging import RichHandler

            handler = RichHandler(rich_tracebacks=True, markup=True)
        except Exception:
            pass
    handler.setLevel(lvl)
    if "rich" not in handler.__class__.__module__:
        handler.setFormatter(logging.Formatter(fmt or "%(levelname)s | %(name)s | %(message)s"))
    logger.setLevel(lvl)
    logger.addHandler(handler)
    logger.propagate = propagate
