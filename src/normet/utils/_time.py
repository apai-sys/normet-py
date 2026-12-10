"""Permissive mixed-format timestamp parsing for user-supplied date columns."""

from __future__ import annotations

import warnings
from datetime import datetime
from typing import Any

import pandas as pd

from .logging import get_logger

log = get_logger(__name__)
__all__ = ["to_datetime_coerced"]

_MIXED_ZONES_WARNING = ".*parsing datetimes with mixed time zones"
_MIXED_ZONES_ERROR = "Mixed timezones detected"


def to_datetime_coerced(values: Any, **kwargs: Any) -> Any:
    """Parse mixed-format dates element-wise (coercing failures to NaT and mixed offsets to UTC)."""
    kwargs.setdefault("format", "mixed")
    if "utc" in kwargs:
        return pd.to_datetime(values, errors="coerce", **kwargs)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", _MIXED_ZONES_WARNING, FutureWarning)
            out = pd.to_datetime(values, errors="coerce", **kwargs)
    except ValueError as exc:
        if _MIXED_ZONES_ERROR not in str(exc):
            raise
    else:
        if not _mixes_offsets(out):
            return out
    log.info("Dates with differing UTC offsets (daylight saving, say) were converted to UTC.")
    return pd.to_datetime(values, errors="coerce", utc=True, **kwargs)


def _mixes_offsets(parsed: Any) -> bool:
    return (
        isinstance(parsed, pd.Series | pd.Index)
        and parsed.dtype == object
        and any(isinstance(v, datetime) and v.tzinfo is not None for v in parsed)
    )
