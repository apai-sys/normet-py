"""Time alignment with distinct strict, indexed and clean-column input contracts."""

from __future__ import annotations

import pandas as pd

from .exceptions import DataError


def _ensure_datetime_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a time-sorted copy with a valid :class:`pandas.DatetimeIndex`."""
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        if "date" not in out.columns:
            raise ValueError("Input DataFrame must have a DatetimeIndex or a 'date' column.")
        out = out.set_index(pd.to_datetime(out["date"]))
    if out.index.hasnans:
        raise ValueError("Input DataFrame index contains NaT timestamps.")
    return out.sort_index() if not out.index.is_monotonic_increasing else out


def _align_timestamp(ts: str | pd.Timestamp, index: pd.DatetimeIndex | pd.Series) -> pd.Timestamp:
    """Align ``ts`` to ``index``'s timezone (or strip tz if naive)."""
    t = pd.Timestamp(ts)
    tz = index.tz if isinstance(index, pd.DatetimeIndex) else index.dt.tz
    if tz is None:
        return t.tz_localize(None) if t.tzinfo is not None else t
    return t.tz_localize(tz) if t.tzinfo is None else t.tz_convert(tz)


def _align_by_date(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy indexed by sorted ``pd.DatetimeIndex`` named ``date``."""
    work = frame.copy()
    if "date" in work.columns:
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.loc[work["date"].notna()].set_index("date")
    elif isinstance(work.index, pd.DatetimeIndex):
        work.index.name = "date"
    else:
        raise ValueError("Input frame must contain a 'date' column or DatetimeIndex.")
    return work.sort_index()


def _ensure_dated_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy sorted by a clean ``date`` column."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise DataError("Input DataFrame must be non-empty.")
    work = df.copy()
    if "date" not in work.columns:
        if isinstance(work.index, pd.DatetimeIndex):
            work = work.reset_index().rename(columns={work.index.name or "index": "date"})
        else:
            raise DataError("Input DataFrame must contain a 'date' column or DatetimeIndex.")
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.loc[work["date"].notna()].sort_values("date").reset_index(drop=True)
    if work.empty:
        raise DataError("Input DataFrame contains no valid timestamps.")
    return work
