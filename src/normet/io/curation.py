"""Time-span exclusion syntax and masking shared by Qt and native GUIs."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd

_SPAN = re.compile(r"^\s*(?P<a>[^.]+?)\s*(?:\.\.\s*(?P<b>.+?))?\s*$")


def _date_only(text: str) -> bool:
    return bool(re.fullmatch(r"\s*\d{4}-\d{2}-\d{2}\s*", text))


def _merged(
    spans: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    out: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _stamp(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%d") if t == t.normalize() else t.strftime("%Y-%m-%d %H:%M")


def parse_exclusions(text: str | Sequence[str]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Parse ``start`` ``..`` ``end`` range lines or single-time lines into merged naive inclusive spans."""
    lines = text.splitlines() if isinstance(text, str) else list(text)
    out: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = _SPAN.match(line)
        a = match.group("a") if match else line
        b = (match.group("b") if match else None) or a
        try:
            start, end = pd.Timestamp(a.strip()), pd.Timestamp(b.strip())
        except (ValueError, TypeError):
            raise ValueError(f"not a time, nor 'start .. end': {line!r}") from None
        if _date_only(b):
            end = end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        if end < start:
            start, end = end, start
        out.append((start.tz_localize(None), end.tz_localize(None)))
    return _merged(out)


def exclusion_lines(spans: Sequence[tuple[pd.Timestamp, pd.Timestamp]]) -> list[str]:
    """Format merged exclusion spans back into human-readable box lines."""
    out = []
    for a, b in _merged(list(spans)):
        after = (b + pd.Timedelta(minutes=1)).floor("min")
        if a == a.normalize() and after == after.normalize():
            last = (after - pd.Timedelta(days=1)).normalize()
            out.append(_stamp(a) if last == a else f"{_stamp(a)} .. {_stamp(last)}")
        else:
            whole = a.strftime("%Y-%m-%d %H:%M")
            end = b.strftime("%Y-%m-%d %H:%M") if b == b.normalize() else _stamp(b)
            out.append(whole if a == b else f"{_stamp(a)} .. {end}")
    return out


def excluded_mask(
    dates: pd.Series, spans: Sequence[tuple[pd.Timestamp, pd.Timestamp]]
) -> np.ndarray:
    """Return boolean mask of rows in ``dates`` falling within any span (wall clock)."""
    d = pd.to_datetime(dates)
    if getattr(d.dt, "tz", None) is not None:
        d = d.dt.tz_localize(None)
    out = np.zeros(len(d), dtype=bool)
    for a, b in spans:
        out |= ((d >= a) & (d <= b)).to_numpy()
    return out
