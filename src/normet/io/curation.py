"""Which rows a record leaves out, named as spans of time.

The Qt window's Exclude box and the native app's work on the same syntax, so the
rule lives here, away from either GUI:

* one span a line, ``2020-03-23 .. 2020-04-05`` — both ends kept out, and a date
  alone at either end means its whole day;
* or a single time, which is a span of its own;
* blank lines and ``#`` comments are passed over.

Spans are merged where they meet, so overlapping lines do not count a row twice.
A record's timestamps are compared on their wall clock: a zone-aware series is
read as the times it shows.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd

#: A line of the Exclude box: one time (a date alone is its whole day) or "a .. b".
_SPAN = re.compile(r"^\s*(?P<a>[^.]+?)\s*(?:\.\.\s*(?P<b>.+?))?\s*$")


def parse_exclusions(text: str | Sequence[str]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """The spans a box of lines names, merged where they meet.

    Parameters
    ----------
    text : str or sequence of str
        The lines, or one string with a line each.

    Returns
    -------
    list of (pandas.Timestamp, pandas.Timestamp)
        Naive timestamps, inclusive at both ends.

    Raises
    ------
    ValueError
        A line that is neither a time nor ``start .. end``; the message names it.
    """
    lines = text.splitlines() if isinstance(text, str) else list(text)
    out: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for line in lines:
        line = line.split("#", 1)[0].strip()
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


def exclusion_lines(spans: Sequence[tuple[pd.Timestamp, pd.Timestamp]]) -> list[str]:
    """The box's lines for *spans*, whole days written as dates."""
    out = []
    for a, b in _merged(list(spans)):
        after = (b + pd.Timedelta(minutes=1)).floor("min")
        if a == a.normalize() and after == after.normalize():
            last = (after - pd.Timedelta(days=1)).normalize()
            out.append(_stamp(a) if last == a else f"{_stamp(a)} .. {_stamp(last)}")
        else:
            # A time at midnight written with it: a date alone as an end is its whole day.
            whole = a.strftime("%Y-%m-%d %H:%M")
            end = b.strftime("%Y-%m-%d %H:%M") if b == b.normalize() else _stamp(b)
            out.append(whole if a == b else f"{_stamp(a)} .. {end}")
    return out


def _stamp(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%d") if t == t.normalize() else t.strftime("%Y-%m-%d %H:%M")


def excluded_mask(
    dates: pd.Series, spans: Sequence[tuple[pd.Timestamp, pd.Timestamp]]
) -> np.ndarray:
    """Which rows of *dates* the spans leave out.

    A zone-aware series is compared on the wall clock it shows; a span that
    names no time of day is its whole day, so a row at 23:00 is still inside.
    """
    d = pd.to_datetime(dates)
    if getattr(d.dt, "tz", None) is not None:
        d = d.dt.tz_localize(None)
    out = np.zeros(len(d), dtype=bool)
    for a, b in spans:
        out |= ((d >= a) & (d <= b)).to_numpy()
    return out
