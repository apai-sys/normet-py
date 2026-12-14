"""Hover read-out formatter for annotated result figures."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _figure_note(fig: Any, payload: Any) -> None:
    fig._normet = payload  # noqa: SLF001


def _fmt(v: Any) -> str:
    return "—" if not np.isfinite(f := float(v)) else f"{f:.4g}"


def _at(values: Any, i: int) -> Any:
    return values.iloc[i] if isinstance(values, pd.Series) else values[i]


def _time(t: Any) -> str:
    return (
        t.strftime("%Y-%m-%d %H:%M")
        if isinstance(t, pd.Timestamp)
        else (_fmt(t) if isinstance(t, (np.floating, float, int)) else str(t))
    )


def _nearest(index: Any, xdata: Any) -> int | None:
    if not (n := len(index)):
        return None
    try:
        i = (
            int(np.argmin(np.abs((index - pd.Timestamp(xdata)).total_seconds())))
            if isinstance(index, pd.DatetimeIndex)
            else (
                int(np.clip(round(float(xdata)), 0, n - 1))
                if isinstance(index, pd.RangeIndex)
                else int(np.argmin(np.abs(index.to_numpy(dtype=float) - float(xdata))))
            )
        )
    except (ValueError, TypeError):
        return None
    return i if 0 <= i < n else None


def readout(fig: Any, event: Any) -> str:
    """Format hover read-out text for *event* on *fig* using its ``_normet`` metadata."""
    if not (note := getattr(fig, "_normet", None)) or event.inaxes is None or event.xdata is None:
        return ""
    ax = event.inaxes
    for a, index, series in note.get("series", []):
        if ax is a:
            if (i := _nearest(index, event.xdata)) is None:
                return ""
            parts = ", ".join(
                f"{lbl} {_fmt(_at(vals, i))}" for lbl, vals in series if i < len(vals)
            )
            return f"{_time(index[i])} · {parts}" if parts else _time(index[i])
    for a, names, values, unit in note.get("bars", []):
        if ax is a:
            return (
                f"{names[j]} · {unit} {_fmt(values[j])}"
                if 0 <= (j := int(round(event.ydata))) < len(names)
                else ""
            )
    return ""
