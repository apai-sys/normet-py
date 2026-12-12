"""Uncertainty decomposition verdict and dominant-source helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

SOURCES = (
    ("weather", "met resampling (weather)"),
    ("model", "model form"),
    ("interaction", "their interaction"),
)


def dominant(res: Any) -> tuple[str, float] | None:
    """Return ``(label, median_share)`` of the larger spread source (weather vs model), or None."""
    s = res.summary().set_index("source")
    w, m = float(s.loc["weather", "pct_median"]), float(s.loc["model", "pct_median"])
    if not (np.isfinite(w) and np.isfinite(m)) or w == m:
        return None
    key, share = ("weather", w) if w > m else ("model", m)
    return dict(SOURCES)[key], share


def _pct(x: float) -> str:
    return f"{100.0 * x:.0f}%" if np.isfinite(x) else "none"


def verdict(res: Any, name: str = "the target") -> tuple[str, str]:
    """Return ``(level, message)`` verdict summarising uncertainty spread attribution."""
    s = res.summary().set_index("source")
    w, m, i = (float(s.loc[k, "pct_median"]) for k in ("weather", "model", "interaction"))
    if not (np.isfinite(w) and np.isfinite(m) and np.isfinite(i)):
        return (
            "warn",
            f"{name}: the total spread is zero on every date, so the record carries no variance to attribute -- check the record, the draws, and that more than one model was fitted.",
        )
    top = dominant(res)
    lead = (
        f"{top[0]} carries the larger median share of the total spread -- {top[1]:.0%} of it."
        if top is not None
        else "the two sources' median shares stand level; neither can be called the spread's source."
    )
    return (
        "ok",
        f"{name}: median spread {_pct(w)} met resampling, {_pct(m)} model form, {_pct(i)} their interaction. {lead}",
    )
