"""Quantile, interval and pinball scoring primitives."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, overload

import numpy as np
import pandas as pd

from .exceptions import DataError


def _as_quantile_level(q: Any, what: str = "quantile level") -> float:
    try:
        level = float(q)
    except (TypeError, ValueError):
        raise DataError(f"{what} {q!r} is not a number.") from None
    if not (0.0 < level < 1.0):
        raise DataError(f"{what} must be in (0, 1): got {level}")
    return level


def _column_level(name: Any) -> float:
    s = str(name)
    return (
        float(int(s[1:])) / 1000.0
        if (s.startswith("q") and s[1:].isdigit())
        else _as_quantile_level(name, f"the quantile label {name!r}")
    )


def _to_float_arr(x: Any) -> np.ndarray:
    return (
        x.to_numpy(dtype=float)
        if isinstance(x, (pd.DataFrame, pd.Series))
        else np.asarray(x, dtype=float)
    )


def _obs_array(obs: Any) -> np.ndarray:
    o = _to_float_arr(obs)
    if o.ndim != 1:
        raise DataError("The observation must be one value per row.")
    return o


def _aligned_1d(
    preds: Any, obs: Any, *, pred_err: str, flatten: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    p = _to_float_arr(preds)
    if flatten:
        p = p.reshape(-1)
    elif p.ndim != 1:
        raise DataError(pred_err)
    o = _obs_array(obs)
    if len(p) != len(o):
        raise DataError(f"The forecast has {len(p)} rows and the observation {len(o)}.")
    mask = np.isfinite(p) & np.isfinite(o)
    if not mask.any():
        raise DataError("Nothing to score: no finite forecast-observation row.")
    return p[mask], o[mask]


def _levels_and_values(
    preds: pd.DataFrame | np.ndarray[Any, Any] | list, quantiles: None | list[Any]
) -> tuple[np.ndarray, list[float]]:
    p: np.ndarray
    if isinstance(preds, pd.DataFrame):
        if quantiles is None:
            names = sorted(
                c
                for c in preds.columns
                if isinstance(c, str) and c.startswith("q") and c[1:].isdigit()
            )
            if len(names) < 2:
                raise DataError(
                    "A quantile frame needs its levels labelled qNNN (e.g. q025, q500, q975): pass quantiles= to name them."
                )
        else:
            names = [str(c) for c in quantiles]
            missing = [c for c in names if c not in preds.columns]
            if missing:
                raise DataError(f"No such column(s) in the frame: {missing}")
        levels = [_column_level(c) for c in names]
        p = preds[names].to_numpy(dtype=float)
    else:
        p = np.asarray(preds, dtype=float)
        if p.ndim == 1:
            raise DataError("One level is a point prediction: score it with crps_observed.")
        if p.ndim != 2:
            raise DataError("A quantile array needs a shape (rows, levels).")
        if quantiles is None:
            raise DataError("An array of quantiles needs quantiles= to say what level each is.")
        if len(quantiles) != p.shape[1]:
            raise DataError(f"{len(quantiles)} levels for a table of {p.shape[1]} levels.")
        levels = [_as_quantile_level(q) for q in quantiles]
    if p.shape[0] == 0:
        raise DataError("Nothing to score: the record is empty.")
    if len(set(levels)) != len(levels):
        raise DataError("The quantile levels repeat.")
    return p, levels


_CRPS_BLOCK_CELLS = 1 << 20


def _crps_rows(q: np.ndarray, levels: Sequence[float], y: np.ndarray) -> np.ndarray:
    """Exact ``int (F(x) - 1{x >= y})^2 dx`` per row, ``F`` being piecewise linear in the quantiles.

    Between neighbouring values ``F`` runs in a straight line, and the integral of the
    square of a line that goes from ``a`` to ``b`` over a width ``w`` is
    ``w (a^2 + ab + b^2) / 3``. The interval that holds the observation is split there.
    Below the lowest value ``F`` is 0 and above the highest it is 1, so an observation
    outside the range adds its distance to it. Tied values are intervals of no width: the
    levels are sorted first, so a tie's lowest level ends the interval before it and its
    highest starts the one after.
    """
    tau = np.asarray(levels, dtype=float)
    by_level = np.argsort(tau, kind="stable")
    tau, out = tau[by_level], np.empty(len(q))
    step = max(1, _CRPS_BLOCK_CELLS // max(1, tau.size))
    for start in range(0, len(q), step):
        obs = y[start : start + step]
        v = q[start : start + step][:, by_level]
        order = np.argsort(v, axis=1, kind="stable")
        v, f = np.take_along_axis(v, order, axis=1), tau[order]
        lo, hi, f_lo, f_hi = v[:, :-1], v[:, 1:], f[:, :-1], f[:, 1:]
        width, cut = hi - lo, np.clip(obs[:, None], lo, hi)
        share = np.divide(cut - lo, width, out=np.zeros_like(width), where=width > 0)
        f_cut = f_lo + (f_hi - f_lo) * share
        below = (cut - lo) * (f_lo * f_lo + f_lo * f_cut + f_cut * f_cut)
        a, b = f_cut - 1.0, f_hi - 1.0
        above = (hi - cut) * (a * a + a * b + b * b)
        out[start : start + step] = (
            (below + above).sum(axis=1) / 3.0
            + np.maximum(v[:, 0] - obs, 0.0)
            + np.maximum(obs - v[:, -1], 0.0)
        )
    return out


def _scores(rows: np.ndarray, mask: np.ndarray, return_rows: bool) -> float | np.ndarray:
    """The mean score, or one score per input row with ``NaN`` where ``mask`` dropped it."""
    if not return_rows:
        return float(np.mean(rows))
    out = np.full(len(mask), np.nan)
    out[mask] = rows
    return out


def pinball_loss(preds: Any, obs: Any, q: float) -> float:
    """Mean quantile (pinball) loss of ``preds`` against ``obs`` at level ``q``."""
    level = _as_quantile_level(q)
    p, o = _aligned_1d(
        preds, obs, pred_err="A single quantile's forecast must be one value per row."
    )
    r = o - p
    return float(np.mean(np.maximum(level * r, (level - 1.0) * r)))


@overload
def crps_from_quantiles(
    preds: pd.DataFrame | np.ndarray[Any, Any] | list,
    obs: Any,
    quantiles: None | list[float] = None,
    *,
    rearrange: bool = False,
    return_rows: Literal[False] = False,
) -> float: ...
@overload
def crps_from_quantiles(
    preds: pd.DataFrame | np.ndarray[Any, Any] | list,
    obs: Any,
    quantiles: None | list[float] = None,
    *,
    rearrange: bool = False,
    return_rows: Literal[True],
) -> np.ndarray: ...
def crps_from_quantiles(
    preds: pd.DataFrame | np.ndarray[Any, Any] | list,
    obs: Any,
    quantiles: None | list[float] = None,
    *,
    rearrange: bool = False,
    return_rows: bool = False,
) -> float | np.ndarray:
    """Exact CRPS of a piecewise-linear quantile forecast against ``obs``.

    When ``return_rows=True``, returns an array of length ``len(obs)`` (with ``NaN``
    where any quantile or the observation is non-finite) for per-timestamp loss
    comparisons such as :func:`diebold_mariano_test`.
    """
    p, lev = _levels_and_values(preds, quantiles)
    o = _obs_array(obs)
    if p.shape[0] != len(o):
        raise DataError(f"The quantiles have {p.shape[0]} rows and the observation {len(o)}.")
    mask = np.isfinite(p).all(axis=1) & np.isfinite(o)
    if not mask.any():
        raise DataError("Nothing to score: no finite forecast-observation row.")
    p_clean = p[mask]
    if rearrange:
        lev_order = np.argsort(np.asarray(lev, dtype=float), kind="stable")
        lev = [lev[int(i)] for i in lev_order]
        p_clean = np.sort(p_clean[:, lev_order], axis=1, kind="stable")
    return _scores(_crps_rows(p_clean, lev, o[mask]), mask, return_rows)


def interval_score(
    lower: Any, upper: Any, obs: Any, alpha: float = 0.1, *, rearrange: bool = False
) -> float:
    """Proper Winkler / Gneiting-Raftery (2007) interval score for ``(1 - alpha)`` intervals."""
    level = _as_quantile_level(alpha, "alpha")
    lo, hi, o = _to_float_arr(lower).reshape(-1), _to_float_arr(upper).reshape(-1), _obs_array(obs)
    if not (len(lo) == len(hi) == len(o)):
        raise DataError(
            f"Length mismatch among lower ({len(lo)}), upper ({len(hi)}), and obs ({len(o)})."
        )
    mask = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(o)
    if not mask.any():
        raise DataError("Nothing to score: no finite interval-observation row.")
    lm, hm, om = lo[mask], hi[mask], o[mask]
    if rearrange:
        lm, hm = np.minimum(lm, hm), np.maximum(lm, hm)
    if np.any(lm > hm):
        raise DataError("Lower interval bound exceeds upper bound.")
    penalty = (2.0 / level) * (np.where(om < lm, lm - om, 0.0) + np.where(om > hm, om - hm, 0.0))
    return float(np.mean((hm - lm) + penalty))
