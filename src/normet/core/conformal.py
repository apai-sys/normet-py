"""Shared split-conformal quantile calibration primitives (:mod:`normet.core.conformal`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .exceptions import DataError

__all__ = [
    "COVERAGE_COLUMNS",
    "QuantileCalibration",
    "fit_aggregate_conformal_calibration",
]

_SPAN = (0.05, 0.95)
COVERAGE_COLUMNS = (
    "level",
    "nominal_coverage",
    "empirical_uncalibrated",
    "empirical_calibrated",
    "abs_deviation",
)


def _round_q(level: float) -> float:
    return float(f"{level:.6g}")


def _conformal_threshold(errors: np.ndarray, nominal: float) -> float:
    """Split-conformal half-width multiple at ``ceil((n + 1) * nominal)``.

    If that order exceeds ``n``, the guarantee needs an infinite threshold. The
    largest error is returned instead, and :func:`_uncertifiable` flags it.
    """
    if errors.size == 0:
        return 1.0
    order = min(max(int(np.ceil((errors.size + 1) * nominal)), 1), errors.size)
    return float(np.sort(np.abs(errors))[order - 1])


def _one_sided_threshold(errors: np.ndarray, level: float) -> float:
    """Smallest ``t`` with ``P(e <= t) >= level`` in the split-conformal sense, signed ``e``."""
    if errors.size == 0:
        return 1.0
    order = min(max(int(np.ceil((errors.size + 1) * level)), 1), errors.size)
    return float(np.sort(errors)[order - 1])


def _uncertifiable(n: int, level: float) -> bool:
    """True when ``n`` exchangeable errors cannot certify ``level``: ``ceil((n+1) * level) > n``."""
    return int(np.ceil((n + 1) * level - 1e-12)) > n


def _pava(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pool adjacent violators non-decreasing fit of ``values`` weighted by ``weights``."""
    vals, wts = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    blocks: list[list[float]] = []
    for v, w in zip(vals, wts, strict=False):
        blocks.append([float(v * w), float(w), 1.0])
        while len(blocks) > 1 and blocks[-1][0] / blocks[-1][1] < blocks[-2][0] / blocks[-2][1]:
            s1, w1, c1 = blocks.pop()
            s0, w0, c0 = blocks.pop()
            blocks.append([s0 + s1, w0 + w1, c0 + c1])
    out, filled = np.empty(vals.size), 0
    for s, w, c in blocks:
        size = int(round(c))
        out[filled : filled + size] = s / w
        filled += size
    return out


@dataclass
class QuantileCalibration:
    """Fitted split-conformal quantile correction and cross-validated coverage table."""

    levels: tuple[float, ...]
    threshold: list[float]
    half_width_factor: list[float]
    coverage: pd.DataFrame
    warnings: tuple[str, ...]
    method: str
    n_points: int
    n_blocks: int
    threshold_lower: list[float] | None = None

    def _lower(self, bi: int) -> float:
        return float(
            self.threshold[bi] if self.threshold_lower is None else self.threshold_lower[bi]
        )

    def __str__(self) -> str:  # pragma: no cover
        bad = "none" if not self.warnings else ", ".join(self.warnings)
        return f"quantile calibration ({self.method}): {self.n_points} held-out errors in {self.n_blocks} blocks over {len(self.levels)} band levels; levels off target: {bad}"

    def rescale_block(self, block: np.ndarray, q_index: Callable[[float], int]) -> np.ndarray:
        """Rescale a raw ``(n_native_quantiles, horizon)`` block around the median.

        The scaling is symmetric unless the calibration was fitted with
        ``tails="separate"``. Uncalibrated native quantile knots are interpolated
        and extrapolated proportionally between/beyond the calibrated anchors so
        the full native quantile grid stays non-crossing before mixture pooling.
        """
        idx_med = int(q_index(0.5))
        med = block[idx_med]
        span = (block[int(q_index(float(_SPAN[1])))] - block[int(q_index(float(_SPAN[0])))]) / 2.0
        if not (span > 0).any():
            return block
        out = block.copy()
        n_q = out.shape[0]
        hi_anchors: dict[int, np.ndarray] = {idx_med: med}
        lo_anchors: dict[int, np.ndarray] = {idx_med: med}
        for bi, b in enumerate(self.levels):
            i_hi = int(q_index(b))
            i_lo = int(q_index(_round_q(1.0 - b)))
            val_hi = med + span * self.threshold[bi]
            val_lo = med - span * self._lower(bi)
            out[i_hi] = val_hi
            out[i_lo] = val_lo
            if i_hi > idx_med:
                hi_anchors[i_hi] = np.maximum(val_hi, med)
            if i_lo < idx_med:
                lo_anchors[i_lo] = np.minimum(val_lo, med)

        # Interpolate intermediate native knots and scale outer tails proportionally
        hi_keys = sorted(hi_anchors)
        if len(hi_keys) >= 2:
            for a_idx, c_idx in zip(hi_keys[:-1], hi_keys[1:], strict=True):
                out[a_idx] = hi_anchors[a_idx]
                out[c_idx] = hi_anchors[c_idx]
                if c_idx - a_idx > 1:
                    raw_gap = block[c_idx] - block[a_idx]
                    cal_gap = hi_anchors[c_idx] - hi_anchors[a_idx]
                    for m in range(a_idx + 1, c_idx):
                        frac = np.where(
                            raw_gap > 1e-12,
                            np.clip(
                                (block[m] - block[a_idx]) / np.maximum(raw_gap, 1e-12), 0.0, 1.0
                            ),
                            (m - a_idx) / float(c_idx - a_idx),
                        )
                        out[m] = hi_anchors[a_idx] + frac * cal_gap
            top_idx = hi_keys[-1]
            if top_idx < n_q - 1:
                raw_top = block[top_idx] - med
                scale_hi = np.where(
                    raw_top > 1e-12,
                    (hi_anchors[top_idx] - med) / np.maximum(raw_top, 1e-12),
                    1.0,
                )
                for m in range(top_idx + 1, n_q):
                    out[m] = hi_anchors[top_idx] + np.maximum(scale_hi, 0.0) * np.maximum(
                        block[m] - block[top_idx], 0.0
                    )
            out[idx_med:] = np.maximum.accumulate(out[idx_med:], axis=0)

        lo_keys = sorted(lo_anchors, reverse=True)
        if len(lo_keys) >= 2:
            for c_idx, a_idx in zip(lo_keys[:-1], lo_keys[1:], strict=True):
                out[c_idx] = lo_anchors[c_idx]
                out[a_idx] = lo_anchors[a_idx]
                if c_idx - a_idx > 1:
                    raw_gap = block[c_idx] - block[a_idx]
                    cal_gap = lo_anchors[c_idx] - lo_anchors[a_idx]
                    for m in range(a_idx + 1, c_idx):
                        frac = np.where(
                            raw_gap > 1e-12,
                            np.clip(
                                (block[m] - block[a_idx]) / np.maximum(raw_gap, 1e-12), 0.0, 1.0
                            ),
                            (m - a_idx) / float(c_idx - a_idx),
                        )
                        out[m] = lo_anchors[a_idx] + frac * cal_gap
            bot_idx = lo_keys[-1]
            if bot_idx > 0:
                raw_bot = med - block[bot_idx]
                scale_lo = np.where(
                    raw_bot > 1e-12,
                    (med - lo_anchors[bot_idx]) / np.maximum(raw_bot, 1e-12),
                    1.0,
                )
                for m in range(bot_idx - 1, -1, -1):
                    out[m] = lo_anchors[bot_idx] - np.maximum(scale_lo, 0.0) * np.maximum(
                        block[bot_idx] - block[m], 0.0
                    )
            out[: idx_med + 1] = np.minimum.accumulate(out[: idx_med + 1][::-1], axis=0)[::-1]

        # Preserve exact calibrated thresholds on requested band indices when separate tails
        # cross the median on skewed distributions.
        for bi, b in enumerate(self.levels):
            i_hi = int(q_index(b))
            i_lo = int(q_index(_round_q(1.0 - b)))
            if self.threshold_lower is not None:
                v_hi = med + span * self.threshold[bi]
                v_lo = med - span * self._lower(bi)
                out[i_hi] = np.maximum(v_hi, v_lo)
                out[i_lo] = np.minimum(v_lo, v_hi)
        return out


def fit_aggregate_conformal_calibration(
    raw_blocks: Sequence[np.ndarray] | np.ndarray,
    obs_values: Sequence[float] | np.ndarray,
    native_levels: Sequence[float] | np.ndarray,
    *,
    intervals: Sequence[float] = (0.5, 0.8, 0.9),
    tails: str = "symmetric",
    tolerance: float = 0.10,
) -> QuantileCalibration:
    """Fit a leak-free split-conformal :class:`QuantileCalibration` on historical aggregate blocks.

    ``raw_blocks`` has shape ``(n_cal, n_native_levels, 1)`` (or ``(n_cal, n_native_levels)``)
    and ``obs_values`` has shape ``(n_cal,)``, all strictly preceding the held-out
    test origins.
    """
    if tails not in ("symmetric", "separate"):
        raise ValueError(f"tails must be 'symmetric' or 'separate', got {tails!r}")
    ql = np.asarray(native_levels, dtype=float).ravel()
    arr = np.asarray(raw_blocks, dtype=float)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3 or arr.shape[1] != ql.size or arr.shape[2] != 1:
        raise ValueError(f"raw_blocks must have shape (n_cal, {ql.size}, 1), got {arr.shape}")
    y = np.asarray(obs_values, dtype=float).ravel()
    if y.size != arr.shape[0]:
        raise ValueError(f"raw_blocks ({arr.shape[0]}) and obs_values ({y.size}) length mismatch")

    fin = np.isfinite(y) & np.isfinite(arr[:, :, 0]).all(axis=1)
    if not bool(fin.any()):
        raise DataError(
            "No finite historical calibration origins for aggregate conformal calibration."
        )
    q_cal = np.maximum.accumulate(arr[fin, :, 0], axis=1)
    y_cal = y[fin]
    n_cal = int(y_cal.size)

    def _q_index(level: float) -> int:
        return int(np.argmin(np.abs(ql - float(level))))

    idx_med = _q_index(0.5)
    idx_lo_span = _q_index(0.05)
    idx_hi_span = _q_index(0.95)
    med = q_cal[:, idx_med]
    span = np.maximum((q_cal[:, idx_hi_span] - q_cal[:, idx_lo_span]) / 2.0, 1e-6)
    signed = (y_cal - med) / span

    band_levels = tuple(sorted({_round_q(0.5 + 0.5 * float(iv)) for iv in intervals}))
    thresholds_hi: list[float] = []
    thresholds_lo: list[float] = []
    hw_factors: list[float] = []
    cov_rows: list[dict[str, Any]] = []
    warn_list: list[str] = []

    for b in band_levels:
        nom = float(2.0 * b - 1.0)
        lo_raw = q_cal[:, _q_index(_round_q(1.0 - b))]
        hi_raw = q_cal[:, _q_index(b)]
        emp_raw = float(np.mean((y_cal >= lo_raw) & (y_cal <= hi_raw)))

        if tails == "symmetric":
            t_hi = _conformal_threshold(signed, nom)
            t_lo = t_hi
        else:
            alpha = 1.0 - nom
            t_hi = _one_sided_threshold(signed, 1.0 - alpha / 2.0)
            t_lo = _one_sided_threshold(-signed, 1.0 - alpha / 2.0)

        thresholds_hi.append(float(t_hi))
        thresholds_lo.append(float(t_lo))
        raw_hw = float(np.mean(np.maximum(hi_raw - lo_raw, 0.0) / 2.0))
        cal_hw = float(np.mean(span * (t_hi + t_lo) / 2.0))
        hw_factors.append(cal_hw / raw_hw if raw_hw > 1e-12 else 1.0)

        # Leave-one-out empirical coverage on calibration origins for honest diagnostics
        if n_cal >= 2:
            loo_hits = []
            for i in range(n_cal):
                others = np.delete(signed, i)
                if tails == "symmetric":
                    ti_hi = ti_lo = _conformal_threshold(others, nom)
                else:
                    alpha = 1.0 - nom
                    ti_hi = _one_sided_threshold(others, 1.0 - alpha / 2.0)
                    ti_lo = _one_sided_threshold(-others, 1.0 - alpha / 2.0)
                loo_hits.append(
                    (y_cal[i] >= med[i] - span[i] * ti_lo)
                    and (y_cal[i] <= med[i] + span[i] * ti_hi)
                )
            emp_cal = float(np.mean(loo_hits))
        else:
            emp_cal = float(np.mean((y_cal >= med - span * t_lo) & (y_cal <= med + span * t_hi)))
        dev = abs(emp_cal - nom)
        if _uncertifiable(n_cal, nom):
            warn_list.append(f"{int(round(nom * 100))}% (uncertifiable: n_cal={n_cal})")
        elif dev > float(tolerance):
            warn_list.append(f"{int(round(nom * 100))}% (emp={emp_cal:.2f})")
        cov_rows.append(
            {
                "level": b,
                "nominal_coverage": nom,
                "empirical_uncalibrated": emp_raw,
                "empirical_calibrated": emp_cal,
                "abs_deviation": dev,
            }
        )

    # Enforce monotone non-decreasing thresholds across nested bands
    thresholds_hi = list(np.maximum.accumulate(thresholds_hi))
    thresholds_lo = list(np.maximum.accumulate(thresholds_lo))

    return QuantileCalibration(
        levels=band_levels,
        threshold=thresholds_hi,
        half_width_factor=hw_factors,
        coverage=pd.DataFrame(cov_rows),
        warnings=tuple(warn_list),
        method=f"aggregate_conformal_{tails}",
        n_points=n_cal,
        n_blocks=n_cal,
        threshold_lower=thresholds_lo if tails == "separate" else None,
    )
