"""Split-conformal and adaptive quantile calibration for Chronos prediction bands."""

from __future__ import annotations

import logging
import warnings
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import CalibrationWarning, ConfigError

log = logging.getLogger(__name__)
__all__ = [
    "AdaptiveConformalCalibrator",
    "CalibratedEstimator",
    "QuantileCalibration",
    "calibrate_quantiles",
]

DEFAULT_TOLERANCE = 0.10
_MIN_MULTIPLES_PER_LEVEL = 30
_MIN_INDEPENDENT_BLOCKS = 3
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


def _col(level: float) -> str:
    txt = f"{level:g}"
    return f"q{float(txt)}"


def _band_levels(quantiles: Sequence[float]) -> list[float]:
    return sorted(_round_q(q) for q in quantiles if q > 0.5)


def _required_levels(bands: Sequence[float]) -> set[float]:
    return {
        _round_q(0.5),
        _round_q(float(_SPAN[0])),
        _round_q(float(_SPAN[1])),
        *bands,
        *(_round_q(1.0 - b) for b in bands),
    }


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


def _fit_pass(
    errors: list[np.ndarray],
    bands: list[float],
    scored: set[int],
    method: str,
    tails: str = "symmetric",
) -> tuple[list[float], list[float]]:
    """Fit ``(upper, lower)`` threshold multiples on the blocks not in ``scored``.

    With ``tails="symmetric"`` both sides take one central threshold.
    """
    fit = [j for j in range(len(errors)) if j not in scored] or list(range(len(errors)))
    pools = [np.concatenate([errors[j][:, li] for j in fit]) for li in range(len(bands))]
    if tails == "symmetric":
        raw_hi = [_conformal_threshold(pools[li], 2.0 * (q - 0.5)) for li, q in enumerate(bands)]
        raw_lo = raw_hi
    else:
        raw_hi = [_one_sided_threshold(pools[li], q) for li, q in enumerate(bands)]
        raw_lo = [_one_sided_threshold(-pools[li], q) for li, q in enumerate(bands)]
    if method == "constant" or all(p.size < _MIN_MULTIPLES_PER_LEVEL for p in pools):
        return list(raw_hi), list(raw_lo)
    wts = np.array([p.size + 1 for p in pools], dtype=float)

    def smooth(raw: list[float]) -> list[float]:
        return [float(t) for t in _pava(np.asarray(raw, dtype=float), wts)]

    hi = smooth(raw_hi)
    return hi, (hi if tails == "symmetric" else smooth(raw_lo))


def calibrate_quantiles(
    estimator: Any,
    df: pd.DataFrame,
    target: str,
    anchor: pd.Timestamp | str,
    *,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    n_blocks: int | None = None,
    method: str = "isotonic",
    tolerance: float = DEFAULT_TOLERANCE,
    covariates: list[str] | None = None,
    tails: str = "symmetric",
) -> CalibratedEstimator:
    """Calibrate an estimator's quantile bands on pre-anchor hold-out blocks.

    Errors are scored as ``e = (y - q50) / s``, with ``s`` half the 5-95 span.

    * ``tails="symmetric"`` (the default) fits one central threshold per band
      from ``|e|``. That gives the band its nominal central coverage, but in a
      skewed record the two tails need not each miss ``(1 - coverage) / 2``.
    * ``tails="separate"`` fits each edge as a one-sided conformal quantile of
      the signed ``e``, in the CQR manner (Romano et al. 2019). Each tail then
      gets its own coverage, at the cost of fewer tail points per edge.

    The finite-sample guarantee counts held-out *points*, but the points within
    one block are serially correlated. The effective sample is nearer the
    number of blocks, so read the cross-validated coverage table rather than
    the nominal level. Where ``ceil((n + 1) * level) > n``, no finite threshold
    certifies the level. The largest error is then used, and the level is
    listed in ``calibration.warnings``.
    """
    if tails not in ("symmetric", "separate"):
        raise ConfigError(f"`tails` is 'symmetric' or 'separate', got {tails!r}.")
    q_list = list(quantiles)
    if len(q_list) < 3 or 0.5 not in q_list:
        raise ConfigError(
            f"`quantiles` must be three or more levels with the median in the middle: got {q_list!r}."
        )
    if q_list != sorted(q_list) or q_list[0] <= 0.0 or q_list[-1] >= 1.0:
        raise ConfigError(f"`quantiles` must be strictly increasing inside (0, 1): {q_list!r}.")
    if method not in ("isotonic", "constant"):
        raise ConfigError(f"`method` is 'isotonic' or 'constant', got {method!r}.")
    if not hasattr(estimator, "predict_quantiles"):
        raise ConfigError(
            "the estimator has no predict_quantiles to calibrate; load one (normet.foundation.ChronosEstimator)."
        )
    bands = _band_levels(q_list)
    if not bands:
        raise ConfigError(f"`quantiles` names no band above the median: {q_list!r}.")
    index = df.index
    if not isinstance(index, pd.DatetimeIndex):
        raise ConfigError("`df` must be indexed by its own time (a DatetimeIndex).")
    if target not in df.columns:
        raise ConfigError(f"`df` has no column {target!r} to score against.")

    horizon, context, anchor_ts = (
        int(getattr(estimator, "prediction_length", 168)),
        int(getattr(estimator, "context_length", 2048)),
        pd.Timestamp(anchor),
    )
    if len(index) < context + horizon:
        raise ConfigError(
            f"the record holds no room for a held-out span: {len(index)} rows, and the estimator's context alone is {context}."
        )

    step = index[1] - index[0]
    n_blk = (
        min(7, max(1, int((anchor_ts - index[0]) / step) // horizon or 1))
        if n_blocks is None
        else int(n_blocks)
    )
    blocks, end = [], anchor_ts
    for _ in range(n_blk):
        start = end - step * horizon
        if (index < start).sum() < context:
            break
        blocks.append(start)
        end = start
    if not blocks:
        raise ConfigError(
            f"the record holds no room for a held-out span before {anchor_ts:%Y-%m-%d}: context {context} plus a block of {horizon} steps does not fit."
        )
    blocks.reverse()

    ask, lo_c, hi_c = sorted(_required_levels(bands)), _col(float(_SPAN[0])), _col(float(_SPAN[1]))
    errors: list[np.ndarray] = []
    raw_hits, last_error = [0] * len(bands), None
    for b in blocks:
        try:
            frame = estimator.predict_quantiles(
                df, target, b, horizon=horizon, quantiles=ask, covariates=covariates
            )
        except ValueError as exc:
            last_error = exc
            log.warning("calibration: a held-out block gave no forecast (%s); skipped.", exc)
            continue
        obs = df.loc[(index >= b) & (index < b + step * horizon), target].to_numpy(dtype=float)
        if obs.size != horizon:
            log.warning(
                "calibration: the held-out block %s is not whole (%d of %d steps); skipped.",
                b,
                obs.size,
                horizon,
            )
            continue
        half_u, med_u = ((frame[hi_c] - frame[lo_c]) / 2.0).to_numpy(), frame[_col(0.5)].to_numpy()
        finite = np.isfinite(half_u) & (half_u > 0.0) & np.isfinite(med_u) & np.isfinite(obs)
        if int(finite.sum()) < 3:
            log.warning(
                "calibration: the held-out block %s has no usable spread (%d of %d steps); skipped.",
                b,
                int(finite.sum()),
                horizon,
            )
            continue
        e = (obs[finite] - med_u[finite]) / half_u[finite]
        for li, q in enumerate(bands):
            lo_m = (frame[_col(1.0 - q)].to_numpy()[finite] - med_u[finite]) / half_u[finite]
            hi_m = (frame[_col(q)].to_numpy()[finite] - med_u[finite]) / half_u[finite]
            raw_hits[li] += int(np.sum((e >= lo_m) & (e <= hi_m)))
        errors.append(np.repeat(e[:, None], len(bands), axis=1))

    if not errors:
        suffix = f" (the last error: {last_error})." if last_error is not None else "."
        raise ConfigError(
            f"none of the {len(blocks)} held-out blocks before {anchor_ts:%Y-%m-%d} gave a whole block with a usable spread: no scored errors remain{suffix}"
        ) from last_error

    n_points, n_blocks_eff = int(sum(e.shape[0] for e in errors)), len(errors)
    if n_points < 6:
        raise ConfigError(
            f"the held-out span gave {n_points} scored errors; the calibration needs more than two blocks of usable spread."
        )
    if method == "isotonic" and (
        (n_points // len(bands)) < _MIN_MULTIPLES_PER_LEVEL
        or n_blocks_eff < _MIN_INDEPENDENT_BLOCKS
    ):
        if (
            n_blocks_eff < _MIN_INDEPENDENT_BLOCKS
            and (n_points // len(bands)) >= _MIN_MULTIPLES_PER_LEVEL
        ):
            log.warning(
                "calibration: only %d held-out block(s) (< %d independent forecast origins); falling back from 'isotonic' to 'constant' because within-block steps are serially correlated.",
                n_blocks_eff,
                _MIN_INDEPENDENT_BLOCKS,
            )
        method = "constant"

    if n_blocks_eff >= 4:
        mid = n_blocks_eff // 2
        early = np.concatenate([np.abs(e[:, 0]) for e in errors[:mid] if e.size > 0])
        late = np.concatenate([np.abs(e[:, 0]) for e in errors[mid:] if e.size > 0])
        if early.size >= 3 and late.size >= 3:
            s_early, s_late = float(np.quantile(early, 0.9)), float(np.quantile(late, 0.9))
            if min(s_early, s_late) > 1e-12 and max(s_early, s_late) / min(s_early, s_late) >= 2.0:
                log.warning(
                    "calibration: 90th-percentile error scale shifted by %.2fx across held-out blocks (%.3g -> %.3g); conformal exchangeability may be violated.",
                    max(s_early, s_late) / min(s_early, s_late),
                    s_early,
                    s_late,
                )

    k, cv_hits = max(1, len(errors) // 7), [0] * len(bands)
    for s in range(0, len(errors), k):
        scored = set(range(s, min(s + k, len(errors))))
        th_hi, th_lo = _fit_pass(errors, bands, scored, method, tails)
        for j in sorted(scored):
            e_j = errors[j][:, 0] if errors[j].shape[1] else np.array([])
            for li in range(len(bands)):
                cv_hits[li] += int(np.sum((e_j <= th_hi[li]) & (e_j >= -th_lo[li])))

    coverage = pd.DataFrame(
        [
            [
                float(q),
                float(2.0 * (q - 0.5)),
                float(raw_hits[li] / n_points),
                float(cv_hits[li] / n_points),
                abs(float(cv_hits[li] / n_points) - float(2.0 * (q - 0.5))),
            ]
            for li, q in enumerate(bands)
        ],
        columns=list(COVERAGE_COLUMNS),
    )
    thresholds, thresholds_lo = _fit_pass(errors, bands, set(), method, tails)
    names = [
        f"{_col(q)} ({cv:.0%} against the nominal {nom:.0%})"
        for q, nom, cv in zip(
            bands, coverage["nominal_coverage"], coverage["empirical_calibrated"], strict=False
        )
        if (abs(cv - nom) if np.isfinite(cv) else float("inf")) > tolerance
    ]
    names += [
        f"{_col(q)} ({n_points} errors cannot certify {level:.0%}; capped at the largest error)"
        for q in bands
        if _uncertifiable(n_points, level := (2.0 * (q - 0.5) if tails == "symmetric" else q))
    ]
    calibration = QuantileCalibration(
        tuple(bands),
        list(thresholds),
        list(thresholds),
        coverage,
        tuple(names),
        method,
        n_points,
        len(errors),
        threshold_lower=None if tails == "symmetric" else list(thresholds_lo),
    )
    est = CalibratedEstimator(estimator, calibration=calibration, quantiles=tuple(q_list))
    if calibration.warnings:
        warnings.warn(
            f"calibrated band coverage deviates from the nominal: {', '.join(calibration.warnings)}. "
            "The correction was fit, but the record's behaviour went beyond the hold-out; the band is returned corrected and labelled -- quote the coverage table with it.",
            CalibrationWarning,
            stacklevel=2,
        )
    return est


class CalibratedEstimator:
    """Estimator wrapper that rescales quantile band edges through a :class:`QuantileCalibration`."""

    def __init__(
        self, base: Any, *, calibration: QuantileCalibration, quantiles: Sequence[float]
    ) -> None:
        self.__dict__.update(
            {
                "base": base,
                "calibration": calibration,
                "coverage": calibration.coverage,
                "threshold": calibration.threshold,
                "_bands": list(_band_levels(quantiles)),
                "_requested": list(quantiles),
            }
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["base"], name)

    def _span(self, frame: pd.DataFrame) -> pd.Series:
        return (frame[_col(float(_SPAN[1]))] - frame[_col(float(_SPAN[0]))]) / 2.0

    def _rescale(self, frame: pd.DataFrame) -> pd.DataFrame:
        if "q0.5" not in frame.columns or not self._bands:
            return frame
        if not {c for b in self._bands for c in (_col(b), _col(1.0 - b))} <= set(frame.columns):
            return frame
        half = self._span(frame)
        if not (half > 0).any():
            return frame
        out = frame.copy()
        cal = self.__dict__["calibration"]
        for bi, b in enumerate(self._bands):
            out[_col(b)], out[_col(1.0 - b)] = (
                frame[_col(0.5)] + half * self.threshold[bi],
                frame[_col(0.5)] - half * cal._lower(bi),
            )
        return out

    def predict_quantiles(
        self,
        df: pd.DataFrame,
        target: str,
        anchor: pd.Timestamp | str,
        *,
        horizon: int | None = None,
        quantiles: Any = (0.1, 0.5, 0.9),
        covariates: list[str] | None = None,
    ) -> pd.DataFrame:
        """Forecast quantiles rescaled by the fitted conformal thresholds."""
        request = list(
            dict.fromkeys([_round_q(q) for q in quantiles] + sorted(_required_levels(self._bands)))
        )
        out = self._rescale(
            self.base.predict_quantiles(
                df, target, anchor, horizon=horizon, quantiles=request, covariates=covariates
            )
        )
        return out[[_col(q) for q in dict.fromkeys(list(quantiles)) if _col(q) in out.columns]]

    def predict(self, X: pd.DataFrame) -> Any:
        """Uncorrected median point predictions from the wrapped estimator."""
        return self.base.predict(X)


class AdaptiveConformalCalibrator:
    """Causal Adaptive Conformal Inference (ACI; Gibbs & Candes 2021)."""

    def __init__(
        self,
        alpha: float = 0.2,
        gamma: float = 0.05,
        window: int = 336,
        alpha_bounds: tuple[float, float] = (0.01, 0.5),
    ) -> None:
        alpha_f, gamma_f, win_i, a_min, a_max = (
            float(alpha),
            float(gamma),
            int(window),
            float(alpha_bounds[0]),
            float(alpha_bounds[1]),
        )
        if not (0.0 < alpha_f < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if gamma_f < 0.0:
            raise ValueError(f"gamma must be non-negative, got {gamma}")
        if win_i < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if not (0.0 < a_min < a_max < 1.0):
            raise ValueError(f"alpha_bounds must satisfy 0 < min < max < 1, got {alpha_bounds!r}")
        self.alpha, self.gamma, self.window, self.alpha_bounds = (
            alpha_f,
            gamma_f,
            win_i,
            (a_min, a_max),
        )

    def calibrate_series(
        self,
        observed: pd.Series | np.ndarray,
        expected: pd.Series | np.ndarray,
        lower: pd.Series | np.ndarray,
        upper: pd.Series | np.ndarray,
    ) -> pd.DataFrame:
        """Causally calibrate prediction bounds over a time-ordered sequence."""
        idx = observed.index if isinstance(observed, pd.Series) else None
        obs, exp, lo, hi = (np.asarray(x, dtype=float) for x in (observed, expected, lower, upper))
        n = len(obs)
        if not (len(exp) == len(lo) == len(hi) == n):
            raise ValueError("observed, expected, lower, upper must have the same length")
        lower_cal, upper_cal, scale_arr, alpha_arr, covered_arr, running_cov = (
            np.full(n, np.nan) for _ in range(6)
        )
        alpha_t, (a_min, a_max), scores, cov_hits, cov_total = (
            self.alpha,
            self.alpha_bounds,
            deque[float](maxlen=self.window),
            0,
            0,
        )
        for t in range(n):
            alpha_arr[t] = alpha_t
            half = 0.5 * (hi[t] - lo[t])
            if not (np.isfinite(exp[t]) and np.isfinite(half) and half > 0.0):
                continue
            scale_t = (
                _conformal_threshold(np.asarray(scores, dtype=float), 1.0 - alpha_t)
                if scores
                else 1.0
            )
            lc, uc = exp[t] - scale_t * half, exp[t] + scale_t * half
            scale_arr[t], lower_cal[t], upper_cal[t] = scale_t, lc, uc
            if np.isfinite(obs[t]):
                is_cov = 1.0 if (lc <= obs[t] <= uc) else 0.0
                cov_hits, cov_total = cov_hits + int(is_cov), cov_total + 1
                covered_arr[t], running_cov[t] = is_cov, cov_hits / cov_total
                alpha_t = float(
                    np.clip(alpha_t + self.gamma * (self.alpha - (1.0 - is_cov)), a_min, a_max)
                )
                scores.append(abs(obs[t] - exp[t]) / half)
        out = pd.DataFrame(
            {
                "lower_cal": lower_cal,
                "upper_cal": upper_cal,
                "scale": scale_arr,
                "alpha_t": alpha_arr,
                "covered": covered_arr,
                "running_coverage": running_cov,
            }
        )
        if idx is not None:
            out.index = idx
        return out
