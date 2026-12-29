"""Shared anchor windows, quantile planning, batching and paired draws."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ._icn_aggregate import _enforce_monotone_quantiles
from ._icn_pool import MetPool
from ._icn_records import _T, _DirResult
from ._icn_types import ICLPipeline, ICNDesign
from ._quantile_math import quantile_grid_mean

_DEFAULT_DIST_QUANTILES: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)
#: Levels that describe each draw's predictive law, whatever quantiles are asked for: every 0.05,
#: closer together in the tails, where a coarse grid misplaces the quantiles of a skewed law.
_FAN_QUANTILES: tuple[float, ...] = (
    *(0.001, 0.005, 0.01, 0.02, 0.03),
    *(round(0.05 * k, 2) for k in range(1, 20)),
    *(0.97, 0.98, 0.99, 0.995, 0.999),
)


def _run_directions(
    direction: str,
    data: Any,
    ext_pool: MetPool | None,
    rev_data: Callable[[Any], Any],
    runner: Callable[[Any, MetPool | None], _T],
) -> tuple[_T | None, _T | None]:
    fwd = runner(data, ext_pool) if direction in ("forward", "bidirectional") else None
    rev = (
        runner(rev_data(data), ext_pool.reversed() if ext_pool is not None else None)
        if direction in ("reverse", "bidirectional")
        else None
    )
    return fwd, rev


class _PendingAnchor(NamedTuple):
    start: int
    end: int
    gap_eff: int
    factual_item: tuple[np.ndarray, pd.DataFrame, pd.DataFrame]
    cf_items: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]]


class _PreparedSiteAnchor(NamedTuple):
    site: str
    start: int
    end: int
    gap_eff: int
    obs_seg: np.ndarray
    z_obs_seg: np.ndarray
    factual_item: tuple[np.ndarray, pd.DataFrame, pd.DataFrame]
    cf_items: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]]


def _native_quantiles(pipeline: Any) -> tuple[float, ...] | None:
    """The levels the pipeline forecasts at, or ``None`` where it does not say."""
    est = getattr(pipeline, "estimator", None)
    src = getattr(est, "_quantiles", None)
    if src is None and est is not None and hasattr(est, "quantile_levels"):
        src = est.quantile_levels
    if src is None:
        src = getattr(pipeline, "quantile_levels", None)
    if src is not None:
        cleaned = tuple(sorted({float(q) for q in src if 0.0 <= float(q) <= 1.0}))
        if len(cleaned) >= 2:
            return cleaned
    return None


def _trapezoidal_quantile_mean(q_vals: np.ndarray, q_levels: np.ndarray) -> np.ndarray:
    """``E[Y | X]`` from predictive quantiles: trapezoid between knots, exponential tails beyond.

    Integrating only over ``[q_0, q_K]`` would give the truncated mean. That drops
    5% of the mass in each tail on the default 0.05-0.95 grid, about -10% for a
    lognormal with sigma 0.8. See :mod:`normet.foundation._quantile_math`.
    """
    return quantile_grid_mean(q_vals, q_levels)


def _rank_transport_anchor(
    obs_seg: np.ndarray,
    fact_q: np.ndarray,
    cf_q: np.ndarray,
    q_levels: np.ndarray,
    *,
    non_negative: bool = False,
) -> np.ndarray:
    """Rank-preserving quantile transport from factual quantiles onto counterfactual draws."""
    fq_all, cq_all = (
        _enforce_monotone_quantiles(fact_q, q_levels),
        _enforce_monotone_quantiles(cf_q, q_levels),
    )
    out, ql = np.full(len(obs_seg), np.nan, dtype=float), np.asarray(q_levels, dtype=float)
    for j in range(len(obs_seg)):
        y, fq = float(obs_seg[j]), fq_all[:, j]
        if not (np.isfinite(y) and np.all(np.isfinite(fq))):
            continue
        iqr_f = float(np.interp(0.75, ql, fq) - np.interp(0.25, ql, fq))
        if iqr_f <= 1e-9:
            iqr_f = float(fq[-1] - fq[0])
        vals: list[float] = []
        if fq[0] <= y <= fq[-1]:
            eq = np.flatnonzero(fq == y)
            u = (
                float(0.5 * (ql[eq[0]] + ql[eq[-1]]))
                if eq.size > 1
                else float(np.interp(y, fq, ql))
            )
            vals = [
                float(np.interp(u, ql, cq_all[k, :, j]))
                for k in range(cq_all.shape[0])
                if np.all(np.isfinite(cq_all[k, :, j]))
            ]
        else:
            for k in range(cq_all.shape[0]):
                cq = cq_all[k, :, j]
                if not np.all(np.isfinite(cq)):
                    continue
                iqr_c = float(np.interp(0.75, ql, cq) - np.interp(0.25, ql, cq))
                if iqr_c <= 1e-9:
                    iqr_c = float(cq[-1] - cq[0])
                sr = (
                    float(np.clip(iqr_c / iqr_f, 0.25, 4.0))
                    if (iqr_f > 1e-9 and iqr_c > 0.0)
                    else 1.0
                )
                vals.append(
                    float(
                        (cq[-1] + sr * (y - fq[-1])) if y > fq[-1] else (cq[0] + sr * (y - fq[0]))
                    )
                )
        if vals:
            mv = float(np.mean(vals))
            out[j] = max(mv, 0.0) if (non_negative and np.isfinite(mv)) else mv
    return out


class _QuantilePlan(NamedTuple):
    req_qs: tuple[float, ...] | None
    ask_qs: list[float]
    i50_ask: int
    dist_idx: list[int]
    dist_q_arr: np.ndarray
    fan_levels: tuple[float, ...] = ()
    fan_idx: tuple[int, ...] = ()


def _resolve_fan_levels(pipe: Any) -> tuple[float, ...]:
    """The pipeline's own levels, or those nearest to ``_FAN_QUANTILES`` where it has more."""
    native = _native_quantiles(pipe)
    if native is None:
        return _FAN_QUANTILES
    if len(native) <= len(_FAN_QUANTILES):
        return native
    arr = np.asarray(native)
    return tuple(sorted({native[int(np.argmin(np.abs(arr - q)))] for q in _FAN_QUANTILES}))


def _resolve_quantile_plan(
    schema: str,
    quantiles: Sequence[float] | None,
    pipe: Any,
    design: ICNDesign,
    *,
    multivariate: bool = False,
) -> _QuantilePlan:
    if schema not in ("chronos", "normet"):
        raise ValueError(f"schema must be 'chronos' or 'normet', got {schema!r}")
    req_qs: tuple[float, ...] | None = None
    if quantiles is not None:
        req_qs = tuple(dict.fromkeys(float(q) for q in quantiles))
        if not req_qs:
            raise ValueError("quantiles must not be empty")
        for q in req_qs:
            if not (0.0 <= q <= 1.0):
                raise ValueError(f"Quantile must be in [0, 1]: got {q}")
    need_dist = (design.point_estimate == "quantile_mean") or (design.paired_mode == "rank")
    if req_qs is None and not need_dist:
        return _QuantilePlan(None, [], 0, [], np.empty(0, dtype=float))
    if not multivariate and not hasattr(pipe, "forecast_quantiles_batch"):
        reason = (
            "`quantiles`"
            if req_qs is not None
            else f"point_estimate={design.point_estimate!r} / paired_mode={design.paired_mode!r}"
        )
        raise TypeError(
            f"pipeline {type(pipe).__name__} does not implement forecast_quantiles_batch required for {reason}"
        )
    if multivariate and not hasattr(pipe, "forecast_multivariate_batch"):
        raise TypeError(
            f"pipeline {type(pipe).__name__} does not implement forecast_multivariate_batch"
        )
    dist_qs = (_native_quantiles(pipe) or _DEFAULT_DIST_QUANTILES) if need_dist else ()
    fan = _resolve_fan_levels(pipe) if req_qs is not None else ()
    ask_qs = sorted({0.5, *fan, *dist_qs})
    return _QuantilePlan(
        req_qs,
        ask_qs,
        ask_qs.index(0.5),
        [ask_qs.index(q) for q in dist_qs],
        np.asarray(dist_qs, dtype=float),
        fan,
        tuple(ask_qs.index(q) for q in fan),
    )


def _transform_target_values(arr: np.ndarray, log_transform: bool) -> np.ndarray:
    if not log_transform:
        return arr
    if (arr[np.isfinite(arr)] < 0.0).any():
        raise ValueError("log_transform requires non-negative target values")
    return np.where(np.isfinite(arr), np.log1p(np.maximum(arr, 0.0)), np.nan)


def _resolve_freeze_idx(df: pd.DataFrame, design: ICNDesign) -> int | None:
    if design.task_mode != "pre_intervention_frozen" or design.freeze_at is None:
        return None
    ts = pd.Timestamp(design.freeze_at)
    if isinstance(df.index, pd.DatetimeIndex):
        if df.index.tz is not None and ts.tz is None:
            ts = ts.tz_localize(df.index.tz)
        elif df.index.tz is None and ts.tz is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
    return int(df.index.searchsorted(ts, side="left"))


def _prepare_gap_covariates(
    factual_full: pd.DataFrame,
    past: pd.DataFrame,
    cols: list[str],
    gap_eff: int,
    design: ICNDesign,
) -> tuple[pd.DataFrame, int]:
    """Validate or explicitly impute missing future covariates inside the gap interval."""
    if gap_eff <= 0 or not cols:
        return factual_full, 0
    gap_slice = factual_full.iloc[:gap_eff]
    bad_cols: list[str] = []
    missing_masks: dict[str, np.ndarray] = {}
    for c in cols:
        if c not in gap_slice.columns:
            bad_cols.append(c)
            continue
        col_s = gap_slice[c]
        if pd.api.types.is_numeric_dtype(col_s):
            vals = pd.to_numeric(col_s, errors="coerce").to_numpy(dtype=float)
            mask = ~np.isfinite(vals)
        else:
            mask = col_s.isna().to_numpy(dtype=bool)
        if bool(mask.any()):
            bad_cols.append(c)
            missing_masks[c] = mask
    if not bad_cols:
        return factual_full, 0
    if design.gap_covariates == "require":
        raise ValueError(
            f"Gap interval ({gap_eff} step(s)) is missing future covariate values in {bad_cols}; "
            "provide complete gap covariates or set ICNDesign(gap_covariates='impute_past_mean')."
        )
    filled = factual_full.copy()
    n_imputed = 0
    for c, mask in missing_masks.items():
        idx_rows = filled.index[:gap_eff][mask]
        n_imputed += int(mask.sum())
        if pd.api.types.is_numeric_dtype(filled[c]):
            past_vals = pd.to_numeric(past[c], errors="coerce").to_numpy(dtype=float)
            fin = past_vals[np.isfinite(past_vals)]
            fill_val: Any = float(np.mean(fin)) if fin.size else 0.0
        else:
            past_non_na = past[c].dropna()
            fill_val = past_non_na.mode().iloc[0] if len(past_non_na) else ""
        filled.loc[idx_rows, c] = fill_val
    return filled, n_imputed


def _iter_anchor_windows(
    df: pd.DataFrame,
    work: np.ndarray,
    design: ICNDesign,
    *,
    skip_reasons: dict[str, int] | None = None,
    candidate_counter: list[int] | None = None,
    freeze_idx: int | None = None,
) -> Iterator[tuple[int, int, int, int, pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame]]:
    n = len(df)
    first = (
        design.context_length
        if design.min_context is None
        else max(1, min(design.min_context, n - 1))
    )
    if freeze_idx is not None and first < freeze_idx <= n - design.block_h:
        # Start one window exactly at the freeze. Off the grid, the hours after it would be
        # forecast from a context that ends up to a stride earlier.
        first += (freeze_idx - first) % design.stride
    for s in range(first, max(first, n - design.block_h) + 1, design.stride):
        e = min(s + design.block_h, n)
        if (horizon := e - s) <= 0:
            continue
        if candidate_counter is not None:
            candidate_counter[0] += 1
        raw_past_end = s - int(design.gap_h)
        past_end = min(raw_past_end, freeze_idx) if freeze_idx is not None else raw_past_end
        if past_end <= 0:
            if skip_reasons is not None:
                reason = (
                    "insufficient_context_before_freeze"
                    if (freeze_idx is not None and raw_past_end > 0)
                    else "insufficient_context_after_gap"
                )
                skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
            continue
        gap_eff = s - past_end
        ctx_start = max(0, past_end - design.context_length)
        yield (
            s,
            e,
            horizon,
            gap_eff,
            df.iloc[ctx_start:past_end],
            work[..., ctx_start:past_end],
            df.iloc[past_end:e],
            df.iloc[s:e],
        )


def _factual_error_seg(
    obs_seg: np.ndarray, z_obs_seg: np.ndarray, pred_fact: np.ndarray, log_transform: bool
) -> np.ndarray:
    if log_transform:
        err = np.abs(pred_fact - z_obs_seg)
    else:
        fin_obs = obs_seg[np.isfinite(obs_seg)]
        obs_sd = float(np.std(fin_obs)) if fin_obs.size else 1.0
        err = np.abs(pred_fact - obs_seg) / np.maximum(np.maximum(np.abs(obs_seg), obs_sd), 1e-6)
    return np.where(np.isfinite(err), err, 0.0)


def _compute_anchor_paired(
    obs_seg: np.ndarray,
    z_obs_seg: np.ndarray,
    pred_fact: np.ndarray,
    pred_cf: np.ndarray,
    design: ICNDesign,
    has_met: bool,
    *,
    pred_fact_dist_q: np.ndarray | None = None,
    preds_dist_q_cf: np.ndarray | None = None,
    dist_q_arr: np.ndarray | None = None,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(paired_mode, fact_level, cf_levels, cf_level_mean, paired)`` for an anchor.

    ``paired_mode="auto"`` resolves to ``log_ratio`` for a non-negative anchor
    and to ``additive`` otherwise. It never resolves to ``ratio``.

    ``ratio`` divides by the factual forecast, ``y * cf / fact``. That diverges as
    the forecast nears zero: a night-time NO or SO2 hour, or noise around a low
    baseline. ``log_ratio`` applies the same shift in ``log1p`` space, so it is
    additive near zero and multiplicative at scale, with no division.
    """
    if design.paired_mode != "auto":
        pmode = design.paired_mode
    elif design.log_transform:
        pmode = "log_ratio"
    else:
        fin_obs = obs_seg[np.isfinite(obs_seg)]
        pmode = "log_ratio" if (fin_obs.size and float(np.min(fin_obs)) >= 0.0) else "additive"
    fact_level = np.maximum(np.expm1(pred_fact), 0.0) if design.log_transform else pred_fact
    cf_levels = np.maximum(np.expm1(pred_cf), 0.0) if design.log_transform else pred_cf
    cf_level_mean = cf_levels.mean(axis=0)

    if not has_met:
        paired = (
            np.where(np.isfinite(obs_seg), np.maximum(obs_seg, 0.0), np.nan)
            if design.log_transform
            else obs_seg.copy()
        )
    elif pmode == "rank":
        if pred_fact_dist_q is None or preds_dist_q_cf is None or dist_q_arr is None:
            raise ValueError("paired_mode='rank' requires quantile fan outputs")
        if design.log_transform:
            pz = _rank_transport_anchor(
                z_obs_seg, pred_fact_dist_q, preds_dist_q_cf, dist_q_arr, non_negative=False
            )
            paired = np.where(np.isfinite(pz), np.maximum(np.expm1(pz), 0.0), np.nan)
        else:
            fin_o = obs_seg[np.isfinite(obs_seg)]
            paired = _rank_transport_anchor(
                obs_seg,
                pred_fact_dist_q,
                preds_dist_q_cf,
                dist_q_arr,
                non_negative=bool(fin_o.size and np.min(fin_o) >= 0.0),
            )
    elif pmode == "additive":
        paired = obs_seg + (cf_level_mean - fact_level)
    elif pmode == "log_ratio":
        if design.log_transform:
            paired = np.maximum(np.expm1(z_obs_seg + (pred_cf.mean(axis=0) - pred_fact)), 0.0)
        else:
            z_shift = np.log1p(np.maximum(cf_level_mean, 0.0)) - np.log1p(
                np.maximum(fact_level, 0.0)
            )
            paired = np.where(
                np.isfinite(obs_seg),
                np.maximum(np.expm1(np.log1p(np.maximum(obs_seg, 0.0)) + z_shift), 0.0),
                np.nan,
            )
    else:  # "ratio"
        denom = fact_level if design.log_transform else pred_fact
        with np.errstate(divide="ignore", invalid="ignore"):
            paired = obs_seg * np.where(np.abs(denom) > 1e-6, cf_level_mean / denom, np.nan)
    return pmode, fact_level, cf_levels, cf_level_mean, paired


def _record_anchor_draws(
    acc: _DirResult,
    s: int,
    e: int,
    obs_seg: np.ndarray,
    z_obs_seg: np.ndarray,
    pred_fact: np.ndarray,
    pred_cf: np.ndarray,
    preds_q_cf: np.ndarray | None,
    design: ICNDesign,
    has_met: bool,
    fan_idx: tuple[int, ...],
    *,
    pred_fact_dist_q: np.ndarray | None = None,
    preds_dist_q_cf: np.ndarray | None = None,
    dist_q_arr: np.ndarray | None = None,
    lead_offset: int = 0,
) -> None:
    """Record one anchor's factual/counterfactual level, paired, and quantile draws."""
    pmode, fact_level, cf_levels, cf_level_mean, paired = _compute_anchor_paired(
        obs_seg,
        z_obs_seg,
        pred_fact,
        pred_cf,
        design,
        has_met,
        pred_fact_dist_q=pred_fact_dist_q,
        preds_dist_q_cf=preds_dist_q_cf,
        dist_q_arr=dist_q_arr,
    )
    err_seg = _factual_error_seg(obs_seg, z_obs_seg, pred_fact, design.log_transform)
    for offset, h in enumerate(range(s, e)):
        lead = lead_offset + offset
        acc.level_draws.setdefault(h, []).extend((float(v), lead) for v in cf_levels[:, offset])
        acc.paired_draws.setdefault(h, []).append((float(paired[offset]), lead))
        acc.factual_draws.setdefault(h, []).append((float(fact_level[offset]), lead))
        acc.anchor_values.setdefault(h, []).append(float(cf_levels[:, offset].mean()))
        acc.mc_vars.setdefault(h, []).append(float(cf_levels[:, offset].var()))
        acc.factual_errors.setdefault(h, []).append(float(err_seg[offset]))

    if preds_q_cf is not None and fan_idx:
        fin_o = obs_seg[np.isfinite(obs_seg)]
        non_neg = bool(fin_o.size and np.min(fin_o) >= 0.0)
        raw_q = preds_q_cf[:, list(fan_idx), :]  # (draws, levels, horizon)
        cf_q = np.maximum(np.expm1(raw_q), 0.0) if design.log_transform else raw_q
        if pmode == "additive":
            p_q = obs_seg + (cf_q - fact_level)
        elif pmode == "rank":
            shifted = paired + (cf_q - cf_level_mean)
            p_q = np.maximum(shifted, 0.0) if (design.log_transform or non_neg) else shifted
        elif design.log_transform:
            p_q = np.maximum(np.expm1(z_obs_seg + (raw_q - pred_fact)), 0.0)
        elif pmode == "log_ratio":
            z_s = np.log1p(np.maximum(cf_q, 0.0)) - np.log1p(np.maximum(fact_level, 0.0))
            p_q = np.maximum(np.expm1(np.log1p(np.maximum(obs_seg, 0.0)) + z_s), 0.0)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                p_q = np.where(
                    (pred_fact > 1e-6) & (obs_seg >= 0.0), obs_seg * (cf_q / pred_fact), np.nan
                )
        for offset, h in enumerate(range(s, e)):
            acc.quantile_draws.setdefault(h, []).append(cf_q[:, :, offset].copy())
            acc.paired_quantile_draws.setdefault(h, []).append(p_q[:, :, offset].copy())

    for h in range(s, e):
        acc.anchor_count[h] = acc.anchor_count.get(h, 0) + 1
    acc.n_anchors_used += 1


def _run_univariate_batch(
    pipeline: ICLPipeline,
    flat_items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
    cols: list[str],
    target: str,
    qplan: _QuantilePlan,
    point_estimate: str = "median",
) -> tuple[np.ndarray, np.ndarray | None]:
    if qplan.ask_qs:
        q_pipe: Any = pipeline
        preds_q = np.asarray(
            q_pipe.forecast_quantiles_batch(flat_items, cols, target, qplan.ask_qs), dtype=float
        )
        preds_med = (
            _trapezoidal_quantile_mean(preds_q[:, qplan.dist_idx, :], qplan.dist_q_arr)
            if (point_estimate == "quantile_mean" and qplan.dist_idx)
            else preds_q[:, qplan.i50_ask, :]
        )
        return preds_med, preds_q
    if hasattr(pipeline, "forecast_batch"):
        b_pipe: Any = pipeline
        return np.asarray(b_pipe.forecast_batch(flat_items, cols, target), dtype=float), None
    return np.stack(
        [
            np.asarray(pipeline.forecast(h_i, p_i, f_i, cols, target), dtype=float)
            for h_i, p_i, f_i in flat_items
        ]
    ), None


def _batch_limit_for(pipeline: Any, min_items: int, can_batch: bool) -> int:
    if not can_batch:
        return 1
    est_bs = getattr(getattr(pipeline, "estimator", None), "batch_size", None)
    return max(int(est_bs) if est_bs is not None else 32, min_items)


def _unpack_anchor_preds(
    preds_med: np.ndarray,
    preds_q: np.ndarray | None,
    cursor: int,
    n_cf: int,
    has_met: bool,
    n_resamples: int,
    qplan: _QuantilePlan,
    var_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    pred_fact = preds_med[cursor] if var_idx is None else preds_med[cursor, var_idx]
    fact_q_row = (
        None
        if preds_q is None
        else (preds_q[cursor] if var_idx is None else preds_q[cursor, var_idx])
    )
    if has_met:
        pred_cf = (
            preds_med[cursor + 1 : cursor + 1 + n_cf]
            if var_idx is None
            else preds_med[cursor + 1 : cursor + 1 + n_cf, var_idx]
        )
        preds_q_cf = (
            None
            if preds_q is None
            else (
                preds_q[cursor + 1 : cursor + 1 + n_cf]
                if var_idx is None
                else preds_q[cursor + 1 : cursor + 1 + n_cf, var_idx]
            )
        )
    else:
        pred_cf = np.repeat(pred_fact[None, :], n_resamples, axis=0)
        preds_q_cf = (
            np.repeat(fact_q_row[None, :, :], n_resamples, axis=0)
            if fact_q_row is not None
            else None
        )
    fact_dq = fact_q_row[qplan.dist_idx, :] if (fact_q_row is not None and qplan.dist_idx) else None
    cf_dq = (
        preds_q_cf[:, qplan.dist_idx, :] if (preds_q_cf is not None and qplan.dist_idx) else None
    )
    return pred_fact, pred_cf, preds_q_cf, fact_dq, cf_dq
