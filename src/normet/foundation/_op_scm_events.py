"""Chronos synthetic control, embedding donor selection, anomaly scoring, and event detection."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..core import time_align
from .calibration import (
    AdaptiveConformalCalibrator,
    CalibratedEstimator,
    QuantileCalibration,
)
from .chronos import ChronosEmbedder
from .estimator import (
    ChronosEstimator,
    CounterfactualResult,
    InsufficientContextError,
    to_regular_index,
)

log = logging.getLogger("normet.foundation.operators")


def _align_timestamp(value: str | pd.Timestamp, index: pd.DatetimeIndex) -> pd.Timestamp:
    return time_align._align_timestamp(value, index)


def _pivot_panel(
    df: pd.DataFrame,
    *,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    treated_unit: str,
    donors: Sequence[str] | None,
) -> tuple[pd.DataFrame, str, list[str]]:
    missing = [c for c in (date_col, unit_col, outcome_col) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required panel columns: {missing}")
    if not treated_unit:
        raise ValueError("`treated_unit` must be non-empty")
    work = df[[date_col, unit_col, outcome_col]].copy()
    work[date_col], work[unit_col] = pd.to_datetime(work[date_col]), work[unit_col].astype(str)
    treated_key = str(treated_unit)
    panel = work.pivot_table(
        index=date_col, columns=unit_col, values=outcome_col, aggfunc="mean"
    ).sort_index()
    panel.columns = [str(c) for c in panel.columns]
    if treated_key not in panel.columns:
        raise ValueError(f"Treated unit {treated_unit!r} not found in panel")
    if donors is None:
        donor_pool = [c for c in panel.columns if c != treated_key]
    else:
        donor_pool = [str(u) for u in dict.fromkeys(donors) if str(u) != treated_key]
        absent = [u for u in donor_pool if u not in panel.columns]
        if absent:
            raise ValueError(f"Donor unit(s) not found in panel: {absent}")
    if not donor_pool:
        raise ValueError("No valid donor units available after excluding treated unit")
    return panel[[treated_key, *donor_pool]].copy(), treated_key, donor_pool


def chronos_scm(
    estimator: ChronosEstimator,
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    unit_col: str = "ID",
    outcome_col: str = "value",
    treated_unit: str,
    cutoff_date: str | pd.Timestamp,
    donors: Sequence[str] | None = None,
    met_df: pd.DataFrame | None = None,
    met_covariates: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    validation_steps: int | None = None,
    max_horizon: int | None = None,
    calibrated: bool = False,
    rollout: str = "quantile",
    freq: str | None = None,
) -> CounterfactualResult:
    """Zero-shot covariate-conditioned Synthetic Control with Chronos."""
    panel, treated_key, donor_pool = _pivot_panel(
        df,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        treated_unit=treated_unit,
        donors=donors,
    )
    if freq is not None:
        panel = to_regular_index(panel, freq=freq)
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise TypeError("Panel index must be a DatetimeIndex")
    cutoff_ts = _align_timestamp(cutoff_date, panel.index)
    pre_mask = panel.index < cutoff_ts
    empty_donors = [
        d for d in donor_pool if not np.isfinite(panel.loc[pre_mask, d].to_numpy(dtype=float)).any()
    ]
    if empty_donors:
        raise ValueError(f"Donor unit(s) have no finite pre-cutoff data: {empty_donors}")

    met_cols: list[str] = []
    past_only_cols = [str(c) for c in dict.fromkeys(past_only_covariates or ())]
    if met_df is not None:
        m = met_df.copy()
        if not isinstance(m.index, pd.DatetimeIndex):
            m = m.set_index(
                date_col if date_col in m.columns else ("date" if "date" in m.columns else m.index)
            )
            m.index = pd.to_datetime(m.index)
        m = m.sort_index()
        if met_covariates is not None:
            met_cols = [str(c) for c in met_covariates]
            missing_met = [c for c in met_cols if c not in m.columns]
            if missing_met:
                raise KeyError(f"met_covariates absent from met_df: {missing_met}")
        else:
            met_cols = [str(c) for c in m.columns if str(c) not in set(past_only_cols)]
        missing_po = [c for c in past_only_cols if c not in m.columns]
        if missing_po:
            raise KeyError(f"past_only_covariates absent from met_df: {missing_po}")
        all_met = list(dict.fromkeys([*met_cols, *past_only_cols]))
        collisions = set(panel.columns) & set(all_met)
        if collisions:
            raise ValueError(f"met_df columns collide with panel unit names: {sorted(collisions)}")
        panel = panel.join(m[all_met].reindex(panel.index))
    else:
        if met_covariates is not None:
            raise ValueError("`met_covariates` requires `met_df`")
        if past_only_cols:
            raise ValueError("`past_only_covariates` requires `met_df`")

    pre_len = int(pre_mask.sum())
    val_steps = (
        (
            min(estimator.prediction_length, pre_len - estimator.context_length)
            if pre_len > estimator.context_length
            else estimator.prediction_length
        )
        if validation_steps is None
        else int(validation_steps)
    )
    res = estimator.counterfactual(
        panel,
        treated_key,
        cutoff_ts,
        features=[*donor_pool, *met_cols],
        quantiles=quantiles,
        validation_hours=val_steps,
        max_horizon=max_horizon,
        calibrated=calibrated,
        past_only_covariates=past_only_cols,
        rollout=rollout,
    )
    res.summary.update(
        {
            "method": "chronos_scm",
            "treated_unit": treated_key,
            "n_donors": len(donor_pool),
            "donors": list(donor_pool),
            "met_covariates": list(met_cols),
            "rollout": rollout,
        }
    )
    return res


def select_donors_by_embedding(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    unit_col: str = "ID",
    outcome_col: str = "value",
    treated_unit: str,
    cutoff_date: str | pd.Timestamp,
    donors: Sequence[str] | None = None,
    embedder: ChronosEmbedder | None = None,
    context_length: int = 2048,
    top_k: int | None = None,
    min_similarity: float | None = None,
) -> pd.DataFrame:
    """Rank and filter synthetic-control donors using pre-cutoff Chronos embeddings."""
    if top_k is not None and int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    panel, treated_key, donor_pool = _pivot_panel(
        df,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        treated_unit=treated_unit,
        donors=donors,
    )
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise TypeError("Panel index must be a DatetimeIndex")
    pre = panel.loc[panel.index < _align_timestamp(cutoff_date, panel.index)]
    if pre.empty:
        raise ValueError("No pre-cutoff observations available for donor selection")
    emb = embedder if embedder is not None else ChronosEmbedder()
    eff_ctx, min_cov = min(int(context_length), len(pre)), float(getattr(emb, "min_coverage", 0.1))
    if float(np.isfinite(pre[treated_key].to_numpy(dtype=float)[-eff_ctx:]).mean()) < min_cov:
        raise InsufficientContextError(
            f"Treated unit {treated_key!r} has insufficient pre-cutoff coverage (< {min_cov:.0%})"
        )
    valid_donors = [
        d
        for d in donor_pool
        if float(np.isfinite(pre[d].to_numpy(dtype=float)[-eff_ctx:]).mean()) >= min_cov
    ]
    if not valid_donors:
        raise ValueError("No candidate donors meet minimum pre-cutoff coverage")

    vecs = emb.embed_stations(pre[[treated_key, *valid_donors]], context_length=eff_ctx)
    t_vec = np.asarray(vecs[treated_key], dtype=float)
    t_norm = float(np.linalg.norm(t_vec))
    scored = sorted(
        [
            (
                d,
                float(np.dot(t_vec, np.asarray(vecs[d], dtype=float)) / denom)
                if (denom := t_norm * float(np.linalg.norm(np.asarray(vecs[d], dtype=float)))) > 0.0
                else 0.0,
            )
            for d in valid_donors
        ],
        key=lambda p: (-p[1], p[0]),
    )
    return pd.DataFrame(
        [
            {
                "unit": u,
                "similarity": s,
                "rank": r,
                "selected": (min_similarity is None or s >= float(min_similarity))
                and (top_k is None or r <= int(top_k)),
            }
            for r, (u, s) in enumerate(scored, start=1)
        ],
        columns=["unit", "similarity", "rank", "selected"],
    )


def _resolve_cal_and_base(
    estimator: Any, calibration: QuantileCalibration | CalibratedEstimator | None
) -> tuple[Any, QuantileCalibration | None]:
    base = estimator.base if isinstance(estimator, CalibratedEstimator) else estimator
    cal: QuantileCalibration | CalibratedEstimator | None = (
        (calibration if calibration is not None else estimator.calibration)
        if isinstance(estimator, CalibratedEstimator)
        else calibration
    )
    return base, (cal.calibration if isinstance(cal, CalibratedEstimator) else cal)


def _outward_monotone(q_vals: np.ndarray, q_levels: np.ndarray) -> np.ndarray:
    qv = np.asarray(q_vals, dtype=float).copy()
    mid = int(np.argmin(np.abs(q_levels - 0.5)))
    qv[: mid + 1] = np.minimum.accumulate(qv[: mid + 1][::-1])[::-1]
    qv[mid:] = np.maximum.accumulate(qv[mid:])
    return qv


def _empirical_pit(y: float, q_vals: np.ndarray, q_levels: np.ndarray) -> float:
    qv = _outward_monotone(q_vals, q_levels)
    if y < qv[0]:
        return 0.0
    if y > qv[-1]:
        return 1.0
    eq = np.flatnonzero(qv == y)
    return (
        float(0.5 * (q_levels[eq[0]] + q_levels[eq[-1]]))
        if eq.size > 1
        else float(np.interp(y, qv, q_levels, left=0.0, right=1.0))
    )


def _rolling_forecast_spans(
    base: Any,
    df: pd.DataFrame,
    target: str,
    covariates: Sequence[str] | None,
    past_only_covariates: Sequence[str] | None,
    horizon: int,
    step: int,
    what: str,
) -> tuple[
    np.ndarray, list[str], list[str], list[tuple[int, int]], dict[tuple[int, int], np.ndarray]
]:
    cols, past_only_cols = base._resolve_cols(df, target, covariates, past_only_covariates)
    n, ctx = len(df), int(base.context_length)
    spans = [(s, min(s + horizon, n)) for s in range(ctx, n, step)]
    if not spans:
        raise InsufficientContextError(
            f"need more than context_length ({ctx}) rows for {what}, got {n}"
        )
    obs = df[target].to_numpy(dtype=float)
    obs_f32 = obs.astype(np.float32)
    skipped = base._blocks_without_context(obs, spans, what)
    active = [sp for sp in spans if sp not in skipped]
    by_len: dict[int, list[tuple[int, int]]] = {}
    for sp in active:
        by_len.setdefault(sp[1] - sp[0], []).append(sp)
    raw_by_span: dict[tuple[int, int], np.ndarray] = {}
    for blen, group in by_len.items():
        items = [
            (obs_f32[max(0, s - ctx) : s], df.iloc[max(0, s - ctx) : s], df.iloc[s:e])
            for s, e in group
        ]
        blocks = (
            base._forecast_blocks(items, cols, blen, past_only_cols=past_only_cols)
            if past_only_cols
            else base._forecast_blocks(items, cols, blen)
        )
        for sp, raw_block in zip(group, blocks, strict=True):
            raw_by_span[sp] = np.asarray(raw_block, dtype=float)
    return obs, cols, past_only_cols, active, raw_by_span


def chronos_anomaly_scores(
    estimator: Any,
    df: pd.DataFrame,
    target: str,
    *,
    covariates: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    stride: int | None = None,
    interval: tuple[float, float] = (0.1, 0.9),
    calibration: QuantileCalibration | CalibratedEstimator | None = None,
    adaptive: bool = False,
    aci_gamma: float = 0.05,
    aci_window: int = 336,
) -> pd.DataFrame:
    """Score per-timestamp anomalies conditioned on meteorology via Chronos."""
    lo, hi = float(interval[0]), float(interval[1])
    if not (0.0 < lo < 0.5 < hi < 1.0):
        raise ValueError(f"`interval` must satisfy 0 < low < 0.5 < high < 1, got {interval!r}")
    if target not in df.columns:
        raise KeyError(f"target column absent from frame: {target!r}")
    base, cal = _resolve_cal_and_base(estimator, calibration)
    base._check_index(df.index)
    horizon = int(base.prediction_length)
    step = int(stride) if stride is not None else horizon
    if step <= 0:
        raise ValueError(f"stride must be positive, got {step}")

    obs, _, _, active, raw_by_span = _rolling_forecast_spans(
        base, df, target, covariates, past_only_covariates, horizon, step, "anomaly scoring"
    )
    n, q_levels = len(df), np.asarray(base.quantile_levels, dtype=float)
    q_sum, q_cnt = np.zeros((len(q_levels), n), dtype=float), np.zeros(n, dtype=int)
    for s, e in active:
        blk = (
            cal.rescale_block(raw_by_span[(s, e)], base._q_index)
            if cal is not None
            else raw_by_span[(s, e)]
        )
        q_sum[:, s:e] += blk
        q_cnt[s:e] += 1

    expected, lower, upper, pit, tail_p, surprise, z_score = (np.full(n, np.nan) for _ in range(7))
    aci_scale = aci_alpha = None
    covered = q_cnt > 0
    if covered.any():
        q_mean = q_sum[:, covered] / q_cnt[covered][None, :]
        expected[covered], lower[covered], upper[covered] = (
            q_mean[base._q_index(0.5)],
            q_mean[base._q_index(lo)],
            q_mean[base._q_index(hi)],
        )
        lower_cal, upper_cal = lower, upper
        if adaptive:
            cal_df = AdaptiveConformalCalibrator(
                alpha=1.0 - (hi - lo), gamma=aci_gamma, window=aci_window
            ).calibrate_series(
                pd.Series(obs), pd.Series(expected), pd.Series(lower), pd.Series(upper)
            )
            aci_scale, aci_alpha = (
                cal_df["scale"].to_numpy(dtype=float),
                cal_df["alpha_t"].to_numpy(dtype=float),
            )
            lower_cal, upper_cal = (
                cal_df["lower_cal"].to_numpy(dtype=float),
                cal_df["upper_cal"].to_numpy(dtype=float),
            )
        for lj, t in enumerate(np.flatnonzero(covered)):
            y, qv = obs[t], q_mean[:, lj]
            if not (np.isfinite(y) and np.all(np.isfinite(qv))):
                continue
            if (
                adaptive
                and aci_scale is not None
                and np.isfinite(aci_scale[t])
                and aci_scale[t] > 0.0
            ):
                qv = expected[t] + aci_scale[t] * (qv - expected[t])
                lower[t], upper[t] = lower_cal[t], upper_cal[t]
            p = _empirical_pit(float(y), qv, q_levels)
            tp = float(2.0 * min(p, 1.0 - p))
            pit[t], tail_p[t], surprise[t] = p, tp, float(-np.log10(max(tp, 1e-6)))
            half = 0.5 * (upper[t] - lower[t])
            if half > 0.0 and np.isfinite(half):
                z_score[t] = float((y - expected[t]) / half)

    out_cols: dict[str, np.ndarray] = {
        "observed": obs,
        "expected": expected,
        "lower": lower,
        "upper": upper,
        "pit": pit,
        "tail_p": tail_p,
        "surprise": surprise,
        "z_score": z_score,
    }
    if adaptive:
        out_cols["aci_scale"] = aci_scale if aci_scale is not None else np.full(n, np.nan)
        out_cols["aci_alpha"] = aci_alpha if aci_alpha is not None else np.full(n, np.nan)
    return pd.DataFrame(out_cols, index=df.index)


def _find_nan_runs(values: np.ndarray) -> list[tuple[int, int]]:
    diff = np.diff(np.concatenate([[False], ~np.isfinite(values), [False]]).astype(int))
    return list(
        zip(np.flatnonzero(diff == 1).tolist(), np.flatnonzero(diff == -1).tolist(), strict=True)
    )


def detect_chronos_events(
    estimator: Any,
    df: pd.DataFrame,
    target: str,
    *,
    alpha: float = 0.05,
    min_length: int = 1,
    direction: str = "both",
    covariates: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    stride: int | None = None,
    interval: tuple[float, float] = (0.1, 0.9),
    calibration: QuantileCalibration | CalibratedEstimator | None = None,
    adaptive: bool = False,
    aci_gamma: float = 0.05,
    aci_window: int = 336,
) -> pd.DataFrame:
    """Detect consecutive weather-conditioned anomalous intervals via Chronos."""
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if int(min_length) < 1:
        raise ValueError(f"min_length must be >= 1, got {min_length}")
    if direction not in ("both", "high", "low"):
        raise ValueError(f"direction must be 'both', 'high', or 'low', got {direction!r}")
    scores = chronos_anomaly_scores(
        estimator,
        df,
        target,
        covariates=covariates,
        past_only_covariates=past_only_covariates,
        stride=stride,
        interval=interval,
        calibration=calibration,
        adaptive=adaptive,
        aci_gamma=aci_gamma,
        aci_window=aci_window,
    )
    q_levels = np.asarray(_resolve_cal_and_base(estimator, None)[0].quantile_levels, dtype=float)
    floor = 2.0 * min(float(q_levels[0]), 1.0 - float(q_levels[-1]))
    if float(alpha) < floor * (1.0 - 1e-9):
        # Beyond the outermost quantile the tail probability is only known to be below `floor`.
        warnings.warn(
            f"alpha={float(alpha):g} is finer than the checkpoint's outermost quantiles resolve: "
            f"about {floor:.2g} of ordinary hours will be flagged, not {float(alpha):g}.",
            UserWarning,
            stacklevel=2,
        )
    tp, pit, surp = (
        scores["tail_p"].to_numpy(dtype=float),
        scores["pit"].to_numpy(dtype=float),
        scores["surprise"].to_numpy(dtype=float),
    )
    resid = (scores["observed"] - scores["expected"]).to_numpy(dtype=float)
    mask = np.isfinite(tp) & np.isfinite(pit) & (tp <= float(alpha))
    if direction == "high":
        mask &= pit > 0.5
    elif direction == "low":
        mask &= pit < 0.5
    cols_out = ["start", "end", "n", "direction", "max_surprise", "mean_surprise", "mean_residual"]
    idx = pd.DatetimeIndex(scores.index)
    rows = [
        {
            "start": idx[s],
            "end": idx[e - 1],
            "n": int(e - s),
            "direction": "high" if float(np.nanmean(resid[s:e])) >= 0.0 else "low",
            "max_surprise": float(np.nanmax(surp[s:e])),
            "mean_surprise": float(np.nanmean(surp[s:e])),
            "mean_residual": float(np.nanmean(resid[s:e])),
        }
        for s, e in _find_nan_runs(np.where(mask, np.nan, 0.0))
        if e - s >= int(min_length)
    ]
    return (
        pd.DataFrame(rows, columns=cols_out)
        .sort_values("max_surprise", ascending=False)
        .reset_index(drop=True)
        if rows
        else pd.DataFrame(columns=cols_out)
    )
