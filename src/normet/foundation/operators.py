"""First-principles scientific operators built on Chronos."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .calibration import (
    AdaptiveConformalCalibrator,
    CalibratedEstimator,
    QuantileCalibration,
    calibrate_quantiles,
)
from .chronos import ChronosEmbedder, _to_numpy_f32
from .estimator import (
    ChronosEstimator,
    CounterfactualResult,
    InsufficientContextError,
    _pipeline_family,
    to_regular_index,
)

log = logging.getLogger(__name__)

__all__ = [
    "chronos_scm",
    "select_donors_by_embedding",
    "chronos_anomaly_scores",
    "detect_chronos_events",
    "chronos_attention_attribution",
    "chronos_pdp",
    "chronos_impute",
    "chronos_backtest",
    "CovariateSensitivityCallback",
]


def _align_timestamp(value: str | pd.Timestamp, index: pd.DatetimeIndex) -> pd.Timestamp:
    ts, tz = pd.Timestamp(value), index.tz
    if tz is None:
        return ts.tz_localize(None) if ts.tzinfo is not None else ts
    return ts.tz_localize(tz) if ts.tzinfo is None else ts.tz_convert(tz)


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
    cols = (
        list(covariates)
        if covariates is not None
        else base._resolve_covariates(df, target, exclude=past_only_covariates or ())
    )
    past_only_cols = base._resolve_past_only_covariates(df, target, cols, past_only_covariates)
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


def _resolve_q_triple(
    estimator: ChronosEstimator, quantiles: Sequence[float]
) -> tuple[int, int, int]:
    qs = sorted(float(q) for q in quantiles)
    if not qs:
        raise ValueError("quantiles must not be empty")
    return (
        estimator._q_index(qs[0]),
        estimator._q_index(0.5 if 0.5 in qs else qs[len(qs) // 2]),
        estimator._q_index(qs[-1]),
    )


def _norm_layer_idx(entry: Any, n_layers: int) -> int:
    if isinstance(entry, bool) or not isinstance(entry, int):
        raise ValueError(f"layer indices must be integers, got {entry!r}")
    idx = n_layers + entry if entry < 0 else entry
    if not (0 <= idx < n_layers):
        raise ValueError(f"layer index {entry} out of range for {n_layers} layers")
    return idx


def _resolve_layers(layers: str | int | Sequence[int], n_layers: int) -> list[int]:
    if n_layers < 1:
        raise RuntimeError(f"Expected at least 1 transformer layer, got {n_layers}")
    if isinstance(layers, str):
        if layers.lower() == "all":
            return list(range(n_layers))
        if layers.lower() == "last":
            return [n_layers - 1]
        raise ValueError(f"layers string must be 'all' or 'last', got {layers!r}")
    if isinstance(layers, bool):
        raise ValueError(f"layers must not be bool, got {layers!r}")
    if isinstance(layers, int):
        return [_norm_layer_idx(layers, n_layers)]
    if isinstance(layers, Sequence):
        out = list(dict.fromkeys(_norm_layer_idx(e, n_layers) for e in layers))
        if not out:
            raise ValueError("layers sequence must not be empty")
        return out
    raise ValueError(f"Unsupported layers selector: {layers!r}")


def _extract_attentions(
    pipe: Any, item: dict[str, Any], context_length: int, horizon: int, n_series_expected: int
) -> tuple[list[np.ndarray], list[np.ndarray], int, int, int]:
    if hasattr(pipe, "inspect_attentions"):
        raw_g, raw_t, n_ctx, n_out = pipe.inspect_attentions(item, horizon)
        return (
            [_to_numpy_f32(w).astype(np.float64) for w in raw_g],
            [_to_numpy_f32(w).astype(np.float64) for w in raw_t],
            int(n_ctx),
            int(n_out),
            int(getattr(pipe, "input_patch_size", 16)),
        )

    from ..utils._omp import import_torch

    torch = import_torch()
    from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

    patch_out, cfg = int(pipe.model_output_patch_size), pipe.model.chronos_config
    n_out = min(math.ceil(horizon / patch_out), int(pipe.max_output_patches))
    batch = next(
        iter(
            Chronos2Dataset(
                [item],
                context_length=context_length,
                prediction_length=horizon,
                batch_size=max(1, n_series_expected + 1),
                output_patch_size=patch_out,
                mode=DatasetMode.TEST,
            )
        )
    )
    device = pipe.model.device
    context, group_ids, future_cov = (
        batch["context"].to(device=device, dtype=torch.float32),
        batch["group_ids"].to(device=device),
        batch["future_covariates"],
    )
    if future_cov is not None:
        future_cov = future_cov.to(device=device, dtype=torch.float32)
        output_size = n_out * patch_out
        if output_size > future_cov.shape[1]:
            future_cov = torch.cat(
                [
                    future_cov,
                    torch.full(
                        (future_cov.shape[0], output_size - future_cov.shape[1]),
                        float("nan"),
                        device=device,
                        dtype=future_cov.dtype,
                    ),
                ],
                dim=1,
            )
        elif output_size < future_cov.shape[1]:
            future_cov = future_cov[..., :output_size]
    with torch.no_grad():
        out = pipe.model(
            context=context,
            group_ids=group_ids,
            future_covariates=future_cov,
            num_output_patches=n_out,
            output_attentions=True,
        )
    if out.enc_group_self_attn_weights is None or out.enc_time_self_attn_weights is None:
        raise RuntimeError("Chronos model did not return encoder attention weights")
    g_list = [_to_numpy_f32(w).astype(np.float64) for w in out.enc_group_self_attn_weights]
    t_list = [_to_numpy_f32(w).astype(np.float64) for w in out.enc_time_self_attn_weights]
    return (
        g_list,
        t_list,
        int(g_list[0].shape[0]) - n_out - (1 if bool(getattr(cfg, "use_reg_token", True)) else 0),
        n_out,
        int(cfg.input_patch_size),
    )


def chronos_attention_attribution(
    estimator: ChronosEstimator,
    df: pd.DataFrame,
    target: str,
    anchor: pd.Timestamp | str,
    *,
    horizon: int | None = None,
    covariates: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    layers: str | int | Sequence[int] = "all",
) -> dict[str, Any]:
    """Inspect Chronos-2 white-box group and temporal attention weights at ``anchor``."""
    if target not in df.columns:
        raise KeyError(f"target column absent from frame: {target!r}")
    estimator._check_index(df.index)
    cols = (
        list(covariates)
        if covariates is not None
        else estimator._resolve_covariates(df, target, exclude=past_only_covariates or ())
    )
    past_only_cols = estimator._resolve_past_only_covariates(df, target, cols, past_only_covariates)
    past, future = estimator._window(
        df, pd.Timestamp(anchor), int(horizon or estimator.prediction_length)
    )
    hist = past[target].to_numpy(dtype=np.float32)
    estimator._check_context(hist)
    item = estimator._make_input(hist, past, future, cols, past_only_cols=past_only_cols)
    row_meta: list[tuple[str, str]] = (
        [(target, "target")]
        + [
            (c, "past_only")
            for c in sorted(
                c for c in item["past_covariates"] if c not in item["future_covariates"]
            )
        ]
        + [(c, "known_future") for c in sorted(item["future_covariates"])]
    )
    pipe = estimator._load_pipeline()
    if _pipeline_family(pipe) == "chronos-3":
        raise ValueError(
            "Attention attribution is a white-box Chronos-2 diagnostic: it builds the training-time Chronos2Dataset and reads the encoder's group/time attention "
            "weights. Chronos3Pipeline has no dataset class and a different forward signature, so construct the estimator with model_name='amazon/chronos-2' to inspect attention."
        )
    g_list, t_list, n_ctx, n_out, patch_in = _extract_attentions(
        pipe, item, estimator.context_length, len(future), len(row_meta)
    )
    layer_ids = _resolve_layers(layers, len(g_list))
    if int(g_list[0].shape[-1]) != len(row_meta):
        raise RuntimeError(
            f"Group attention variate count {g_list[0].shape[-1]} does not match expected series count {len(row_meta)}"
        )

    g_stack = np.stack([g_list[i] for i in layer_ids], axis=0)
    g_out = g_stack[:, -n_out:, :, 0, :].mean(axis=(0, 1, 2))
    g_ctx = g_stack[:, :n_ctx, :, 0, :].mean(axis=(0, 1, 2)) if n_ctx > 0 else np.zeros_like(g_out)
    shares = g_out / float(g_out.sum()) if float(g_out.sum()) > 0.0 else np.zeros_like(g_out)
    group_weights = (
        pd.DataFrame(
            [
                {
                    "variable": v,
                    "role": r,
                    "attention": float(a),
                    "share": float(sh),
                    "context_attention": float(ca),
                }
                for (v, r), a, sh, ca in zip(row_meta, g_out, shares, g_ctx, strict=True)
            ],
            columns=["variable", "role", "attention", "share", "context_attention"],
        )
        .sort_values("share", ascending=False)
        .reset_index(drop=True)
    )

    t_stack = np.stack([t_list[i] for i in layer_ids], axis=0)
    if n_ctx > 0:
        t_ctx = t_stack[:, 0, :, -n_out:, :n_ctx].mean(axis=(0, 1, 2))
        t_share = t_ctx / float(t_ctx.sum()) if float(t_ctx.sum()) > 0.0 else np.zeros_like(t_ctx)
        hist_len, left_pad = len(past), max(0, n_ctx * patch_in - len(past))
        time_weights = pd.DataFrame(
            [
                {
                    "patch_idx": p,
                    "date": past.index[
                        min(hist_len - 1, max(0, (p + 1) * patch_in - left_pad - 1))
                    ],
                    "attention": float(t_ctx[p]),
                    "share": float(t_share[p]),
                }
                for p in range(n_ctx)
            ],
            columns=["patch_idx", "date", "attention", "share"],
        )
    else:
        time_weights = pd.DataFrame(columns=["patch_idx", "date", "attention", "share"])
    return {
        "group_weights": group_weights,
        "time_weights": time_weights,
        "target_self_share": float(shares[0]),
        "covariate_share": float(np.clip(1.0 - float(shares[0]), 0.0, 1.0)),
        "n_layers": len(g_list),
        "layers": layer_ids,
        "num_context_patches": int(n_ctx),
        "num_output_patches": int(n_out),
    }


def _numeric_grid(
    series: pd.Series, quantile_range: tuple[float, float], grid_points: int
) -> np.ndarray | None:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    lo, hi = np.quantile(vals, quantile_range)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    return (
        np.array([float(lo)], dtype=float)
        if lo == hi
        else np.linspace(float(lo), float(hi), int(grid_points))
    )


def chronos_pdp(
    estimator: ChronosEstimator,
    df: pd.DataFrame,
    target: str,
    *,
    var_list: Sequence[str] | None = None,
    grid_points: int = 25,
    quantile_range: tuple[float, float] = (0.01, 0.99),
    n_anchors: int = 8,
    horizon: int | None = None,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    past_only_covariates: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute future-only in-context Partial Dependence curves with Chronos."""
    if target not in df.columns:
        raise KeyError(f"target column absent from frame: {target!r}")
    estimator._check_index(df.index)
    if int(grid_points) < 2:
        raise ValueError(f"grid_points must be >= 2, got {grid_points}")
    if int(n_anchors) < 1:
        raise ValueError(f"n_anchors must be >= 1, got {n_anchors}")
    q_lo, q_hi = float(quantile_range[0]), float(quantile_range[1])
    if not (0.0 <= q_lo < q_hi <= 1.0):
        raise ValueError(f"quantile_range must satisfy 0 <= lo < hi <= 1, got {quantile_range!r}")

    cols = estimator._resolve_covariates(df, target, exclude=past_only_covariates or ())
    past_only_cols = estimator._resolve_past_only_covariates(df, target, cols, past_only_covariates)
    if var_list is not None:
        vars_for_pdp = [
            str(v)
            for v in var_list
            if str(v) in df.columns
            and str(v) != target
            and pd.api.types.is_numeric_dtype(df[str(v)])
        ]
        for v in vars_for_pdp:
            if v not in cols:
                cols.append(v)
        past_only_cols = [c for c in past_only_cols if c not in set(vars_for_pdp)]
    else:
        vars_for_pdp = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    if not vars_for_pdp:
        raise ValueError("No valid numeric covariates available for chronos_pdp.")

    h, n = int(horizon or estimator.prediction_length), len(df)
    if n <= h:
        raise InsufficientContextError(
            f"need more than horizon ({h}) rows to compute chronos_pdp, got {n}"
        )
    obs, ctx = df[target].to_numpy(dtype=np.float32), int(estimator.context_length)
    valid_anchors = [
        a
        for a in range(ctx if n >= ctx + h else max(1, (n - h) // 2), n - h + 1)
        if estimator._context_coverage(obs[max(0, a - ctx) : a]) >= estimator.min_context_coverage
    ]
    if not valid_anchors:
        raise InsufficientContextError(
            f"no anchor window has {100 * estimator.min_context_coverage:.0f}% observed context for chronos_pdp"
        )
    pick = np.unique(
        np.linspace(0, len(valid_anchors) - 1, min(int(n_anchors), len(valid_anchors)), dtype=int)
    )
    anchor_windows = [
        (
            obs[max(0, valid_anchors[int(i)] - ctx) : valid_anchors[int(i)]],
            df.iloc[max(0, valid_anchors[int(i)] - ctx) : valid_anchors[int(i)]],
            df.iloc[valid_anchors[int(i)] : valid_anchors[int(i)] + h],
        )
        for i in pick
    ]

    rows: list[dict[str, Any]] = []
    q_indices: tuple[int, int, int] | None = None
    for var in vars_for_pdp:
        grid = _numeric_grid(df[var], (q_lo, q_hi), int(grid_points))
        if grid is None or len(grid) == 0:
            continue
        items = [
            (hist, past, future.assign(**{var: float(gv)}))
            for gv in grid
            for hist, past, future in anchor_windows
        ]
        blocks = (
            estimator._forecast_blocks(items, cols, h, past_only_cols=past_only_cols)
            if past_only_cols
            else estimator._forecast_blocks(items, cols, h)
        )
        if q_indices is None:
            q_indices = _resolve_q_triple(estimator, quantiles)
        qi_lo, qi_mid, qi_hi = q_indices
        reshaped = blocks.reshape(len(grid), len(anchor_windows), blocks.shape[1], blocks.shape[2])
        for gi, gv in enumerate(grid):
            med = reshaped[gi, :, qi_mid, :]
            rows.append(
                {
                    "variable": var,
                    "value": float(gv),
                    "pdp_mean": float(np.nanmean(med)),
                    "pdp_std": float(np.nanstd(med)),
                    "pdp_lower": float(np.nanmean(reshaped[gi, :, qi_lo, :])),
                    "pdp_upper": float(np.nanmean(reshaped[gi, :, qi_hi, :])),
                }
            )
    return pd.DataFrame(
        rows, columns=["variable", "value", "pdp_mean", "pdp_std", "pdp_lower", "pdp_upper"]
    )


def _find_nan_runs(values: np.ndarray) -> list[tuple[int, int]]:
    diff = np.diff(np.concatenate([[False], ~np.isfinite(values), [False]]).astype(int))
    return list(
        zip(np.flatnonzero(diff == 1).tolist(), np.flatnonzero(diff == -1).tolist(), strict=True)
    )


def chronos_impute(
    estimator: Any,
    df: pd.DataFrame,
    target: str,
    *,
    covariates: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    direction: str = "bidirectional",
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    max_gap: int | None = None,
    calibration: QuantileCalibration | CalibratedEstimator | None = None,
) -> pd.DataFrame:
    """Impute contiguous ``NaN`` gaps in ``target`` conditioned on meteorology."""
    if target not in df.columns:
        raise KeyError(f"target column absent from frame: {target!r}")
    if direction not in ("forward", "backward", "bidirectional"):
        raise ValueError(
            f"direction must be 'forward', 'backward', or 'bidirectional', got {direction!r}"
        )
    if max_gap is not None and int(max_gap) < 1:
        raise ValueError(f"max_gap must be >= 1, got {max_gap}")

    base, cal = _resolve_cal_and_base(estimator, calibration)
    base._check_index(df.index)
    cols = (
        list(covariates)
        if covariates is not None
        else base._resolve_covariates(df, target, exclude=past_only_covariates or ())
    )
    past_only_cols = base._resolve_past_only_covariates(df, target, cols, past_only_covariates)
    obs = df[target].to_numpy(dtype=float)
    n = len(obs)
    imputed, is_imputed, lower, upper = (
        obs.copy(),
        np.zeros(n, dtype=bool),
        np.full(n, np.nan),
        np.full(n, np.nan),
    )
    runs = [(s, e) for s, e in _find_nan_runs(obs) if max_gap is None or (e - s) <= int(max_gap)]

    if runs:
        ctx, step = int(base.context_length), int(base.prediction_length)
        q_indices: list[tuple[int, int, int]] = []

        def _roll_gap(
            frame: pd.DataFrame, target_arr: np.ndarray, s: int, e: int
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
            if s <= 0:
                return None
            ctx_start = max(0, s - ctx)
            init_hist = target_arr[ctx_start:s]
            if base._context_coverage(init_hist) < base.min_context_coverage:
                return None
            hist, past_df, med_l, lo_l, hi_l, cur = (
                init_hist.astype(np.float32, copy=True),
                frame.iloc[ctx_start:s],
                [],
                [],
                [],
                s,
            )
            while cur < e:
                nxt = min(cur + step, e)
                fut_df = frame.iloc[cur:nxt]
                blk = np.asarray(
                    base._forecast_block(hist, past_df, fut_df, cols, past_only_cols=past_only_cols)
                    if past_only_cols
                    else base._forecast_block(hist, past_df, fut_df, cols),
                    dtype=float,
                )
                if cal is not None:
                    blk = cal.rescale_block(blk, base._q_index)
                if not q_indices:
                    q_indices.append(_resolve_q_triple(base, quantiles))
                qi_lo, qi_mid, qi_hi = q_indices[0]
                med_c = np.asarray(blk[qi_mid], dtype=float)
                med_l.append(med_c)
                lo_l.append(np.asarray(blk[qi_lo], dtype=float))
                hi_l.append(np.asarray(blk[qi_hi], dtype=float))
                hist, past_df, cur = (
                    np.concatenate([hist, med_c.astype(np.float32)])[-ctx:],
                    pd.concat([past_df, fut_df]).iloc[-ctx:],
                    nxt,
                )
            return np.concatenate(med_l), np.concatenate(lo_l), np.concatenate(hi_l)

        use_fwd, use_bwd = (
            direction in ("forward", "bidirectional"),
            direction in ("backward", "bidirectional"),
        )
        rev_df, rev_obs = (
            (df.iloc[::-1].reset_index(drop=True), obs[::-1]) if use_bwd else (None, None)
        )
        for s, e in runs:
            length = e - s
            fwd = _roll_gap(df, obs, s, e) if use_fwd else None
            bwd_raw = (
                _roll_gap(rev_df, rev_obs, n - e, n - s)
                if (use_bwd and rev_df is not None and rev_obs is not None)
                else None
            )
            bwd = (
                (bwd_raw[0][::-1], bwd_raw[1][::-1], bwd_raw[2][::-1])
                if bwd_raw is not None
                else None
            )
            if fwd is not None and bwd is not None:
                k = np.arange(length, dtype=float)
                wf, wb = (length - k) / (length + 1.0), (k + 1.0) / (length + 1.0)
                med_f, lo_f, hi_f = (
                    wf * fwd[0] + wb * bwd[0],
                    wf * fwd[1] + wb * bwd[1],
                    wf * fwd[2] + wb * bwd[2],
                )
            elif fwd is not None:
                med_f, lo_f, hi_f = fwd
            elif bwd is not None:
                med_f, lo_f, hi_f = bwd
            else:
                log.warning(
                    "Skipping imputation of gap [%d:%d) (%d rows): insufficient observed context.",
                    s,
                    e,
                    length,
                )
                continue
            imputed[s:e], lower[s:e], upper[s:e], is_imputed[s:e] = med_f, lo_f, hi_f, True

    return pd.DataFrame(
        {
            "observed": obs,
            "imputed": imputed,
            "is_imputed": is_imputed,
            "lower": lower,
            "upper": upper,
        },
        index=df.index,
        columns=["observed", "imputed", "is_imputed", "lower", "upper"],
    )


def _summary_from_rows(
    y: np.ndarray,
    q_mat: np.ndarray,
    pits: np.ndarray,
    q_levels: np.ndarray,
    intervals: tuple[float, ...],
    crps_fn: Any,
    crps_obs_fn: Any,
    pinball_fn: Any,
) -> dict[str, Any]:
    from ..core.exceptions import DataError

    mid_i = int(np.argmin(np.abs(q_levels - 0.5)))
    finite = np.isfinite(y) & np.isfinite(q_mat).all(axis=1)
    if not finite.any():
        raise DataError("No finite forecast-observation pairs in chronos_backtest")
    yf, qf = y[finite], q_mat[finite]
    med, pf = qf[:, mid_i], pits[finite & np.isfinite(pits)]
    crps_val, crps_ref = (
        float(crps_fn(qf, yf, quantiles=list(q_levels))),
        float(crps_obs_fn(med, yf)),
    )
    err, ss_tot = med - yf, float(np.sum((yf - np.mean(yf)) ** 2))
    if pf.size > 0:
        ps, m = np.sort(pf), pf.size
        ks = float(
            max(
                float(np.max(np.abs(np.arange(1, m + 1) / m - ps))),
                float(np.max(np.abs(np.arange(0, m) / m - ps))),
            )
        )
        pit_mean, pit_std = float(np.mean(pf)), float(np.std(pf))
    else:
        ks = pit_mean = pit_std = float("nan")

    out: dict[str, Any] = {
        "n_obs": int(yf.size),
        "crps": crps_val,
        "crps_reference": crps_ref,
        "crps_skill": float(1.0 - crps_val / crps_ref) if crps_ref > 0.0 else float("nan"),
        "pinball_50": float(pinball_fn(med, yf, float(q_levels[mid_i]))),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "bias": float(np.mean(err)),
        "r2": float(1.0 - float(np.sum(err * err)) / ss_tot) if ss_tot > 0.0 else float("nan"),
        "pit_mean": pit_mean,
        "pit_std": pit_std,
        "pit_ks_stat": ks,
    }
    for iv in intervals:
        lo_lvl = 0.5 * (1.0 - iv)
        lo_v = np.array([float(np.interp(lo_lvl, q_levels, r)) for r in qf], dtype=float)
        hi_v = np.array([float(np.interp(1.0 - lo_lvl, q_levels, r)) for r in qf], dtype=float)
        out[f"coverage_{int(round(100.0 * iv))}"] = float(np.mean((yf >= lo_v) & (yf <= hi_v)))
    return out


def chronos_backtest(
    estimator: Any,
    df: pd.DataFrame,
    target: str,
    *,
    covariates: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    horizon: int | None = None,
    stride: int | None = None,
    quantiles: Sequence[float] | None = None,
    intervals: Sequence[float] = (0.5, 0.8, 0.9),
    calibrate: bool = False,
    calibration_frac: float = 0.5,
) -> dict[str, Any]:
    """Rolling multi-horizon probabilistic verification and conformal calibration closure."""
    from ..analysis.verification import crps_from_quantiles, crps_observed, pinball_loss

    if target not in df.columns:
        raise KeyError(f"target column absent from frame: {target!r}")
    if not (0.0 < float(calibration_frac) < 1.0):
        raise ValueError(f"calibration_frac must be in (0, 1), got {calibration_frac}")
    iv_tuple = tuple(sorted({float(iv) for iv in intervals}))
    if not iv_tuple or any(not (0.0 < iv < 1.0) for iv in iv_tuple):
        raise ValueError(f"intervals must be non-empty values in (0, 1), got {intervals!r}")

    base, existing_cal = _resolve_cal_and_base(estimator, None)
    base._check_index(df.index)
    h, step = (
        int(horizon or base.prediction_length),
        int(stride) if stride is not None else int(horizon or base.prediction_length),
    )
    if h < 1:
        raise ValueError(f"horizon must be >= 1, got {h}")
    if step < 1:
        raise ValueError(f"stride must be >= 1, got {step}")

    obs, cols, past_only_cols, active, raw_by_span = _rolling_forecast_spans(
        base, df, target, covariates, past_only_covariates, h, step, "backtest"
    )
    native_levels = np.asarray(base.quantile_levels, dtype=float)
    if quantiles is None:
        q_indices = list(range(len(native_levels)))
    else:
        q_indices = sorted({int(base._q_index(float(q))) for q in quantiles})
        if len(q_indices) < 2:
            raise ValueError("quantiles must map to at least 2 distinct quantile levels")
    q_levels = np.asarray([float(native_levels[i]) for i in q_indices], dtype=float)
    mid_local = int(np.argmin(np.abs(q_levels - 0.5)))

    def _score_subset(
        subset_spans: Sequence[tuple[int, int]], cal_obj: QuantileCalibration | None
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        pred_rows, q_rows, y_rows, pits, leads = [], [], [], [], []
        for anchor_idx, (s, e) in enumerate(subset_spans):
            blk = (
                cal_obj.rescale_block(raw_by_span[(s, e)], base._q_index)
                if cal_obj is not None
                else raw_by_span[(s, e)]
            )
            q_sub, anchor_ts = blk[q_indices], df.index[s]
            for offset in range(e - s):
                t_idx = s + offset
                y_val, qv_raw = float(obs[t_idx]), q_sub[:, offset]
                fin_q = bool(np.all(np.isfinite(qv_raw)))
                qv = (
                    _outward_monotone(qv_raw, q_levels)
                    if (cal_obj is not None and fin_q)
                    else np.asarray(qv_raw, dtype=float)
                )
                p = (
                    _empirical_pit(y_val, qv, q_levels)
                    if (np.isfinite(y_val) and fin_q)
                    else float("nan")
                )
                pred_rows.append(
                    {
                        "anchor_idx": anchor_idx,
                        "anchor": anchor_ts,
                        "date": df.index[t_idx],
                        "lead": offset + 1,
                        "observed": y_val,
                        "q10": float(np.interp(0.1, q_levels, qv)) if fin_q else float("nan"),
                        "q50": float(qv[mid_local]),
                        "q90": float(np.interp(0.9, q_levels, qv)) if fin_q else float("nan"),
                        "pit": p,
                    }
                )
                q_rows.append(qv)
                y_rows.append(y_val)
                pits.append(p)
                leads.append(offset + 1)
        preds_df = pd.DataFrame(
            pred_rows,
            columns=[
                "anchor_idx",
                "anchor",
                "date",
                "lead",
                "observed",
                "q10",
                "q50",
                "q90",
                "pit",
            ],
        )
        y_arr, q_mat, pit_arr, lead_arr = (
            np.asarray(y_rows, dtype=float),
            np.vstack(q_rows),
            np.asarray(pits, dtype=float),
            np.asarray(leads, dtype=int),
        )
        summary = _summary_from_rows(
            y_arr,
            q_mat,
            pit_arr,
            q_levels,
            iv_tuple,
            crps_from_quantiles,
            crps_observed,
            pinball_loss,
        )
        by_lead_df = pd.DataFrame(
            [
                {
                    "lead": int(ld),
                    **_summary_from_rows(
                        y_arr[lead_arr == ld],
                        q_mat[lead_arr == ld],
                        pit_arr[lead_arr == ld],
                        q_levels,
                        iv_tuple,
                        crps_from_quantiles,
                        crps_observed,
                        pinball_loss,
                    ),
                }
                for ld in sorted(set(leads))
            ]
        )
        return (
            preds_df,
            by_lead_df[["lead", *(c for c in by_lead_df.columns if c != "lead")]],
            summary,
        )

    preds_df, by_lead_df, summary = _score_subset(active, existing_cal)
    fitted_cal, cal_summary, holdout_raw_summary = existing_cal, None, None

    if calibrate:
        if len(active) < 2:
            raise ValueError("calibrate=True requires at least 2 active backtest blocks")
        n_cal = max(1, min(len(active) - 1, int(round(len(active) * float(calibration_frac)))))
        cached_blocks = {
            (pd.Timestamp(df.index[s]), e - s): raw_by_span[(s, e)] for s, e in active[:n_cal]
        }

        class _CachedQuantileEstimator:
            def __init__(self) -> None:
                self.prediction_length, self.context_length = h, int(base.context_length)

            def predict_quantiles(
                self,
                frame: pd.DataFrame,
                tgt: str,
                anchor: pd.Timestamp | str,
                horizon: int | None = None,
                quantiles: Sequence[float] = (0.1, 0.5, 0.9),
                covariates: Sequence[str] | None = None,
            ) -> pd.DataFrame:
                ts, hor = pd.Timestamp(anchor), int(horizon or h)
                blk = cached_blocks.get((ts, hor))
                if blk is not None:
                    return pd.DataFrame(
                        {f"q{q}": blk[base._q_index(float(q))] for q in quantiles},
                        index=frame.loc[frame.index >= ts].iloc[:hor].index,
                    )
                return base.predict_quantiles(
                    frame,
                    tgt,
                    ts,
                    horizon=hor,
                    quantiles=quantiles,
                    covariates=covariates,
                    past_only_covariates=past_only_cols or None,
                )

        cand: set[float] = {0.5, 0.05, 0.95}
        for q_raw in [*q_levels.tolist(), *(0.5 + 0.5 * iv for iv in iv_tuple)]:
            qf = float(f"{float(q_raw):.6g}")
            if abs(float(native_levels[base._q_index(qf)]) - 0.5) > 1e-6:
                cand.update({qf, float(f"{1.0 - qf:.6g}")})
        fitted_cal = calibrate_quantiles(
            _CachedQuantileEstimator(),
            df,
            target,
            df.index[active[n_cal][0]],
            quantiles=sorted(q for q in cand if 0.0 < q < 1.0),
            n_blocks=n_cal,
            covariates=cols,
        ).calibration
        _, _, holdout_raw_summary = _score_subset(active[n_cal:], None)
        _, _, cal_summary = _score_subset(active[n_cal:], fitted_cal)

    return {
        "predictions": preds_df,
        "by_lead": by_lead_df,
        "summary": summary,
        "calibration": fitted_cal,
        "calibrated_summary": cal_summary,
        "holdout_uncalibrated_summary": holdout_raw_summary,
    }


class CovariateSensitivityCallback:
    """Trainer callback monitoring meteorological sensitivity during Chronos fine-tuning."""

    def __init__(
        self,
        df: pd.DataFrame,
        target: str,
        anchor: pd.Timestamp | str,
        *,
        horizon: int | None = None,
        met_features: Sequence[str] | None = None,
        context_length: int = 2048,
        prediction_length: int = 168,
        use_calendar: bool = True,
        past_only_covariates: Sequence[str] | None = None,
        eval_steps: int = 50,
        min_pct_shift: float = 1.0,
        patience: int = 1,
        stop_on_collapse: bool = False,
        random_state: int = 0,
    ) -> None:
        if int(eval_steps) < 1:
            raise ValueError(f"eval_steps must be >= 1, got {eval_steps}")
        if float(min_pct_shift) < 0.0:
            raise ValueError(f"min_pct_shift must be >= 0, got {min_pct_shift}")
        if int(patience) < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if target not in df.columns:
            raise KeyError(f"target column absent from frame: {target!r}")
        self.df, self.target, self.anchor = df, target, pd.Timestamp(anchor)
        self.horizon, self.context_length, self.prediction_length = (
            int(horizon or prediction_length),
            int(context_length),
            int(prediction_length),
        )
        self.met_features = list(met_features) if met_features is not None else None
        self.use_calendar, self.past_only_covariates = (
            bool(use_calendar),
            list(past_only_covariates) if past_only_covariates is not None else None,
        )
        (
            self.eval_steps,
            self.min_pct_shift,
            self.patience,
            self.stop_on_collapse,
            self.random_state,
        ) = (
            int(eval_steps),
            float(min_pct_shift),
            int(patience),
            bool(stop_on_collapse),
            int(random_state),
        )
        self.history: list[dict[str, float]] = []
        self._below_count = 0

    def _evaluate_model(self, model: Any, step: int) -> dict[str, float]:
        probe = ChronosEstimator(
            context_length=self.context_length,
            prediction_length=self.prediction_length,
            met_covariates=self.met_features,
            use_calendar=self.use_calendar,
            device="cpu",
            past_only_covariates=self.past_only_covariates,
        )
        was_training = (
            bool(getattr(model, "training", False)) if not hasattr(model, "predict") else False
        )
        try:
            if hasattr(model, "predict"):
                probe._pipeline = model
                if hasattr(model, "quantiles"):
                    probe._quantiles = np.asarray(model.quantiles, dtype=float)
            else:
                from chronos.chronos2 import Chronos2Pipeline

                if hasattr(model, "eval"):
                    model.eval()
                probe._pipeline = Chronos2Pipeline(model=model)
                probe._quantiles = np.asarray(probe._pipeline.quantiles, dtype=float)
            shift = probe.covariate_sensitivity(
                self.df,
                self.target,
                self.anchor,
                horizon=self.horizon,
                met_features=self.met_features,
                random_state=self.random_state,
            )
        finally:
            if was_training and hasattr(model, "train"):
                model.train()
        entry: dict[str, float] = {"step": float(step), **{k: float(v) for k, v in shift.items()}}
        self.history.append(entry)
        return entry

    def on_step_end(
        self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any
    ) -> Any:
        step = int(getattr(state, "global_step", 0))
        if step <= 0 or step % self.eval_steps != 0 or model is None:
            return control
        pct = self._evaluate_model(model, step)["pct_of_prediction"]
        if pct < self.min_pct_shift:
            self._below_count += 1
            log.warning(
                "Chronos fine-tuning step %d: covariate sensitivity dropped to %.2f%% (threshold %.2f%%; streak %d/%d).",
                step,
                pct,
                self.min_pct_shift,
                self._below_count,
                self.patience,
            )
            if self.stop_on_collapse and self._below_count >= self.patience:
                control.should_training_stop = True
        else:
            self._below_count = 0
        return control

    def _noop(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    on_init_end = on_train_begin = on_train_end = on_epoch_begin = on_epoch_end = _noop
    on_step_begin = on_pre_optimizer_step = on_optimizer_step = on_substep_end = _noop
    on_evaluate = on_predict = on_save = on_log = on_prediction_step = on_push_begin = _noop
