# src/normet/analysis/events.py
"""Event / anomaly detection and hindsight episode counterfactuals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.engine import engine_operation, resolve_engine
from ..utils._lazy import require
from ..utils.logging import get_logger

log = get_logger(__name__)

__all__ = [
    "detect_events",
    "anomaly_scores",
    "HindsightEpisodeResult",
    "hindsight_episode_counterfactual",
]


def _to_series(series: pd.Series | pd.DataFrame, value_col: str | None) -> pd.Series:
    if isinstance(series, pd.DataFrame):
        if value_col is None:
            raise ValueError("`value_col` is required when passing a DataFrame.")
        if value_col not in series.columns:
            raise ValueError(f"Column '{value_col}' not in DataFrame.")
        s = series[value_col]
    else:
        s = series
    if not isinstance(s.index, pd.DatetimeIndex):
        s = s.copy()
        s.index = pd.to_datetime(s.index)
    return s


def _intervals_from_mask(
    idx: pd.DatetimeIndex, mask: np.ndarray, scores: np.ndarray
) -> pd.DataFrame:
    """Collapse a boolean mask into consecutive (start, end, score) intervals."""
    cols = ["start", "end", "n", "max_score", "mean_score"]
    if not mask.any():
        return pd.DataFrame(columns=cols)
    diff = np.diff(np.concatenate(([False], np.asarray(mask, dtype=bool), [False])).astype(np.int8))
    starts, ends = np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)
    rows = [
        {
            "start": idx[int(s)],
            "end": idx[int(e) - 1],
            "n": int(e - s),
            "max_score": float(np.nanmax(scores[s:e])),
            "mean_score": float(np.nanmean(scores[s:e])),
        }
        for s, e in zip(starts, ends, strict=True)
    ]
    return (
        pd.DataFrame(rows, columns=cols)
        .sort_values("max_score", ascending=False)
        .reset_index(drop=True)
    )


def _prepare_chronos_frame(series: pd.Series | pd.DataFrame, value_col: str | None) -> pd.DataFrame:
    if not isinstance(series, pd.DataFrame) or value_col is None:
        raise ValueError(
            "method='chronos' requires a DataFrame `series` and `value_col` target column."
        )
    work = series.copy()
    if not isinstance(work.index, pd.DatetimeIndex):
        if "date" in work.columns:
            work = work.set_index("date")
        work.index = pd.to_datetime(work.index)
    return work.sort_index()


def _validate_direction(direction: str) -> str:
    if direction not in ("both", "high", "low"):
        raise ValueError(f"`direction` must be 'both', 'high', or 'low', got {direction!r}.")
    return direction


def _directional_score(signed: pd.Series, direction: str) -> pd.Series:
    if direction == "high":
        return signed.clip(lower=0.0)
    if direction == "low":
        return (-signed).clip(lower=0.0)
    return signed.abs()


def anomaly_scores(
    series: pd.Series | pd.DataFrame,
    *,
    value_col: str | None = None,
    method: str = "iqr",
    stl_period: int | None = None,
    seed: int = 7_654_321,
    estimator: Any | None = None,
    covariates: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    calibration: Any | None = None,
    adaptive: bool = False,
    direction: str = "both",
) -> pd.Series:
    """Compute a per-timestamp anomaly score (larger = more anomalous)."""
    _validate_direction(direction)
    if method == "chronos":
        work = _prepare_chronos_frame(series, value_col)
        assert value_col is not None
        engine = resolve_engine("chronos")
        chronos_anomaly_scores = engine_operation(engine, "anomaly_scores")

        est = estimator if estimator is not None else engine_operation(engine, "estimator")()
        scores_df = chronos_anomaly_scores(
            est,
            work,
            value_col,
            covariates=covariates,
            past_only_covariates=past_only_covariates,
            calibration=calibration,
            adaptive=adaptive,
        )
        score = scores_df["surprise"].rename("score")
        if direction != "both":
            pit = scores_df["pit"]
            side = pit > 0.5 if direction == "high" else pit < 0.5
            score = score.where(side, 0.0).where(pit.notna() & score.notna())
        return score

    s = _to_series(series, value_col).astype(float)
    na_mask = s.isna()
    if method == "iqr":
        if bool(na_mask.all()):
            return pd.Series(np.nan, index=s.index, name="score")
        med, q1, q3 = float(s.median()), float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        if not np.isfinite(iqr) or iqr <= 0:
            out = pd.Series(0.0, index=s.index, name="score")
            out.loc[na_mask] = np.nan
            return out
        return _directional_score((s - med) / iqr, direction).rename("score")

    if method == "isolation":
        sk = require("sklearn.ensemble", hint="pip install scikit-learn")
        if len(s) == 0:
            return pd.Series(dtype=float, index=s.index, name="score")
        if bool(na_mask.all()):
            return pd.Series(np.nan, index=s.index, name="score")
        s_interp = (
            s.interpolate(method="time")
            if isinstance(s.index, pd.DatetimeIndex)
            else s.interpolate()
        )
        s_fill = s_interp.bfill().ffill().fillna(0.0)
        feats = pd.DataFrame(
            {"x": s_fill, **{f"lag_{lag}": s_fill.shift(lag) for lag in (1, 2, 3, 6, 12)}}
        )
        feats = feats.bfill().ffill().fillna(0.0)
        iso = sk.IsolationForest(contamination="auto", random_state=int(seed)).fit(feats.values)
        raw = -iso.decision_function(feats.values)
        obs_mask = ~na_mask.to_numpy(dtype=bool)
        raw_obs = raw[obs_mask]
        med = float(np.median(raw_obs))
        iqr = float(np.quantile(raw_obs, 0.75) - np.quantile(raw_obs, 0.25))
        z_arr = np.zeros(len(s), dtype=float) if iqr <= 1e-12 else (raw - med) / iqr
        if direction != "both":
            s_med = float(s.median())
            s_vals = s.to_numpy(dtype=float)
            feat_dev = feats.values - s_med
            if direction == "high":
                pos_cur = s_vals - s_med
                max_neg_lag = np.max(np.maximum(-feat_dev, 0.0), axis=1)
                wrong_side = (pos_cur <= 0.0) | (pos_cur < max_neg_lag)
            else:
                neg_cur = s_med - s_vals
                max_pos_lag = np.max(np.maximum(feat_dev, 0.0), axis=1)
                wrong_side = (neg_cur <= 0.0) | (neg_cur < max_pos_lag)
            z_arr = np.where(wrong_side, 0.0, z_arr)
        z_arr = np.where(obs_mask, z_arr, np.nan)
        return pd.Series(z_arr, index=s.index, name="score")

    if method == "stl_residual":
        sm = require("statsmodels.tsa.seasonal", hint="pip install statsmodels")
        if bool(na_mask.all()):
            return pd.Series(np.nan, index=s.index, name="score")
        if stl_period is None:
            freq = pd.infer_freq(pd.DatetimeIndex(s.index))
            stl_period = {"H": 24, "h": 24, "D": 7, "W": 52, "M": 12}.get(freq or "", 12)
        s_interp = (
            s.interpolate(method="time")
            if isinstance(s.index, pd.DatetimeIndex)
            else s.interpolate()
        )
        resid = sm.STL(s_interp.ffill().bfill(), period=int(stl_period), robust=True).fit().resid
        resid_obs = resid.loc[~na_mask]
        med = float(resid_obs.median())
        iqr = max(float(resid_obs.quantile(0.75) - resid_obs.quantile(0.25)), 1e-12)
        out = _directional_score((resid - med) / iqr, direction).rename("score")
        out.loc[na_mask] = np.nan
        return out

    raise ValueError(f"Unknown method: {method}")


def detect_events(
    series: pd.Series | pd.DataFrame,
    *,
    value_col: str | None = None,
    method: str = "iqr",
    k: float = 3.0,
    min_length: int = 1,
    stl_period: int | None = None,
    seed: int = 7_654_321,
    estimator: Any | None = None,
    covariates: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    calibration: Any | None = None,
    adaptive: bool = False,
    alpha: float = 0.05,
    direction: str = "both",
) -> pd.DataFrame:
    """Identify consecutive anomalous time intervals ranked by ``max_score``."""
    _validate_direction(direction)
    if method == "chronos":
        work = _prepare_chronos_frame(series, value_col)
        assert value_col is not None
        engine = resolve_engine("chronos")
        detect_chronos_events = engine_operation(engine, "detect_events")

        est = estimator if estimator is not None else engine_operation(engine, "estimator")()
        return detect_chronos_events(
            est,
            work,
            value_col,
            alpha=alpha,
            min_length=min_length,
            direction=direction,
            covariates=covariates,
            past_only_covariates=past_only_covariates,
            calibration=calibration,
            adaptive=adaptive,
        )

    score = anomaly_scores(
        series,
        value_col=value_col,
        method=method,
        stl_period=stl_period,
        seed=seed,
        direction=direction,
    )
    arr = score.to_numpy(dtype=float)
    events = _intervals_from_mask(
        pd.DatetimeIndex(score.index), (arr > float(k)) & np.isfinite(arr), arr
    )
    return events if events.empty else events[events["n"] >= int(min_length)].reset_index(drop=True)


@dataclass
class HindsightEpisodeResult:
    """Counterfactual trajectory and attribution for an observed episode window."""

    episode_start: pd.Timestamp
    episode_end: pd.Timestamp
    n_steps: int
    actual_mean: float
    counterfactual_mean: float
    attribution_abs: float
    attribution_pct: float
    trajectory: pd.DataFrame
    summary_metrics: dict[str, Any] = field(default_factory=dict)


def hindsight_episode_counterfactual(
    df_norm: pd.DataFrame,
    episode_start: str | pd.Timestamp,
    episode_end: str | pd.Timestamp,
    *,
    observed_col: str = "observed",
    normalised_col: str = "normalised",
    factual_col: str = "factual",
    coordinate: str = "auto",
    sampling_interval: str | pd.Timedelta | None = None,
    alternative_residual: str | float | np.ndarray | pd.Series = "zero",
) -> HindsightEpisodeResult:
    """Construct a hindsight counterfactual trajectory for a specific episode window.

    Residual lag one requires a positive elapsed sampling_interval (e.g. "1h").
    By default infer the unique most frequent positive gap within the episode.
    Tied gap frequencies give an undefined autocorrelation.
    """
    if coordinate not in ("auto", "raw", "log1p"):
        raise ValueError(f"`coordinate` must be 'auto', 'raw', or 'log1p', got {coordinate!r}.")

    work = df_norm.copy()
    if not isinstance(work.index, pd.DatetimeIndex):
        if "date" not in work.columns:
            raise ValueError("`df_norm` must have a DatetimeIndex or a 'date' column.")
        work = work.set_index(pd.to_datetime(work["date"]))
    work = work.sort_index()
    idx = pd.DatetimeIndex(work.index)

    if observed_col not in work.columns:
        raise KeyError(f"Column {observed_col!r} not found in `df_norm`.")
    has_factual = factual_col in work.columns
    if has_factual:
        base_col = factual_col
    elif normalised_col in work.columns:
        base_col = normalised_col
    else:
        raise KeyError(f"Neither {factual_col!r} nor {normalised_col!r} found in `df_norm`.")

    def _align_ts(val: str | pd.Timestamp) -> pd.Timestamp:
        ts = pd.Timestamp(val)
        if idx.tz is None:
            return ts.tz_localize(None) if ts.tzinfo is not None else ts
        return ts.tz_localize(idx.tz) if ts.tzinfo is None else ts.tz_convert(idx.tz)

    ep_s, ep_e = _align_ts(episode_start), _align_ts(episode_end)
    if ep_e < ep_s:
        raise ValueError(f"`episode_end` ({ep_e}) precedes `episode_start` ({ep_s}).")
    ep_mask = np.asarray((idx >= ep_s) & (idx <= ep_e), dtype=bool)
    n_ep = int(ep_mask.sum())
    if n_ep == 0:
        raise ValueError("No timestamps fall inside the requested episode window.")

    obs_full = pd.to_numeric(work[observed_col], errors="coerce").to_numpy(dtype=float)
    base_full = pd.to_numeric(work[base_col], errors="coerce").to_numpy(dtype=float)
    fin_full = np.isfinite(obs_full) & np.isfinite(base_full)

    pre_mask = np.asarray(idx < ep_s, dtype=bool) & fin_full
    if coordinate == "auto":
        uses_pre = isinstance(alternative_residual, str) and alternative_residual in (
            "pre_mean",
            "pre_median",
        )
        scope_mask = ((ep_mask | pre_mask) if uses_pre else ep_mask) & fin_full
        non_neg = bool(np.all(obs_full[scope_mask] >= -1e-9)) and bool(
            np.all(base_full[scope_mask] >= -1e-9)
        )
        coord_eff = "log1p" if (non_neg and np.any(scope_mask)) else "raw"
    else:
        coord_eff = coordinate

    r_coord = (
        np.log1p(np.maximum(obs_full, 0.0)) - np.log1p(np.maximum(base_full, 0.0))
        if coord_eff == "log1p"
        else obs_full - base_full
    )
    if isinstance(alternative_residual, str):
        if alternative_residual == "zero":
            r_alt = np.zeros(n_ep, dtype=float)
        elif alternative_residual in ("pre_mean", "pre_median"):
            agg = np.nanmean if alternative_residual == "pre_mean" else np.nanmedian
            r_alt = np.full(
                n_ep, float(agg(r_coord[pre_mask])) if np.any(pre_mask) else 0.0, dtype=float
            )
        else:
            raise ValueError(
                "`alternative_residual` string must be 'zero', 'pre_mean', or 'pre_median', "
                f"got {alternative_residual!r}."
            )
    elif isinstance(alternative_residual, pd.Series):
        r_alt = pd.to_numeric(alternative_residual.reindex(idx[ep_mask]), errors="coerce").to_numpy(
            dtype=float
        )
    elif np.ndim(alternative_residual) == 0:
        r_alt = np.full(n_ep, float(alternative_residual), dtype=float)
    else:
        arr_alt = np.asarray(alternative_residual, dtype=float).reshape(-1)
        if len(arr_alt) != n_ep:
            raise ValueError(
                f"Length of `alternative_residual` ({len(arr_alt)}) does not match episode length ({n_ep})."
            )
        r_alt = arr_alt

    obs_ep, base_ep = obs_full[ep_mask], base_full[ep_mask]
    cf_ep = (
        np.maximum(np.expm1(np.log1p(np.maximum(base_ep, 0.0)) + r_alt), 0.0)
        if coord_eff == "log1p"
        else base_ep + r_alt
    )
    diff_ep = obs_ep - cf_ep
    traj = pd.DataFrame(
        {
            "actual": obs_ep,
            "counterfactual": cf_ep,
            "baseline": base_ep,
            "difference": diff_ep,
            "disturbance_raw": obs_ep - base_ep,
        },
        index=idx[ep_mask],
    )

    valid_ep = np.isfinite(obs_ep) & np.isfinite(cf_ep)
    has_v = bool(np.any(valid_ep))
    actual_mean = float(np.mean(obs_ep[valid_ep])) if has_v else float("nan")
    cf_mean = float(np.mean(cf_ep[valid_ep])) if has_v else float("nan")
    attr_abs = float(np.mean(diff_ep[valid_ep])) if has_v else float("nan")
    attr_tot = float(np.sum(diff_ep[valid_ep])) if has_v else float("nan")
    attr_pct = (
        float(100.0 * attr_abs / max(abs(cf_mean), 1e-12))
        if np.isfinite(attr_abs) and np.isfinite(cf_mean)
        else float("nan")
    )
    r_ep_grid = np.where(fin_full[ep_mask], r_coord[ep_mask], np.nan)
    gaps = pd.Series(idx[ep_mask]).diff().dropna()
    modes = gaps[gaps > pd.Timedelta(0)].mode()
    step = (
        pd.Timedelta(sampling_interval)
        if sampling_interval is not None
        else (modes.iloc[0] if len(modes) == 1 else pd.NaT)
    )
    if sampling_interval is not None and (pd.isna(step) or step <= pd.Timedelta(0)):
        raise ValueError("sampling_interval must be positive")
    ep_ac1 = float("nan")
    if len(r_ep_grid) >= 2:
        r_prev, r_next = r_ep_grid[:-1], r_ep_grid[1:]
        adj_ok = np.isfinite(r_prev) & np.isfinite(r_next) & (gaps == step).to_numpy()
        if (
            int(adj_ok.sum()) >= 3
            and float(np.std(r_prev[adj_ok])) > 1e-12
            and float(np.std(r_next[adj_ok])) > 1e-12
        ):
            ep_ac1 = float(np.corrcoef(r_prev[adj_ok], r_next[adj_ok])[0, 1])

    summary: dict[str, Any] = {
        "coordinate": coord_eff,
        "baseline_col": base_col,
        "has_factual": has_factual,
        "alternative_residual": alternative_residual
        if isinstance(alternative_residual, str)
        else "custom",
        "n_steps": n_ep,
        "actual_mean": actual_mean,
        "counterfactual_mean": cf_mean,
        "attribution_abs": attr_abs,
        "attribution_total": attr_tot,
        "attribution_pct": attr_pct,
        "episode_residual_autocorr": ep_ac1,
    }
    return HindsightEpisodeResult(
        episode_start=idx[ep_mask][0],
        episode_end=idx[ep_mask][-1],
        n_steps=n_ep,
        actual_mean=actual_mean,
        counterfactual_mean=cf_mean,
        attribution_abs=attr_abs,
        attribution_pct=attr_pct,
        trajectory=traj,
        summary_metrics=summary,
    )
