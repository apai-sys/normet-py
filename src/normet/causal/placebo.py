# src/normet/causal/placebo.py
"""Placebo tests for synthetic-control results: :func:`placebo_in_space` and :func:`placebo_in_time`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..utils._config import resolve_workers
from ..utils._time import to_datetime_coerced
from ..utils.logging import get_logger
from ._common import (
    _coerce_post_agg,
    _format_cutoff_timestamp,
    _parallel_map,
    _permutation_pvalue,
)
from .run_scm import run_scm

log = get_logger(__name__)

__all__ = ["placebo_in_space", "placebo_in_time"]

_SPACE_BAND_COLS = ["p10", "p90", "p2_5", "p97_5", "mean", "std", "band_low_1sd", "band_high_1sd"]


def _eff_cores(n_cores: int | None) -> int:
    """Resolve effective worker count (>=1)."""
    return resolve_workers(n_cores)


def _resolve_chronos_scm_kwargs(
    scm_backend: str, kwargs: Mapping[str, Any]
) -> tuple[bool, dict[str, Any]]:
    """Prepare shared-estimator kwargs so Chronos SCM batches load weights once."""
    if str(scm_backend or "ascm").lower() != "chronos":
        return False, dict(kwargs)
    from ..foundation import ChronosEstimator

    kw = dict(kwargs)
    est = kw.pop("estimator", None)
    mc = dict(kw.pop("model_config", None) or {})
    model_path = mc.pop("model_path", kw.pop("model_path", None))
    for k in ("device", "context_length", "prediction_length"):
        val = kw.pop(k, None)
        if val is not None and k not in mc:
            mc[k] = val
    if est is None:
        est = (
            ChronosEstimator.load(model_path, device=mc.get("device"))
            if model_path is not None
            else ChronosEstimator(**mc)
        )
    if getattr(est, "_pipeline", None) is None:
        est._load_pipeline()
    kw["estimator"] = est
    return True, kw


def placebo_in_space(
    df: pd.DataFrame,
    *,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    treated_unit: str,
    cutoff_date: str,
    donors: list[str] | None = None,
    scm_backend: str = "ascm",
    post_agg: str = "mean",
    max_pre_mspe_ratio: float | None = None,
    n_cores: int | None = None,
    **kwargs: Any,
) -> dict:
    """Abadie placebo-in-space permutation test with optional ``max_pre_mspe_ratio`` screening.

    When the backend emits held-out pre-period residuals (``effect_holdout``, e.g.
    ``scm_backend="mcnnm"`` with ``pre_holdout=True``), those donor series are
    returned separately under ``placebo_holdout`` (keeping each ``placebos[u]``
    entry single-column) and used symmetrically for ``max_pre_mspe_ratio``
    screening and downstream :func:`rmspe_ratio_test`.
    """
    if max_pre_mspe_ratio is not None and float(max_pre_mspe_ratio) <= 0.0:
        raise ValueError(f"max_pre_mspe_ratio must be positive, got {max_pre_mspe_ratio}")
    cutoff_ts = pd.to_datetime(cutoff_date)
    cutoff_str = _format_cutoff_timestamp(cutoff_ts)
    post_agg = _coerce_post_agg(post_agg, log)
    log.info(
        "Placebo-in-space: scm_backend=%s | treated=%s | cutoff=%s",
        scm_backend,
        treated_unit,
        cutoff_date,
    )

    is_chronos, run_kw = _resolve_chronos_scm_kwargs(scm_backend, kwargs)
    df_true = run_scm(
        df=df,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        treated_unit=treated_unit,
        cutoff_date=cutoff_str,
        donors=donors,
        scm_backend=scm_backend,
        **run_kw,
    )

    def _empty_result(dropped: list[str], ratios: dict[str, float]) -> dict[str, Any]:
        res: dict[str, Any] = {
            "treated": df_true,
            "placebos": {},
            "p_value": float("nan"),
            "ref_band": pd.DataFrame(index=df_true.index, columns=_SPACE_BAND_COLS),
        }
        if max_pre_mspe_ratio is not None:
            res["dropped_placebos"] = dropped
            res["pre_mspe_ratios"] = pd.Series(ratios, dtype=float, name="pre_mspe_ratio")
        return res

    all_units = sorted(pd.unique(df[unit_col]))
    donor_pool = (
        [u for u in all_units if u != treated_unit]
        if donors is None
        else [u for u in sorted(set(donors)) if u in all_units and u != treated_unit]
    )
    if not donor_pool:
        log.warning("No donor units available for placebo-in-space.")
        return _empty_result([], {})

    def _one_donor_placebo(u: str) -> tuple[str, pd.DataFrame, pd.Series | None] | None:
        try:
            syn_u = run_scm(
                df=df,
                date_col=date_col,
                unit_col=unit_col,
                outcome_col=outcome_col,
                treated_unit=u,
                cutoff_date=cutoff_str,
                donors=[d for d in donor_pool if d != u],
                scm_backend=scm_backend,
                **run_kw,
            )
            held_u = (
                syn_u["effect_holdout"].rename(u) if "effect_holdout" in syn_u.columns else None
            )
            return u, syn_u[["effect"]].rename(columns={"effect": u}), held_u
        except Exception as e:
            log.warning("Placebo failed for unit %s: %s", u, e)
            return None

    results = _parallel_map(_one_donor_placebo, donor_pool, n_cores, serial=is_chronos)
    placebo_effects: dict[str, pd.DataFrame] = {}
    placebo_holdouts: dict[str, pd.Series] = {}
    for r in results:
        if r is None:
            continue
        u, eff, held_u = r
        placebo_effects[u] = eff
        if held_u is not None:
            placebo_holdouts[u] = held_u

    dropped_placebos: list[str] = []
    pre_mspe_ratios: dict[str, float] = {}
    if max_pre_mspe_ratio is not None and placebo_effects:
        pre_mask = df_true.index.to_series() < cutoff_ts
        use_holdout_mspe = False
        tr_pre = df_true.loc[pre_mask, "effect"].to_numpy(dtype=float)
        if "effect_holdout" in df_true.columns and len(placebo_holdouts) == len(placebo_effects):
            tr_ho = df_true.loc[pre_mask, "effect_holdout"].to_numpy(dtype=float)
            tr_ho = tr_ho[np.isfinite(tr_ho)]
            any_plc_ho = any(
                np.isfinite(
                    placebo_holdouts[u].reindex(df_true.index).loc[pre_mask].to_numpy(dtype=float)
                ).any()
                for u in placebo_effects
            )
            if tr_ho.size > 0 and any_plc_ho:
                tr_pre = tr_ho
                use_holdout_mspe = True
        tr_pre = tr_pre[np.isfinite(tr_pre)]
        treated_mspe = float(np.mean(tr_pre**2)) if tr_pre.size else float("nan")
        if np.isfinite(treated_mspe):
            kept: dict[str, pd.DataFrame] = {}
            thr = float(max_pre_mspe_ratio)
            for u, eff_df in placebo_effects.items():
                if use_holdout_mspe:
                    u_pre = (
                        placebo_holdouts[u]
                        .reindex(df_true.index)
                        .loc[pre_mask]
                        .to_numpy(dtype=float)
                    )
                else:
                    u_pre = eff_df.reindex(df_true.index).loc[pre_mask, u].to_numpy(dtype=float)
                u_pre = u_pre[np.isfinite(u_pre)]
                u_mspe = float(np.mean(u_pre**2)) if u_pre.size else float("nan")
                if not np.isfinite(u_mspe):
                    ratio = float("nan")
                elif treated_mspe > 0.0:
                    ratio = u_mspe / treated_mspe
                else:
                    ratio = 0.0 if u_mspe == 0.0 else float("inf")
                pre_mspe_ratios[u] = ratio
                if np.isfinite(ratio) and ratio <= thr:
                    kept[u] = eff_df
                else:
                    dropped_placebos.append(u)
            if dropped_placebos:
                log.info(
                    "placebo_in_space: dropped %d/%d donor(s) exceeding max_pre_mspe_ratio=%.3g: %s",
                    len(dropped_placebos),
                    len(placebo_effects),
                    thr,
                    dropped_placebos,
                )
            placebo_effects = kept
            if placebo_holdouts:
                placebo_holdouts = {u: placebo_holdouts[u] for u in kept if u in placebo_holdouts}
        else:
            log.warning(
                "placebo_in_space: treated pre-period MSPE unavailable; skipping max_pre_mspe_ratio screen."
            )
            pre_mspe_ratios = {u: float("nan") for u in placebo_effects}

    if not placebo_effects:
        log.warning("All placebo runs failed or were screened out.")
        return _empty_result(dropped_placebos, pre_mspe_ratios)

    placebo_mat = pd.concat(placebo_effects.values(), axis=1).reindex(df_true.index)
    ref_band = pd.DataFrame(
        {
            "p10": placebo_mat.quantile(0.10, axis=1),
            "p90": placebo_mat.quantile(0.90, axis=1),
            "p2_5": placebo_mat.quantile(0.025, axis=1),
            "p97_5": placebo_mat.quantile(0.975, axis=1),
            "mean": placebo_mat.mean(axis=1),
            "std": placebo_mat.std(axis=1, ddof=1),
        },
        index=placebo_mat.index,
    )
    ref_band["band_low_1sd"] = ref_band["mean"] - ref_band["std"]
    ref_band["band_high_1sd"] = ref_band["mean"] + ref_band["std"]

    post_mask = df_true.index.to_series() >= cutoff_ts
    if not post_mask.any():
        p_value = float("nan")
    else:
        obs_stat = float(
            df_true["effect"][post_mask].sum()
            if post_agg == "sum"
            else df_true["effect"][post_mask].mean()
        )
        plc_stats = (
            placebo_mat[post_mask].sum(axis=0, skipna=True)
            if post_agg == "sum"
            else placebo_mat[post_mask].mean(axis=0, skipna=True)
        )
        p_value = _permutation_pvalue(obs_stat, plc_stats.to_numpy(dtype=float))

    res_out: dict[str, Any] = {
        "treated": df_true,
        "placebos": placebo_effects,
        "p_value": p_value,
        "ref_band": ref_band,
    }
    if (
        "effect_holdout" in df_true.columns
        and placebo_holdouts
        and len(placebo_holdouts) == len(placebo_effects)
    ):
        res_out["placebo_holdout"] = placebo_holdouts
    if max_pre_mspe_ratio is not None:
        res_out["dropped_placebos"] = dropped_placebos
        res_out["pre_mspe_ratios"] = pd.Series(pre_mspe_ratios, name="pre_mspe_ratio")
    return res_out


def placebo_in_time(
    df: pd.DataFrame,
    *,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    treated_unit: str,
    cutoff_date: str,
    donors: list[str] | None = None,
    scm_backend: str = "ascm",
    post_agg: str = "mean",
    min_pre_period: int = 30,
    placebo_every: int = 7,
    n_cores: int | None = None,
    **kwargs: Any,
) -> dict:
    """Placebo-in-time analysis truncating fake cutoffs strictly to pre-intervention data."""
    d = df.copy()
    d[date_col] = to_datetime_coerced(d[date_col])
    if d[date_col].isna().any():
        raise ValueError("Some rows have invalid dates after coercion.")
    cutoff_dt = pd.to_datetime(cutoff_date)
    if treated_unit not in pd.unique(d[unit_col]):
        raise ValueError(f"Treated unit '{treated_unit}' not found in data.")

    post_agg = _coerce_post_agg(post_agg, log)
    all_units = sorted(pd.unique(d[unit_col]))
    donors = (
        [u for u in all_units if u != treated_unit]
        if donors is None
        else [u for u in sorted(set(donors)) if u in all_units and u != treated_unit]
    )
    if not donors:
        raise ValueError("No valid donors after excluding the treated unit.")

    is_chronos, run_kw = _resolve_chronos_scm_kwargs(scm_backend, kwargs)
    df_true = run_scm(
        df=d,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        treated_unit=treated_unit,
        cutoff_date=_format_cutoff_timestamp(cutoff_dt),
        donors=donors,
        scm_backend=scm_backend,
        **run_kw,
    )
    df_true.attrs["cutoff_date"] = _format_cutoff_timestamp(cutoff_dt)
    dates_all = df_true.index.sort_values()
    post_len = len(dates_all[(dates_all >= cutoff_dt).tolist()])
    if post_len == 0:
        raise ValueError("No post-period observations at/after the true cutoff date.")

    treated_dates = d.loc[d[unit_col] == treated_unit, date_col].sort_values().unique()
    placebo_candidates = []
    for i in range(min_pre_period, len(treated_dates) - post_len):
        pc = pd.to_datetime(treated_dates[i])
        if pc >= cutoff_dt:
            break
        if pd.to_datetime(treated_dates[i + post_len - 1]) < cutoff_dt:
            placebo_candidates.append(pc)
    if placebo_every > 1 and placebo_candidates:
        placebo_candidates = placebo_candidates[::placebo_every]

    empty_time = {
        "treated": df_true,
        "placebos": {},
        "p_value": float("nan"),
        "ref_band_event_time": None,
        "placebo_stats": pd.Series(dtype=float),
    }
    if not placebo_candidates:
        log.warning("No valid placebo cutoffs found before the true cutoff.")
        return empty_time

    d_pre = d.loc[d[date_col] < cutoff_dt].copy()
    treated_dates_ts = pd.to_datetime(treated_dates.tolist())
    plc_run_kw = {k: v for k, v in run_kw.items() if k != "pre_holdout"}

    def _one_placebo(pc_date: pd.Timestamp) -> tuple[pd.Timestamp, pd.DataFrame, float] | None:
        try:
            syn_pc = run_scm(
                df=d_pre,
                date_col=date_col,
                unit_col=unit_col,
                outcome_col=outcome_col,
                treated_unit=treated_unit,
                cutoff_date=_format_cutoff_timestamp(pc_date),
                donors=donors,
                scm_backend=scm_backend,
                **plc_run_kw,
            )
            idx = np.where(treated_dates_ts == pc_date)[0]
            if len(idx) == 0:
                return None
            start = int(idx[0])
            seg = syn_pc["effect"].reindex(treated_dates_ts).iloc[start : start + post_len]
            if len(seg) != post_len:
                return None
            stat = float(seg.mean() if post_agg == "mean" else seg.sum())
            return (
                pc_date,
                pd.DataFrame(
                    {"effect": seg.values},
                    index=pd.to_datetime(treated_dates[start : start + post_len]),
                ),
                stat,
            )
        except Exception as e:
            log.debug("Placebo run failed at %s: %s", pc_date, e)
            return None

    jobs = [
        j
        for j in _parallel_map(_one_placebo, placebo_candidates, n_cores, serial=is_chronos)
        if j is not None
    ]
    if not jobs:
        log.warning("All placebo-in-time runs failed.")
        return empty_time
    if n_fail := len(placebo_candidates) - len(jobs):
        log.warning(
            "%d/%d placebo cutoffs failed; the p-value rests on the other %d.",
            n_fail,
            len(placebo_candidates),
            len(jobs),
        )

    placebo_dict = {_format_cutoff_timestamp(pc): seg for pc, seg, _ in jobs}
    placebo_stats = pd.Series(
        {_format_cutoff_timestamp(pc): stat for pc, _, stat in jobs}
    ).sort_index()
    obs_series = df_true["effect"][df_true.index.to_series() >= cutoff_dt]
    obs_stat = float(obs_series.mean() if post_agg == "mean" else obs_series.sum())
    p_value = _permutation_pvalue(obs_stat, placebo_stats.to_numpy(dtype=float))

    M = np.vstack([seg["effect"].to_numpy(dtype=float) for seg in placebo_dict.values()])
    ref_band_event_time = pd.DataFrame(
        {
            "p10": np.nanpercentile(M, 10, axis=0),
            "p90": np.nanpercentile(M, 90, axis=0),
            "ci_lo": np.nanpercentile(M, 2.5, axis=0),
            "ci_hi": np.nanpercentile(M, 97.5, axis=0),
            "std": np.nanstd(M, axis=0, ddof=1),
        },
        index=pd.RangeIndex(start=0, stop=post_len, step=1, name="event_time"),
    )
    log.info(
        "Placebo-in-time: scm_backend=%s | treated=%s | donors=%d | cutoffs=%d | post_agg=%s",
        scm_backend,
        treated_unit,
        len(donors),
        len(jobs),
        post_agg,
    )
    return {
        "treated": df_true,
        "placebos": placebo_dict,
        "p_value": p_value,
        "ref_band_event_time": ref_band_event_time,
        "placebo_stats": placebo_stats,
    }
