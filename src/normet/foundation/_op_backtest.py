"""Rolling probabilistic verification and vintage-aware aggregate backtesting for Chronos."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._op_scm_events import (
    _empirical_pit,
    _outward_monotone,
    _resolve_cal_and_base,
    _rolling_forecast_spans,
)
from .calibration import QuantileCalibration, calibrate_quantiles
from .estimator import InsufficientContextError

log = logging.getLogger("normet.foundation.operators")


def _chronos_backtest_aggregate(
    base: Any,
    existing_cal: QuantileCalibration | None,
    df: pd.DataFrame,
    target: str,
    *,
    covariates: Sequence[str] | None,
    past_only_covariates: Sequence[str] | None,
    h: int,
    step: int,
    quantiles: Sequence[float] | None,
    iv_tuple: tuple[float, ...],
    calibrate: bool,
    calibration_frac: float,
    target_aggregation: str,
    require_complete_window: bool,
    lead_offsets: Sequence[int] | None,
    vintage_df: Any | None,
    weather_source: str,
    thresholds: Sequence[float] | None,
    site: str | None,
    stratify_by: Sequence[str] | None,
    pollution_bins: Sequence[float] | None,
) -> dict[str, Any]:
    """Rolling complete-window aggregate backtest with vintage replay and conformal calibration."""
    from ..core.conformal import fit_aggregate_conformal_calibration
    from ..core.exceptions import DataError
    from ..eval.vintage import (
        VintageForecastTable,
        _index_step_hours,
        climatology_quantiles,
        exceedance_probabilities,
        format_threshold_tag,
        is_posthoc_weather,
        measure_resources,
        normalize_weather_source,
        score_quantile_predictions,
        stratified_forecast_metrics,
        validate_aggregate_target,
        window_aggregates,
    )
    from ._quantile_math import mixture_quantiles
    from .run_spec import resolve_model_revision

    agg = validate_aggregate_target(
        target_aggregation, require_complete_window=require_complete_window
    )
    w_src = normalize_weather_source(weather_source)
    lo_tuple = tuple(sorted({int(x) for x in lead_offsets})) if lead_offsets is not None else (0,)
    if not lo_tuple or any(lo < 0 for lo in lo_tuple):
        raise ValueError(f"lead_offsets must contain non-negative integers, got {lead_offsets!r}")

    max_lo = max(lo_tuple)
    caps = base._check_aggregation_support(
        agg,
        h + max_lo,
        require_complete_window=require_complete_window,
        aggregation_indices=list(range(max_lo, max_lo + h)) if max_lo > 0 else None,
    )
    cols, past_only_cols = base._resolve_cols(df, target, covariates, past_only_covariates)
    vtab = (
        VintageForecastTable.coerce(
            vintage_df,
            weather_source=None if w_src == "unknown" else w_src,
            site=site,
        )
        if vintage_df is not None
        else None
    )
    if vtab is not None and w_src == "unknown":
        w_src = vtab.weather_source

    n, ctx = len(df), int(base.context_length)
    if ctx >= n:
        raise InsufficientContextError(
            f"need more than context_length ({ctx}) rows for backtest, got {n}"
        )

    obs = df[target].to_numpy(dtype=float)
    obs_f32 = obs.astype(np.float32)
    native_levels = np.asarray(base.quantile_levels, dtype=float)
    if quantiles is None:
        q_indices = list(range(len(native_levels)))
    else:
        q_indices = sorted({int(base._q_index(float(q))) for q in quantiles})
        if len(q_indices) < 2:
            raise ValueError("quantiles must map to at least 2 distinct quantile levels")
    q_levels = np.asarray([float(native_levels[i]) for i in q_indices], dtype=float)
    mid_local = int(np.argmin(np.abs(q_levels - 0.5)))

    n_incomplete_skipped = 0
    n_vintage_skipped = 0
    n_low_ctx_skipped = 0
    step_h = _index_step_hours(df.index)

    # Group pending tasks by (total_h, lo_int) for batched native aggregate dispatch
    grouped_tasks: dict[tuple[int, int], list[dict[str, Any]]] = {}

    with measure_resources() as res_stats:
        for s in range(ctx, n, step):
            hist = obs_f32[max(0, s - ctx) : s]
            if base._context_coverage(hist) < base.min_context_coverage:
                n_low_ctx_skipped += len(lo_tuple)
                continue
            origin_ts = pd.Timestamp(df.index[s])
            past_df = df.iloc[max(0, s - ctx) : s]
            climatology = climatology_quantiles(
                window_aggregates(obs[max(0, s - ctx) : s], h, agg), q_levels
            )

            for lo_int in lo_tuple:
                v_start_i = s + lo_int
                v_end_i = v_start_i + h
                if v_end_i > n:
                    n_incomplete_skipped += 1
                    continue
                y_win = obs[v_start_i:v_end_i]
                if not bool(np.isfinite(y_win).all()):
                    n_incomplete_skipped += 1
                    continue
                y_agg = float(np.max(y_win)) if agg == "max" else float(np.mean(y_win))
                base_fut = df.iloc[s:v_end_i].copy()
                base_fut[target] = np.nan

                member_frames: list[tuple[Any, pd.DataFrame]] = []
                avail_ts = origin_ts
                met_issue_ts = origin_ts
                row_source = w_src
                if vtab is not None:
                    resolved = vtab.resolve_window(
                        origin_ts,
                        base_fut.index,
                        covariates=cols,
                        require_complete_window=True,
                        strict=False,
                        require_all_non_calendar=True,
                    )
                    if resolved is None:
                        n_vintage_skipped += 1
                        continue
                    row_source = resolved.weather_source
                    if resolved.met_available_time is not None:
                        avail_ts = resolved.met_available_time
                    if resolved.met_issue_time is not None:
                        met_issue_ts = resolved.met_issue_time
                    for mid in resolved.members:
                        fut_m = base_fut.copy()
                        mf = resolved.member_frames[mid]
                        for c in mf.columns:
                            fut_m[c] = mf[c].to_numpy()
                        member_frames.append((mid, fut_m))
                else:
                    fut_ok = True
                    for c in cols:
                        if pd.api.types.is_numeric_dtype(base_fut[c]) and not bool(
                            np.isfinite(base_fut[c].to_numpy(dtype=float)).all()
                        ):
                            fut_ok = False
                            break
                    if not fut_ok:
                        n_incomplete_skipped += 1
                        continue
                    member_frames.append(("det", base_fut))

                total_h = lo_int + h
                grouped_tasks.setdefault((total_h, lo_int), []).append(
                    {
                        "s": s,
                        "lo_int": lo_int,
                        "issue_time": origin_ts,
                        "available_time": avail_ts,
                        "met_issue_time": met_issue_ts,
                        "valid_start": pd.Timestamp(df.index[v_start_i]),
                        "valid_end": pd.Timestamp(df.index[v_end_i - 1]),
                        "lead_start_hours": float(
                            (df.index[v_start_i] - origin_ts).total_seconds() / 3600.0
                        ),
                        "lead_hours": float(
                            (df.index[v_start_i] - origin_ts).total_seconds() / 3600.0 + h * step_h
                        ),
                        "observed": y_agg,
                        "climatology": climatology,
                        "weather_source": row_source,
                        "hist": hist,
                        "past_df": past_df,
                        "member_frames": member_frames,
                    }
                )

        active_items: list[dict[str, Any]] = []
        for (total_h, lo_int), tasks in grouped_tasks.items():
            agg_indices = list(range(lo_int, lo_int + h)) if lo_int > 0 else None
            batch_items: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]] = []
            task_slices: list[tuple[int, int]] = []
            for t_obj in tasks:
                start_k = len(batch_items)
                for _, fut_m in t_obj["member_frames"]:
                    batch_items.append((t_obj["hist"], t_obj["past_df"], fut_m))
                task_slices.append((start_k, len(batch_items)))

            batch_preds = base._forecast_aggregate_blocks(
                batch_items,
                cols,
                total_h,
                past_only_cols=past_only_cols,
                aggregation=agg,
                aggregation_indices=agg_indices,
            )
            for t_obj, (k0, k1) in zip(tasks, task_slices, strict=True):
                n_mem = k1 - k0
                if n_mem == 1:
                    raw_vec = np.asarray(batch_preds[k0], dtype=float)
                    member_lbl = str(t_obj["member_frames"][0][0])
                else:
                    raw_vec = mixture_quantiles(
                        batch_preds[k0:k1, :, None], native_levels, native_levels
                    )[:, 0]
                    member_lbl = "ensemble_mixture"
                t_obj["raw_q"] = raw_vec
                t_obj["member"] = member_lbl
                t_obj["n_members"] = n_mem
                active_items.append(t_obj)

        if not active_items:
            raise DataError(
                f"No complete active windows for target_aggregation={agg!r} "
                f"(skipped: incomplete={n_incomplete_skipped}, missing_vintage={n_vintage_skipped}, "
                f"low_context={n_low_ctx_skipped})."
            )

        active_items.sort(key=lambda it: (it["issue_time"], it["lead_hours"]))

        def _score_agg_subset(
            items_sub: Sequence[dict[str, Any]], cal_obj: QuantileCalibration | None
        ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], np.ndarray, np.ndarray]:
            pred_rows: list[dict[str, Any]] = []
            q_rows: list[np.ndarray] = []
            ref_rows: list[np.ndarray] = []
            y_rows: list[float] = []
            pits: list[float] = []
            leads: list[int] = []
            for anchor_idx, it in enumerate(items_sub):
                raw_blk = it["raw_q"][:, None]
                blk = (
                    cal_obj.rescale_block(raw_blk, base._q_index)[:, 0]
                    if cal_obj is not None
                    else raw_blk[:, 0]
                )
                qv_raw = blk[q_indices]
                fin_q = bool(np.all(np.isfinite(qv_raw)))
                qv = (
                    _outward_monotone(qv_raw, q_levels)
                    if (cal_obj is not None and fin_q)
                    else np.asarray(qv_raw, dtype=float)
                )
                y_val = float(it["observed"])
                p = (
                    _empirical_pit(y_val, qv, q_levels)
                    if (np.isfinite(y_val) and fin_q)
                    else float("nan")
                )
                ld_int = int(round(float(it["lead_hours"])))
                row: dict[str, Any] = {
                    "anchor_idx": anchor_idx,
                    "site": site if site is not None else "default",
                    "issue_time": it["issue_time"],
                    "available_time": it["available_time"],
                    "met_issue_time": it["met_issue_time"],
                    "anchor": it["valid_start"],
                    "valid_start": it["valid_start"],
                    "valid_end": it["valid_end"],
                    "date": it["valid_start"],
                    "horizon": h,
                    "lead_start_hours": float(it["lead_start_hours"]),
                    "lead_hours": float(it["lead_hours"]),
                    "lead": ld_int,
                    "aggregation": agg,
                    "member": it["member"],
                    "n_members": int(it["n_members"]),
                    "weather_source": it["weather_source"],
                    "observed": y_val,
                    "q10": float(np.interp(0.1, q_levels, qv)) if fin_q else float("nan"),
                    "q50": float(qv[mid_local]),
                    "q90": float(np.interp(0.9, q_levels, qv)) if fin_q else float("nan"),
                    "pit": p,
                }
                pred_rows.append(row)
                q_rows.append(qv)
                ref_rows.append(it["climatology"])
                y_rows.append(y_val)
                pits.append(p)
                leads.append(ld_int)

            preds_df_sub = pd.DataFrame(pred_rows)
            y_arr = np.asarray(y_rows, dtype=float)
            q_mat, ref_mat = np.vstack(q_rows), np.vstack(ref_rows)
            pit_arr = np.asarray(pits, dtype=float)
            lead_arr = np.asarray(leads, dtype=int)
            if thresholds:
                for thr in thresholds:
                    tag = format_threshold_tag(float(thr))
                    preds_df_sub[f"p_exceed_{tag}"] = exceedance_probabilities(
                        q_mat, q_levels, float(thr)
                    )
            summ = score_quantile_predictions(
                y_arr,
                q_mat,
                q_levels,
                pits=pit_arr,
                q_reference=ref_mat,
                intervals=iv_tuple,
                thresholds=thresholds,
            )
            by_lead_sub = pd.DataFrame(
                [
                    {
                        "lead": int(ld),
                        **score_quantile_predictions(
                            y_arr[lead_arr == ld],
                            q_mat[lead_arr == ld],
                            q_levels,
                            pits=pit_arr[lead_arr == ld],
                            q_reference=ref_mat[lead_arr == ld],
                            intervals=iv_tuple,
                            thresholds=thresholds,
                        ),
                    }
                    for ld in sorted(set(leads))
                ]
            )
            return (
                preds_df_sub,
                by_lead_sub[["lead", *(c for c in by_lead_sub.columns if c != "lead")]],
                summ,
                q_mat,
                ref_mat,
            )

        preds_df, by_lead_df, summary, q_mat_all, ref_mat_all = _score_agg_subset(
            active_items, existing_cal
        )
        fitted_cal, cal_summary, holdout_raw_summary = existing_cal, None, None

        if calibrate:
            unique_issues = sorted({it["issue_time"] for it in active_items})
            if len(unique_issues) < 2:
                raise ValueError(
                    "calibrate=True requires at least 2 distinct active issue_time origins"
                )
            n_cal_issues = max(
                1,
                min(
                    len(unique_issues) - 1, int(round(len(unique_issues) * float(calibration_frac)))
                ),
            )
            first_test_issue = unique_issues[n_cal_issues]
            cal_items = [it for it in active_items if it["valid_end"] < first_test_issue]
            test_items = [it for it in active_items if it["issue_time"] >= first_test_issue]
            if not cal_items:
                # Step test forward to earliest disjoint origin when stride < horizon
                earliest_end = min(it["valid_end"] for it in active_items)
                disjoint = [it for it in active_items if it["issue_time"] > earliest_end]
                if not disjoint:
                    raise ValueError(
                        "calibrate=True could not find non-overlapping historical calibration "
                        "and test aggregate windows; increase series length or stride."
                    )
                first_test_issue = min(it["issue_time"] for it in disjoint)
                cal_items = [it for it in active_items if it["valid_end"] < first_test_issue]
                test_items = [it for it in active_items if it["issue_time"] >= first_test_issue]

            fitted_cal = fit_aggregate_conformal_calibration(
                np.stack([it["raw_q"][:, None] for it in cal_items], axis=0),
                np.asarray([it["observed"] for it in cal_items], dtype=float),
                native_levels,
                intervals=iv_tuple,
            )
            _, _, holdout_raw_summary, _, _ = _score_agg_subset(test_items, None)
            _, _, cal_summary, _, _ = _score_agg_subset(test_items, fitted_cal)

        strat_dims = (
            tuple(stratify_by)
            if stratify_by is not None
            else ("site", "season", "lead", "pollution_level")
        )
        stratified_df = stratified_forecast_metrics(
            preds_df,
            q_mat_all,
            q_levels,
            q_reference=ref_mat_all,
            intervals=iv_tuple,
            thresholds=thresholds,
            stratify_by=strat_dims,
            pollution_bins=pollution_bins,
        )

    resources = {
        **res_stats,
        "n_origins": len(active_items),
        "latency_per_origin_ms": 1000.0 * res_stats["latency_s"] / max(len(active_items), 1),
    }
    summary["latency_s"] = resources["latency_s"]
    summary["peak_tracemalloc_mb"] = resources["peak_tracemalloc_mb"]
    summary["peak_rss_mb"] = resources["peak_rss_mb"]

    return {
        "predictions": preds_df,
        "by_lead": by_lead_df,
        "summary": summary,
        "calibration": fitted_cal,
        "calibrated_summary": cal_summary,
        "holdout_uncalibrated_summary": holdout_raw_summary,
        "stratified": stratified_df,
        "resources": resources,
        "metadata": {
            "target": target,
            "target_aggregation": agg,
            "horizon": h,
            "lead_offsets": list(lo_tuple),
            "require_complete_window": True,
            "weather_source": w_src,
            "is_posthoc_weather": is_posthoc_weather(w_src),
            "site": site,
            "thresholds": [float(t) for t in thresholds] if thresholds else [],
            "n_active_windows": len(active_items),
            "n_incomplete_windows_skipped": n_incomplete_skipped,
            "n_missing_vintage_skipped": n_vintage_skipped,
            "n_low_context_skipped": n_low_ctx_skipped,
            "capabilities": caps,
            "model_identity": resolve_model_revision(base),
        },
    }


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
    target_aggregation: str | None = None,
    require_complete_window: bool = True,
    lead_offsets: Sequence[int] | None = None,
    vintage_df: Any | None = None,
    weather_source: str = "unknown",
    thresholds: Sequence[float] | None = None,
    site: str | None = None,
    stratify_by: Sequence[str] | None = None,
    pollution_bins: Sequence[float] | None = None,
    track_resources: bool = False,
) -> dict[str, Any]:
    """Rolling multi-horizon probabilistic verification and conformal calibration closure."""
    from ..core.conformal import fit_aggregate_conformal_calibration
    from ..core.exceptions import DataError
    from ..eval.vintage import (
        VintageForecastTable,
        _index_step_hours,
        climatology_quantiles,
        exceedance_probabilities,
        format_threshold_tag,
        is_posthoc_weather,
        measure_resources,
        normalize_weather_source,
        score_quantile_predictions,
        stratified_forecast_metrics,
    )
    from ._quantile_math import mixture_quantiles
    from .run_spec import resolve_model_revision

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

    if target_aggregation is not None:
        return _chronos_backtest_aggregate(
            base,
            existing_cal,
            df,
            target,
            covariates=covariates,
            past_only_covariates=past_only_covariates,
            h=h,
            step=step,
            quantiles=quantiles,
            iv_tuple=iv_tuple,
            calibrate=calibrate,
            calibration_frac=calibration_frac,
            target_aggregation=target_aggregation,
            require_complete_window=require_complete_window,
            lead_offsets=lead_offsets,
            vintage_df=vintage_df,
            weather_source=weather_source,
            thresholds=thresholds,
            site=site,
            stratify_by=stratify_by,
            pollution_bins=pollution_bins,
        )

    if lead_offsets is not None:
        raise ValueError(
            "lead_offsets is only supported when target_aggregation is 'max' or 'mean'"
        )

    w_src = normalize_weather_source(weather_source)
    extended_mode = any(
        [
            vintage_df is not None,
            thresholds is not None,
            stratify_by is not None,
            site is not None,
            w_src != "unknown",
            bool(track_resources),
        ]
    )

    n_vintage_skipped = 0
    span_meta: dict[tuple[int, int], dict[str, Any]] = {}
    step_h = _index_step_hours(df.index)

    with measure_resources() as res_stats:
        if vintage_df is None:
            obs, cols, past_only_cols, active, raw_by_span = _rolling_forecast_spans(
                base, df, target, covariates, past_only_covariates, h, step, "backtest"
            )
            native_levels = np.asarray(base.quantile_levels, dtype=float)
        else:
            cols, past_only_cols = base._resolve_cols(df, target, covariates, past_only_covariates)
            vtab = VintageForecastTable.coerce(
                vintage_df,
                weather_source=None if w_src == "unknown" else w_src,
                site=site,
            )
            if w_src == "unknown":
                w_src = vtab.weather_source
            n, ctx = len(df), int(base.context_length)
            spans = [(s, min(s + h, n)) for s in range(ctx, n, step)]
            if not spans:
                raise InsufficientContextError(
                    f"need more than context_length ({ctx}) rows for backtest, got {n}"
                )
            obs = df[target].to_numpy(dtype=float)
            obs_f32 = obs.astype(np.float32)
            skipped_ctx = base._blocks_without_context(obs, spans, "backtest")
            native_levels = np.asarray(base.quantile_levels, dtype=float)
            active = []
            raw_by_span = {}
            by_len: dict[int, list[tuple[tuple[int, int], list[tuple[Any, pd.DataFrame]]]]] = {}
            for s, e in spans:
                if (s, e) in skipped_ctx:
                    continue
                origin_ts = pd.Timestamp(df.index[s])
                resolved = vtab.resolve_window(
                    origin_ts,
                    df.index[s:e],
                    covariates=cols,
                    require_complete_window=require_complete_window,
                    strict=False,
                    require_all_non_calendar=True,
                )
                if resolved is None:
                    n_vintage_skipped += 1
                    continue
                fut_base = df.iloc[s:e].copy()
                fut_base[target] = np.nan
                mem_list: list[tuple[Any, pd.DataFrame]] = []
                for mid in resolved.members:
                    fut_m = fut_base.copy()
                    mf = resolved.member_frames[mid]
                    for c in mf.columns:
                        fut_m[c] = mf[c].to_numpy()
                    mem_list.append((mid, fut_m))
                span_meta[(s, e)] = {
                    "issue_time": origin_ts,
                    "available_time": resolved.met_available_time or origin_ts,
                    "met_issue_time": resolved.met_issue_time or origin_ts,
                    "weather_source": resolved.weather_source,
                    "member": "ensemble_mixture" if len(mem_list) > 1 else str(mem_list[0][0]),
                    "n_members": len(mem_list),
                }
                by_len.setdefault(e - s, []).append(((s, e), mem_list))

            for blen, grp in by_len.items():
                batch_inputs: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]] = []
                slices: list[tuple[tuple[int, int], int, int]] = []
                for (s, e), mem_list in grp:
                    k0 = len(batch_inputs)
                    hist = obs_f32[max(0, s - ctx) : s]
                    past_df = df.iloc[max(0, s - ctx) : s]
                    for _, fut_m in mem_list:
                        batch_inputs.append((hist, past_df, fut_m))
                    slices.append(((s, e), k0, len(batch_inputs)))
                blocks = (
                    base._forecast_blocks(batch_inputs, cols, blen, past_only_cols=past_only_cols)
                    if past_only_cols
                    else base._forecast_blocks(batch_inputs, cols, blen)
                )
                for sp_key, k0, k1 in slices:
                    if k1 - k0 == 1:
                        raw_by_span[sp_key] = np.asarray(blocks[k0], dtype=float)
                    else:
                        raw_by_span[sp_key] = mixture_quantiles(
                            np.asarray(blocks[k0:k1], dtype=float), native_levels, native_levels
                        )
                    active.append(sp_key)
            active.sort()
            if not active:
                raise DataError(
                    f"No active backtest spans matched vintage_df (skipped_vintage={n_vintage_skipped})."
                )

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
        ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], np.ndarray, np.ndarray]:
            pred_rows, q_rows, ref_rows, y_rows, pits, leads = [], [], [], [], [], []
            for anchor_idx, (s, e) in enumerate(subset_spans):
                blk = (
                    cal_obj.rescale_block(raw_by_span[(s, e)], base._q_index)
                    if cal_obj is not None
                    else raw_by_span[(s, e)]
                )
                q_sub, anchor_ts = blk[q_indices], df.index[s]
                climatology = climatology_quantiles(
                    obs[max(0, s - int(base.context_length)) : s], q_levels
                )
                sm = span_meta.get((s, e))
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
                    row_d: dict[str, Any] = {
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
                    if extended_mode:
                        row_d["site"] = site if site is not None else "default"
                        row_d["issue_time"] = sm["issue_time"] if sm is not None else anchor_ts
                        row_d["available_time"] = (
                            sm["available_time"] if sm is not None else anchor_ts
                        )
                        row_d["valid_time"] = df.index[t_idx]
                        row_d["lead_hours"] = float((offset + 1) * step_h)
                        row_d["member"] = sm["member"] if sm is not None else "det"
                        row_d["n_members"] = sm["n_members"] if sm is not None else 1
                        row_d["weather_source"] = sm["weather_source"] if sm is not None else w_src
                    pred_rows.append(row_d)
                    q_rows.append(qv)
                    ref_rows.append(climatology)
                    y_rows.append(y_val)
                    pits.append(p)
                    leads.append(offset + 1)
            base_cols = [
                "anchor_idx",
                "anchor",
                "date",
                "lead",
                "observed",
                "q10",
                "q50",
                "q90",
                "pit",
            ]
            preds_df_sub = pd.DataFrame(pred_rows)
            if not extended_mode:
                preds_df_sub = preds_df_sub[base_cols]
            y_arr, q_mat, ref_mat, pit_arr, lead_arr = (
                np.asarray(y_rows, dtype=float),
                np.vstack(q_rows),
                np.vstack(ref_rows),
                np.asarray(pits, dtype=float),
                np.asarray(leads, dtype=int),
            )
            if thresholds:
                for thr in thresholds:
                    tag = format_threshold_tag(float(thr))
                    preds_df_sub[f"p_exceed_{tag}"] = exceedance_probabilities(
                        q_mat, q_levels, float(thr)
                    )
            summary_sub = score_quantile_predictions(
                y_arr,
                q_mat,
                q_levels,
                pits=pit_arr,
                q_reference=ref_mat,
                intervals=iv_tuple,
                thresholds=thresholds,
            )
            by_lead_sub = pd.DataFrame(
                [
                    {
                        "lead": int(ld),
                        **score_quantile_predictions(
                            y_arr[lead_arr == ld],
                            q_mat[lead_arr == ld],
                            q_levels,
                            pits=pit_arr[lead_arr == ld],
                            q_reference=ref_mat[lead_arr == ld],
                            intervals=iv_tuple,
                            thresholds=thresholds,
                        ),
                    }
                    for ld in sorted(set(leads))
                ]
            )
            return (
                preds_df_sub,
                by_lead_sub[["lead", *(c for c in by_lead_sub.columns if c != "lead")]],
                summary_sub,
                q_mat,
                ref_mat,
            )

        preds_df, by_lead_df, summary, q_mat_all, ref_mat_all = _score_subset(active, existing_cal)
        fitted_cal, cal_summary, holdout_raw_summary = existing_cal, None, None

        if calibrate:
            if len(active) < 2:
                raise ValueError("calibrate=True requires at least 2 active backtest blocks")
            n_cal = max(1, min(len(active) - 1, int(round(len(active) * float(calibration_frac)))))
            if vintage_df is not None:
                # Fit conformal calibration strictly from the cached vintage-replayed spans
                # without ever falling back to raw post-hoc df.
                first_test_s = active[n_cal][0]
                cal_spans = [(s, e) for s, e in active[:n_cal] if e <= first_test_s]
                test_spans = active[n_cal:]
                if not cal_spans:
                    earliest_e = min(e for _, e in active)
                    disjoint_idx = [i for i, (s, _) in enumerate(active) if s >= earliest_e]
                    if not disjoint_idx:
                        raise ValueError(
                            "calibrate=True could not find non-overlapping vintage calibration "
                            "and test spans; increase series length or stride."
                        )
                    split_i = disjoint_idx[0]
                    first_test_s = active[split_i][0]
                    cal_spans = [(s, e) for s, e in active[:split_i] if e <= first_test_s]
                    test_spans = active[split_i:]
                cal_blocks = np.concatenate(
                    [raw_by_span[sp].T[:, :, None] for sp in cal_spans], axis=0
                )
                cal_obs = np.concatenate([obs[s:e] for s, e in cal_spans], axis=0)
                fitted_cal = fit_aggregate_conformal_calibration(
                    cal_blocks, cal_obs, native_levels, intervals=iv_tuple
                )
                _, _, holdout_raw_summary, _, _ = _score_subset(test_spans, None)
                _, _, cal_summary, _, _ = _score_subset(test_spans, fitted_cal)
            else:
                cached_blocks = {
                    (pd.Timestamp(df.index[s]), e - s): raw_by_span[(s, e)]
                    for s, e in active[:n_cal]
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
                _, _, holdout_raw_summary, _, _ = _score_subset(active[n_cal:], None)
                _, _, cal_summary, _, _ = _score_subset(active[n_cal:], fitted_cal)

        stratified_df = (
            stratified_forecast_metrics(
                preds_df,
                q_mat_all,
                q_levels,
                q_reference=ref_mat_all,
                intervals=iv_tuple,
                thresholds=thresholds,
                stratify_by=tuple(stratify_by)
                if stratify_by is not None
                else ("site", "season", "lead", "pollution_level"),
                pollution_bins=pollution_bins,
            )
            if extended_mode
            else None
        )

    result: dict[str, Any] = {
        "predictions": preds_df,
        "by_lead": by_lead_df,
        "summary": summary,
        "calibration": fitted_cal,
        "calibrated_summary": cal_summary,
        "holdout_uncalibrated_summary": holdout_raw_summary,
    }
    if extended_mode:
        resources = {
            **res_stats,
            "n_origins": len(active),
            "latency_per_origin_ms": 1000.0 * res_stats["latency_s"] / max(len(active), 1),
        }
        summary["latency_s"] = resources["latency_s"]
        summary["peak_tracemalloc_mb"] = resources["peak_tracemalloc_mb"]
        summary["peak_rss_mb"] = resources["peak_rss_mb"]
        result["stratified"] = stratified_df
        result["resources"] = resources
        result["metadata"] = {
            "target": target,
            "target_aggregation": None,
            "horizon": h,
            "weather_source": w_src,
            "is_posthoc_weather": is_posthoc_weather(w_src),
            "site": site,
            "thresholds": [float(t) for t in thresholds] if thresholds else [],
            "n_active_spans": len(active),
            "n_missing_vintage_skipped": n_vintage_skipped,
            "model_identity": resolve_model_revision(base),
        }
    return result
