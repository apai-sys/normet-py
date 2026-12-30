"""Native aggregate quantile forecasting and vintage replay for :class:`~normet.foundation.estimator.ChronosEstimator`."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .calibration import QuantileCalibration


def _est() -> Any:
    from . import estimator

    return estimator


def aggregation_capabilities(self: Any) -> dict[str, Any]:
    """Inspect the actual loaded checkpoint/pipeline for native aggregate forecast support."""
    pipe = self._load_pipeline()
    family = _est()._pipeline_family(pipe)
    pipe_cls = type(pipe).__name__
    params: Mapping[str, Any]
    try:
        params = inspect.signature(pipe.predict).parameters
    except (TypeError, ValueError):
        params = {}
    has_agg_param = "aggregation" in params
    has_agg_indices = "aggregation_indices" in params

    inner = getattr(pipe, "model", None)
    if inner is not None:
        if hasattr(inner, "aggregation_head"):
            has_head = inner.aggregation_head is not None
        elif hasattr(getattr(inner, "config", None), "use_aggregation_head"):
            has_head = bool(inner.config.use_aggregation_head)
        else:
            has_head = has_agg_param
    else:
        has_head = has_agg_param

    max_native_horizon: int | None = None
    raw_mpl = getattr(pipe, "model_prediction_length", None)
    if isinstance(raw_mpl, (int, np.integer)) and int(raw_mpl) > 0:
        max_native_horizon = int(raw_mpl)
    else:
        max_patches = getattr(pipe, "max_output_patches", None)
        patch_size = getattr(pipe, "model_output_patch_size", None)
        if (
            isinstance(max_patches, (int, np.integer))
            and isinstance(patch_size, (int, np.integer))
            and int(max_patches) > 0
            and int(patch_size) > 0
        ):
            max_native_horizon = int(max_patches) * int(patch_size)
        elif inner is not None and getattr(inner, "chronos_config", None) is not None:
            cc = inner.chronos_config
            mp = getattr(cc, "max_output_patches", None)
            ps = getattr(cc, "output_patch_size", None)
            if (
                isinstance(mp, (int, np.integer))
                and isinstance(ps, (int, np.integer))
                and int(mp) > 0
                and int(ps) > 0
            ):
                max_native_horizon = int(mp) * int(ps)

    supported = bool(has_agg_param and has_head)
    reason: str | None = None
    if not has_agg_param:
        reason = (
            f"Loaded pipeline {pipe_cls} (family={family!r}) does not expose an "
            "`aggregation` parameter on predict(); native aggregation requires a "
            "Chronos-3 checkpoint with an aggregation head."
        )
    elif not has_head:
        reason = (
            f"Loaded checkpoint {self.model_name!r} ({pipe_cls}) has no aggregation head "
            "(use_aggregation_head=False)."
        )

    return {
        "supported": supported,
        "family": family,
        "pipeline_class": pipe_cls,
        "has_aggregation_param": has_agg_param,
        "has_aggregation_indices_param": has_agg_indices,
        "has_aggregation_head": has_head,
        "max_native_horizon": max_native_horizon,
        "supported_aggregations": ("max", "mean") if supported else (),
        "complete_window_only": True,
        "reason": reason,
    }


def check_aggregation_support(
    self: Any,
    aggregation: str,
    horizon: int,
    *,
    require_complete_window: bool = True,
    aggregation_indices: Sequence[int] | None = None,
    has_text: bool = False,
) -> dict[str, Any]:
    """Validate native aggregate forecast arguments against the loaded weights."""
    from ..eval.vintage import validate_aggregate_target

    validate_aggregate_target(aggregation, require_complete_window=require_complete_window)
    if has_text:
        raise ValueError("Native Chronos aggregate forecasting does not support text conditioning.")
    h = int(horizon)
    if h < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    caps = self.aggregation_capabilities()
    if not caps["supported"]:
        raise ValueError(
            f"Checkpoint {self.model_name!r} does not support native aggregate forecasting: "
            f"{caps['reason']}"
        )
    limit = caps["max_native_horizon"]
    if limit is not None and h > int(limit):
        raise ValueError(
            f"Requested aggregate prediction_length={h} exceeds loaded checkpoint native "
            f"limit ({limit}); native aggregation cannot unroll past one forward pass."
        )
    if aggregation_indices is not None:
        if not caps["has_aggregation_indices_param"]:
            raise ValueError(
                f"Loaded pipeline {caps['pipeline_class']} does not support "
                "`aggregation_indices` for lead-offset aggregate windows."
            )
        idx_arr = np.asarray(list(aggregation_indices), dtype=int)
        if idx_arr.ndim != 1 or idx_arr.size == 0:
            raise ValueError("aggregation_indices must be a non-empty 1-D integer sequence")
        if (
            len(np.unique(idx_arr)) != len(idx_arr)
            or int(idx_arr.min()) < 0
            or int(idx_arr.max()) >= h
        ):
            raise ValueError(
                f"aggregation_indices must be unique integers in [0, {h}), got {aggregation_indices!r}"
            )
        sorted_idx = np.sort(idx_arr)
        if not bool(np.array_equal(sorted_idx, np.arange(sorted_idx[0], sorted_idx[-1] + 1))):
            raise ValueError(
                "v1 aggregate forecasting supports only contiguous complete windows; "
                f"non-contiguous aggregation_indices={aggregation_indices!r} is unsupported."
            )
    return caps


def forecast_aggregate_blocks(
    self: Any,
    items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
    cols: Sequence[str],
    horizon: int,
    *,
    past_only_cols: Sequence[str] = (),
    aggregation: str = "max",
    aggregation_indices: Sequence[int] | None = None,
    cross_learning: bool = False,
) -> np.ndarray:
    """Batched native aggregate forward passes returning ``(len(items), n_quantiles)``."""
    from ..eval.vintage import validate_aggregate_target

    agg = validate_aggregate_target(aggregation, require_complete_window=True)
    h = int(horizon)
    self._check_aggregation_support(
        agg,
        h,
        require_complete_window=True,
        aggregation_indices=aggregation_indices,
    )
    pipe = self._load_pipeline()
    params: Mapping[str, Any]
    try:
        params = inspect.signature(pipe.predict).parameters
    except (TypeError, ValueError):
        params = {}

    inputs = []
    for hist, past, future in items:
        if len(future) != h:
            raise ValueError(
                f"Complete-window aggregate forecast requires exactly {h} future steps, "
                f"got {len(future)}."
            )
        self._check_context(hist)
        inputs.append(self._make_input(hist, past, future, cols, past_only_cols=past_only_cols))

    raw_agg = "max" if agg == "max" else "sum"
    n_agg_steps = len(aggregation_indices) if aggregation_indices is not None else h
    scale = 1.0 if agg == "max" else (1.0 / float(n_agg_steps))
    predict_kwargs: dict[str, Any] = {"aggregation": raw_agg}
    if aggregation_indices is not None:
        predict_kwargs["aggregation_indices"] = [int(i) for i in aggregation_indices]
    for key, value in _est()._CHRONOS3_AGG_OVERRIDE_KWARGS.items():
        if key in params:
            predict_kwargs[key] = value

    raw = self._predict_raw(inputs, h, cross_learning=cross_learning, **predict_kwargs)
    if len(raw) != len(items):
        raise RuntimeError(f"pipeline returned {len(raw)} forecasts for {len(items)} inputs")
    blocks: list[np.ndarray] = []
    for pred in raw:
        arr = np.asarray(pred, dtype=float)
        if arr.ndim != 3 or arr.shape[-1] != 1:
            raise RuntimeError(
                f"Native aggregation expected output shape (n_variates, n_quantiles, 1), "
                f"got {arr.shape}; verify that the loaded pipeline honors `aggregation=`."
            )
        blocks.append(np.maximum.accumulate(arr[0, :, 0] * scale))
    return np.stack(blocks, axis=0)


def predict_aggregate_quantiles(
    self: Any,
    df: pd.DataFrame,
    target: str,
    anchor: pd.Timestamp | str,
    *,
    horizon: int = 24,
    aggregation: str = "max",
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    covariates: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    require_complete_window: bool = True,
    vintage_df: Any | None = None,
    issue_time: pd.Timestamp | str | None = None,
    weather_source: str = "unknown",
    calibration: QuantileCalibration | None = None,
    return_members: bool = False,
) -> pd.DataFrame:
    """Native complete-window aggregate forecast (``'max'`` or ``'mean'``) with vintage replay.

    Parameters
    ----------
    df
        Regularly spaced time-indexed DataFrame containing historical ``target``
        and covariates.
    target
        Target column name.
    anchor
        Start timestamp of the ``horizon``-step target window to aggregate.
    horizon
        Length of the complete target window (e.g., ``24`` for daily peak/mean).
    aggregation
        ``"max"`` (native Chronos-3 max head) or ``"mean"`` (native Chronos-3
        sum head divided by ``horizon``). Complete windows only in v1.
    issue_time
        Forecast origin timestamp (defaults to ``anchor``). Must satisfy
        ``issue_time <= anchor``; only observations strictly before ``issue_time``
        and weather vintages with ``available_time <= issue_time`` are visible.
    vintage_df
        Optional :class:`VintageForecastTable` or DataFrame recording
        ``issue_time``, ``available_time``, ``valid_time``, ``lead_hours``,
        and ``member``. Replaces future known covariates strictly from arrived
        vintages (``available_time <= issue_time``).
    weather_source
        Explicit weather provenance tag (``"operational_forecast"``,
        ``"era5_reanalysis"``, ``"historical_obs"``, etc.).
    calibration
        Optional :class:`QuantileCalibration` applied to native aggregate blocks.
    return_members
        When ``vintage_df`` has multiple ensemble members, return individual
        member rows in addition to the ``"ensemble_mixture"`` row.
    """
    from ..eval.vintage import (
        VintageForecastTable,
        _index_step_hours,
        normalize_weather_source,
        validate_aggregate_target,
    )
    from ._quantile_math import eval_quantile_function, mixture_quantiles

    if target not in df.columns:
        raise KeyError(f"target column absent from frame: {target!r}")
    self._check_index(df.index)
    h = int(horizon)
    agg = validate_aggregate_target(aggregation, require_complete_window=require_complete_window)
    w_src = normalize_weather_source(weather_source)
    cols, past_only_cols = self._resolve_cols(df, target, covariates, past_only_covariates)

    anchor_ts = pd.Timestamp(anchor)
    origin_ts = pd.Timestamp(issue_time) if issue_time is not None else anchor_ts
    if origin_ts > anchor_ts:
        raise ValueError(
            f"issue_time ({origin_ts}) cannot be after anchor ({anchor_ts}); "
            "origin must not leak observations inside the forecast window."
        )

    past = df.loc[df.index < origin_ts].iloc[-self.context_length :]
    if past.empty:
        raise ValueError(f"issue_time {origin_ts} leaves no historical context before origin")
    pre_gap = df.loc[(df.index >= origin_ts) & (df.index < anchor_ts)]
    target_win = df.loc[df.index >= anchor_ts].iloc[:h]
    if len(target_win) < h:
        raise ValueError(
            f"Incomplete target window for {agg!r} forecast: requested {h} steps from "
            f"{anchor_ts}, found {len(target_win)}."
        )
    future_base = pd.concat([pre_gap, target_win]) if not pre_gap.empty else target_win.copy()
    # Explicitly blank future target so nothing downstream can read it
    future_base = future_base.copy()
    future_base[target] = np.nan
    gap_steps = len(pre_gap)
    total_h = len(future_base)
    agg_indices = list(range(gap_steps, total_h)) if gap_steps > 0 else None

    self._check_aggregation_support(
        agg,
        total_h,
        require_complete_window=require_complete_window,
        aggregation_indices=agg_indices,
    )

    avail_ts: pd.Timestamp = origin_ts
    met_issue_ts: pd.Timestamp | None = None
    member_items: list[tuple[Any, pd.DataFrame]] = []
    if vintage_df is not None:
        vtab = VintageForecastTable.coerce(
            vintage_df, weather_source=None if w_src == "unknown" else w_src
        )
        resolved = vtab.resolve_window(
            origin_ts,
            future_base.index,
            covariates=cols,
            require_complete_window=True,
            strict=True,
            require_all_non_calendar=True,
        )
        assert resolved is not None
        w_src = resolved.weather_source
        if resolved.met_available_time is not None:
            avail_ts = resolved.met_available_time
        met_issue_ts = resolved.met_issue_time
        for mem_id in resolved.members:
            fut_m = future_base.copy()
            mf = resolved.member_frames[mem_id]
            for c in mf.columns:
                fut_m[c] = mf[c].to_numpy()
            member_items.append((mem_id, fut_m))
    else:
        # Verify complete known-future numeric covariates when no vintage table is used
        for c in cols:
            if not _est()._is_categorical(future_base[c]):
                vals = future_base[c].to_numpy(dtype=float)
                if not bool(np.isfinite(vals).all()):
                    raise ValueError(
                        f"Incomplete future covariate {c!r} in complete-window aggregate "
                        f"forecast [{future_base.index[0]} .. {future_base.index[-1]}]."
                    )
        member_items.append(("det", future_base))

    target_hist = past[target].to_numpy(dtype=np.float32)
    raw_blocks = self._forecast_aggregate_blocks(
        [(target_hist, past, fut_m) for _, fut_m in member_items],
        cols,
        total_h,
        past_only_cols=past_only_cols,
        aggregation=agg,
        aggregation_indices=agg_indices,
    )

    q_out = np.asarray([float(q) for q in quantiles], dtype=float)
    native_levels = np.asarray(self.quantile_levels, dtype=float)

    def _read_out(vec: np.ndarray) -> np.ndarray:
        blk = np.asarray(vec, dtype=float)[:, None]
        if calibration is not None:
            blk = np.maximum.accumulate(calibration.rescale_block(blk, self._q_index), axis=0)
        return np.asarray(eval_quantile_function(blk, native_levels, q_out)[:, 0])

    step_h = _index_step_hours(df.index)
    lead_start_h = float((target_win.index[0] - origin_ts).total_seconds() / 3600.0)
    lead_end_h = lead_start_h + float(h) * step_h

    def _row_dict(member_label: str, n_mem: int, q_vec: np.ndarray) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "issue_time": origin_ts,
            "available_time": avail_ts,
            "met_issue_time": met_issue_ts if met_issue_ts is not None else origin_ts,
            "valid_start": pd.Timestamp(target_win.index[0]),
            "valid_end": pd.Timestamp(target_win.index[-1]),
            "horizon": h,
            "lead_start_hours": lead_start_h,
            "lead_hours": lead_end_h,
            "aggregation": agg,
            "member": member_label,
            "n_members": int(n_mem),
            "weather_source": w_src,
        }
        for q_lvl, q_val in zip(quantiles, q_vec, strict=True):
            rec[f"q{q_lvl}"] = float(q_val)
        return rec

    rows: list[dict[str, Any]] = []
    if len(member_items) == 1:
        rows.append(_row_dict(str(member_items[0][0]), 1, _read_out(raw_blocks[0])))
    else:
        # The backtest fits its thresholds to the pooled law, whose width includes the
        # spread between members, so pool first and rescale the pool.
        if calibration is None:
            mix_q = mixture_quantiles(raw_blocks[:, :, None], native_levels, q_out)[:, 0]
        else:
            pooled = mixture_quantiles(raw_blocks[:, :, None], native_levels, native_levels)
            mix_q = _read_out(pooled[:, 0])
        rows.append(_row_dict("ensemble_mixture", len(member_items), mix_q))
        if return_members:
            for (mem_id, _), blk in zip(member_items, raw_blocks, strict=True):
                rows.append(_row_dict(str(mem_id), 1, _read_out(blk)))
    return pd.DataFrame(rows)
