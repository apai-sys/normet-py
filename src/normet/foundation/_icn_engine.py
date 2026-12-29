"""Chronos pipeline adapters and single, multivariate and multisite ICN inference."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._icn_aggregate import _empty_dir_result
from ._icn_anchors import (
    _batch_limit_for,
    _iter_anchor_windows,
    _PendingAnchor,
    _prepare_gap_covariates,
    _PreparedSiteAnchor,
    _record_anchor_draws,
    _resolve_freeze_idx,
    _resolve_quantile_plan,
    _run_directions,
    _run_univariate_batch,
    _transform_target_values,
    _trapezoidal_quantile_mean,
    _unpack_anchor_preds,
)
from ._icn_pool import (
    MetPool,
    _resolve_ext_pool,
    _resolve_met_cols,
    _reverse_frame,
    _sample_cf_futures,
)
from ._icn_records import _DirResult
from ._icn_types import ICLPipeline, ICNDesign, ICNDrawBank, ICNResult, MultivariateICLPipeline


def _uniform_horizon(
    items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]], name: str
) -> int:
    horizons = {len(future) for _, _, future in items}
    if len(horizons) != 1:
        raise ValueError(f"{name} requires uniform horizons, got {sorted(horizons)}")
    return int(horizons.pop())


class ChronosICLPipeline:
    """Bridge :class:`ChronosEstimator` to :class:`ICLPipeline` / :class:`BatchICLPipeline`."""

    def __init__(
        self, estimator: Any, *, cross_learning: bool = False, past_only_cols: Sequence[str] = ()
    ) -> None:
        self.estimator = estimator
        self.cross_learning = bool(cross_learning)
        self.past_only_cols = tuple(str(c) for c in past_only_cols)

    def _run_blocks(
        self,
        items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
        cols: list[str],
        horizon: int,
    ) -> np.ndarray:
        prepared = [
            (np.asarray(hist, dtype=np.float64), past, future[cols]) for hist, past, future in items
        ]
        if self.past_only_cols:
            return self.estimator._forecast_blocks(
                prepared,
                cols,
                horizon,
                past_only_cols=self.past_only_cols,
                cross_learning=self.cross_learning,
            )
        if self.cross_learning:
            return self.estimator._forecast_blocks(prepared, cols, horizon, cross_learning=True)
        return self.estimator._forecast_blocks(prepared, cols, horizon)

    def forecast(
        self,
        target_history: np.ndarray,
        past: pd.DataFrame,
        future_met: pd.DataFrame,
        cols: list[str],
        target: str,
    ) -> np.ndarray:
        if (h := len(future_met)) == 0:
            return np.empty(0, dtype=np.float64)
        return self._run_blocks([(target_history, past, future_met)], cols, h)[
            0, self.estimator._q_index(0.5), :
        ].astype(np.float64)

    def forecast_batch(
        self,
        items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
        cols: list[str],
        target: str,
    ) -> np.ndarray:
        """Batch-evaluate uniform-horizon items, returning ``(n, H)``."""
        if not items:
            return np.empty((0, 0), dtype=np.float64)
        if (h := _uniform_horizon(items, "forecast_batch")) == 0:
            return np.empty((len(items), 0), dtype=np.float64)
        return self._run_blocks(items, cols, h)[:, self.estimator._q_index(0.5), :].astype(
            np.float64
        )

    def forecast_quantiles_batch(
        self,
        items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
        cols: list[str],
        target: str,
        quantiles: Sequence[float],
    ) -> np.ndarray:
        """Batch-evaluate uniform-horizon items for multiple quantile levels ``(n, Q, H)``."""
        if not items:
            return np.empty((0, len(quantiles), 0), dtype=np.float64)
        if (h := _uniform_horizon(items, "forecast_quantiles_batch")) == 0:
            return np.empty((len(items), len(quantiles), 0), dtype=np.float64)
        q_idx = [self.estimator._q_index(float(q)) for q in quantiles]
        return self._run_blocks(items, cols, h)[:, q_idx, :].astype(np.float64)


class ChronosMultivariateICLPipeline:
    """Adapter executing joint multivariate Chronos predictions for ICN."""

    def __init__(
        self, estimator: Any, *, cross_learning: bool = False, past_only_cols: Sequence[str] = ()
    ) -> None:
        self.estimator = estimator
        self.cross_learning = bool(cross_learning)
        self.past_only_cols = tuple(str(c) for c in past_only_cols)

    def forecast_multivariate_batch(
        self,
        items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
        cols: list[str],
        targets: Sequence[str],
        quantiles: Sequence[float] | None = None,
    ) -> np.ndarray:
        n_var = len(targets)
        if not items:
            return np.empty(
                (0, n_var, 0) if quantiles is None else (0, n_var, len(quantiles), 0),
                dtype=np.float64,
            )
        if (h := _uniform_horizon(items, "forecast_multivariate_batch")) == 0:
            return np.empty(
                (len(items), n_var, 0)
                if quantiles is None
                else (len(items), n_var, len(quantiles), 0),
                dtype=np.float64,
            )
        inputs: list[dict[str, Any]] = []
        for hist, past, future in items:
            stacked = np.asarray(hist, dtype=np.float32)
            if stacked.ndim != 2 or stacked.shape[0] != n_var:
                raise ValueError(f"Expected target_history shape ({n_var}, T), got {stacked.shape}")
            for row in stacked:
                self.estimator._check_context(row)
            inputs.append(
                self.estimator._make_input(
                    stacked, past, future[cols], cols, past_only_cols=self.past_only_cols
                )
                if self.past_only_cols
                else self.estimator._make_input(stacked, past, future[cols], cols)
            )
        raw = (
            self.estimator._predict_raw(inputs, h, cross_learning=True)
            if self.cross_learning
            else self.estimator._predict_raw(inputs, h)
        )
        if len(raw) != len(items):
            raise RuntimeError(f"pipeline returned {len(raw)} forecasts for {len(items)} inputs")
        blocks = np.stack(raw, axis=0)
        if blocks.shape[1] != n_var:
            raise RuntimeError(f"Expected {n_var} variates from pipeline, got {blocks.shape[1]}")
        if quantiles is None:
            return blocks[:, :, self.estimator._q_index(0.5), :].astype(np.float64)
        return blocks[:, :, [self.estimator._q_index(float(q)) for q in quantiles], :].astype(
            np.float64
        )


def _one_direction(
    df: pd.DataFrame,
    target: str,
    design: ICNDesign,
    pipeline: ICLPipeline,
    met_cols: list[str],
    cols: list[str],
    external_pool: MetPool | None = None,
    quantiles: tuple[float, ...] | None = None,
) -> _DirResult:
    """Run ICN in one orientation; return draws, counts, spreads and flags."""
    rng = np.random.default_rng(design.seed)
    observed = df[target].to_numpy(dtype=float)
    work_target = _transform_target_values(observed.copy(), design.log_transform)
    pool = external_pool if external_pool is not None else MetPool(df[met_cols], met_cols)
    qplan = _resolve_quantile_plan("chronos", quantiles, pipeline, design)
    acc, has_met = _empty_dir_result(qplan.fan_levels), bool(met_cols)
    can_batch = bool(qplan.ask_qs) or hasattr(pipeline, "forecast_batch")
    batch_limit = _batch_limit_for(
        pipeline, 1 + (max(1, design.n_resamples) if has_met else 0), can_batch
    )
    pending: list[_PendingAnchor] = []
    pending_items, pending_horizon = 0, None

    def _flush() -> None:
        nonlocal pending, pending_items, pending_horizon
        if not pending:
            return
        flat_items = [item for entry in pending for item in (entry.factual_item, *entry.cf_items)]
        preds_med, preds_q = _run_univariate_batch(
            pipeline, flat_items, cols, target, qplan, point_estimate=design.point_estimate
        )
        cursor = 0
        for entry in pending:
            n_cf = len(entry.cf_items)
            pred_fact, pred_cf, preds_q_cf, fact_dq, cf_dq = _unpack_anchor_preds(
                preds_med, preds_q, cursor, n_cf, has_met, design.n_resamples, qplan
            )
            if entry.gap_eff > 0:
                g = entry.gap_eff
                pred_fact = pred_fact[..., g:]
                pred_cf = pred_cf[..., g:]
                preds_q_cf = preds_q_cf[..., g:] if preds_q_cf is not None else None
                fact_dq = fact_dq[..., g:] if fact_dq is not None else None
                cf_dq = cf_dq[..., g:] if cf_dq is not None else None
            _record_anchor_draws(
                acc,
                entry.start,
                entry.end,
                observed[entry.start : entry.end],
                work_target[entry.start : entry.end],
                pred_fact,
                pred_cf,
                preds_q_cf,
                design,
                has_met,
                qplan.fan_idx,
                pred_fact_dist_q=fact_dq,
                preds_dist_q_cf=cf_dq,
                dist_q_arr=qplan.dist_q_arr if qplan.dist_idx else None,
                lead_offset=entry.gap_eff,
            )
            cursor += 1 + n_cf
        pending, pending_items, pending_horizon = [], 0, None

    cand_counter = [0]
    freeze_idx = _resolve_freeze_idx(df, design)
    for (
        s,
        e,
        horizon,
        gap_eff,
        past,
        hist,
        factual_full,
        factual_target,
    ) in _iter_anchor_windows(
        df,
        work_target,
        design,
        skip_reasons=acc.skip_reasons,
        candidate_counter=cand_counter,
        freeze_idx=freeze_idx,
    ):
        factual_full, n_imp = _prepare_gap_covariates(factual_full, past, cols, gap_eff, design)
        acc.gap_imputations += n_imp
        full_horizon = gap_eff + horizon
        cf_items = _sample_cf_futures(
            hist,
            past,
            factual_full,
            factual_target,
            df.index[s - gap_eff : e],
            full_horizon,
            pool,
            met_cols,
            cols,
            design,
            rng,
            acc.low_support,
            s,
            skip_reasons=acc.skip_reasons,
            observed_support_scores=acc.observed_support_scores,
            sampled_draws_meta=acc.sampled_draws_meta,
        )
        if cf_items is None:
            continue
        entry = _PendingAnchor(s, e, gap_eff, (hist, past, factual_full[cols]), cf_items)
        entry_items = 1 + len(cf_items)
        if pending and (
            pending_horizon != full_horizon or pending_items + entry_items > batch_limit
        ):
            _flush()
        pending.append(entry)
        pending_items += entry_items
        pending_horizon = full_horizon
        if not can_batch:
            _flush()
    _flush()
    acc.n_anchors_candidate = cand_counter[0]
    acc.n_anchors_skipped = int(sum(acc.skip_reasons.values()))
    return acc


def build_icn_draw_bank(
    estimator: Any,
    df: pd.DataFrame,
    target: str,
    design: ICNDesign | None = None,
    pipeline: ICLPipeline | None = None,
    met_features: list[str] | None = None,
    schema: str = "chronos",
    pool: MetPool | pd.DataFrame | None = None,
    quantiles: Sequence[float] | None = None,
    past_only_covariates: Sequence[str] | None = None,
) -> ICNDrawBank:
    """Run ICN forward/reverse model passes once and return a reusable :class:`ICNDrawBank`."""
    design = design or ICNDesign()
    if hasattr(estimator, "_check_index"):
        estimator._check_index(df.index)
    cols, met_cols, past_only_cols = _resolve_met_cols(
        estimator, df, target, met_features, past_only_covariates=past_only_covariates
    )
    pipe = (
        pipeline
        if pipeline is not None
        else ChronosICLPipeline(estimator, past_only_cols=past_only_cols)
    )
    req_qs = _resolve_quantile_plan(schema, quantiles, pipe, design).req_qs
    ext_pool = _resolve_ext_pool(pool, met_cols)
    fwd_res, rev_res = _run_directions(
        design.direction,
        df,
        ext_pool,
        _reverse_frame,
        lambda f, p: _one_direction(
            f, target, design, pipe, met_cols, cols, external_pool=p, quantiles=req_qs
        ),
    )
    return ICNDrawBank(
        index=pd.DatetimeIndex(df.index),
        observed=df[target].to_numpy(dtype=float),
        target=target,
        design=design,
        forward=fwd_res,
        reverse=rev_res,
        quantiles=req_qs,
        external_pool=ext_pool is not None,
        schema=schema,
        past_only_cols=tuple(past_only_cols),
    )


def normalise_in_context(
    estimator: Any,
    df: pd.DataFrame,
    target: str,
    design: ICNDesign | None = None,
    pipeline: ICLPipeline | None = None,
    met_features: list[str] | None = None,
    schema: str = "chronos",
    pool: MetPool | pd.DataFrame | None = None,
    quantiles: Sequence[float] | None = None,
    past_only_covariates: Sequence[str] | None = None,
) -> ICNResult:
    """In-context meteorological normalisation of ``target`` in ``df``."""
    return build_icn_draw_bank(
        estimator,
        df,
        target,
        design=design,
        pipeline=pipeline,
        met_features=met_features,
        schema=schema,
        pool=pool,
        quantiles=quantiles,
        past_only_covariates=past_only_covariates,
    ).aggregate()


def _one_direction_multivariate(
    df: pd.DataFrame,
    targets: list[str],
    design: ICNDesign,
    pipeline: MultivariateICLPipeline,
    met_cols: list[str],
    cols: list[str],
    external_pool: MetPool | None = None,
    quantiles: tuple[float, ...] | None = None,
) -> dict[str, _DirResult]:
    """Run joint multivariate ICN in one orientation sharing counterfactual weather draws."""
    n_var, rng = len(targets), np.random.default_rng(design.seed)
    obs_mat = np.stack([df[t].to_numpy(dtype=float) for t in targets], axis=0)
    work_mat = np.stack(
        [_transform_target_values(obs_mat[i], design.log_transform) for i in range(n_var)], axis=0
    )
    pool = external_pool if external_pool is not None else MetPool(df[met_cols], met_cols)
    qplan = _resolve_quantile_plan("chronos", quantiles, pipeline, design, multivariate=True)
    accs = {t: _empty_dir_result(qplan.fan_levels) for t in targets}
    low_support: list[tuple[int, float]] = []
    has_met = bool(met_cols)
    batch_limit = _batch_limit_for(
        pipeline, 1 + (max(1, design.n_resamples) if has_met else 0), True
    )
    pending: list[_PendingAnchor] = []
    pending_items, pending_horizon = 0, None

    def _flush() -> None:
        nonlocal pending, pending_items, pending_horizon
        if not pending:
            return
        flat_items = [item for entry in pending for item in (entry.factual_item, *entry.cf_items)]
        preds_q: np.ndarray | None = None
        if qplan.ask_qs:
            preds_q = np.asarray(
                pipeline.forecast_multivariate_batch(flat_items, cols, targets, qplan.ask_qs),
                dtype=float,
            )
            preds_med = (
                _trapezoidal_quantile_mean(preds_q[:, :, qplan.dist_idx, :], qplan.dist_q_arr)
                if (design.point_estimate == "quantile_mean" and qplan.dist_idx)
                else preds_q[:, :, qplan.i50_ask, :]
            )
        else:
            preds_med = np.asarray(
                pipeline.forecast_multivariate_batch(flat_items, cols, targets, None), dtype=float
            )
        cursor = 0
        for entry in pending:
            n_cf = len(entry.cf_items)
            for vi, tgt in enumerate(targets):
                pred_fact, pred_cf, preds_q_cf, fact_dq, cf_dq = _unpack_anchor_preds(
                    preds_med, preds_q, cursor, n_cf, has_met, design.n_resamples, qplan, var_idx=vi
                )
                if entry.gap_eff > 0:
                    g = entry.gap_eff
                    pred_fact = pred_fact[..., g:]
                    pred_cf = pred_cf[..., g:]
                    preds_q_cf = preds_q_cf[..., g:] if preds_q_cf is not None else None
                    fact_dq = fact_dq[..., g:] if fact_dq is not None else None
                    cf_dq = cf_dq[..., g:] if cf_dq is not None else None
                _record_anchor_draws(
                    accs[tgt],
                    entry.start,
                    entry.end,
                    obs_mat[vi, entry.start : entry.end],
                    work_mat[vi, entry.start : entry.end],
                    pred_fact,
                    pred_cf,
                    preds_q_cf,
                    design,
                    has_met,
                    qplan.fan_idx,
                    pred_fact_dist_q=fact_dq,
                    preds_dist_q_cf=cf_dq,
                    dist_q_arr=qplan.dist_q_arr if qplan.dist_idx else None,
                    lead_offset=entry.gap_eff,
                )
            cursor += 1 + n_cf
        pending, pending_items, pending_horizon = [], 0, None

    cand_counter = [0]
    skip_reasons_mv: dict[str, int] = {}
    obs_support_mv: list[dict[str, Any]] = []
    draw_meta_mv: list[dict[str, Any]] = []
    gap_imp_mv = 0
    freeze_idx = _resolve_freeze_idx(df, design)
    for (
        s,
        e,
        horizon,
        gap_eff,
        past,
        hist,
        factual_full,
        factual_target,
    ) in _iter_anchor_windows(
        df,
        work_mat,
        design,
        skip_reasons=skip_reasons_mv,
        candidate_counter=cand_counter,
        freeze_idx=freeze_idx,
    ):
        factual_full, n_imp = _prepare_gap_covariates(factual_full, past, cols, gap_eff, design)
        gap_imp_mv += n_imp
        full_horizon = gap_eff + horizon
        cf_items = _sample_cf_futures(
            hist,
            past,
            factual_full,
            factual_target,
            df.index[s - gap_eff : e],
            full_horizon,
            pool,
            met_cols,
            cols,
            design,
            rng,
            low_support,
            s,
            skip_reasons=skip_reasons_mv,
            observed_support_scores=obs_support_mv,
            sampled_draws_meta=draw_meta_mv,
        )
        if cf_items is None:
            continue
        entry = _PendingAnchor(s, e, gap_eff, (hist, past, factual_full[cols]), cf_items)
        entry_items = 1 + len(cf_items)
        if pending and (
            pending_horizon != full_horizon or pending_items + entry_items > batch_limit
        ):
            _flush()
        pending.append(entry)
        pending_items += entry_items
        pending_horizon = full_horizon
    _flush()
    for tgt in targets:
        accs[tgt].low_support.extend(low_support)
        accs[tgt].n_anchors_candidate = cand_counter[0]
        accs[tgt].n_anchors_skipped = int(sum(skip_reasons_mv.values()))
        accs[tgt].skip_reasons = dict(skip_reasons_mv)
        accs[tgt].observed_support_scores = list(obs_support_mv)
        accs[tgt].sampled_draws_meta = list(draw_meta_mv)
        accs[tgt].gap_imputations = gap_imp_mv
    return accs


def normalise_in_context_multivariate(
    estimator: Any,
    df: pd.DataFrame,
    targets: Sequence[str],
    design: ICNDesign | None = None,
    pipeline: MultivariateICLPipeline | None = None,
    met_features: list[str] | None = None,
    schema: str = "chronos",
    pool: MetPool | pd.DataFrame | None = None,
    quantiles: Sequence[float] | None = None,
    past_only_covariates: Sequence[str] | None = None,
) -> dict[str, ICNResult]:
    """Joint multivariate ICN over co-varying pollutants sharing weather draws."""
    target_list = list(dict.fromkeys(str(t) for t in targets))
    if not target_list:
        raise ValueError("targets must contain at least one target column")
    missing = [t for t in target_list if t not in df.columns]
    if missing:
        raise KeyError(f"target columns absent from frame: {missing}")
    design = design or ICNDesign()
    if hasattr(estimator, "_check_index"):
        estimator._check_index(df.index)
    cols, met_cols, past_only_cols = _resolve_met_cols(
        estimator, df, target_list, met_features, past_only_covariates=past_only_covariates
    )
    pipe: MultivariateICLPipeline = (
        pipeline
        if pipeline is not None
        else ChronosMultivariateICLPipeline(estimator, past_only_cols=past_only_cols)
    )
    if not hasattr(pipe, "forecast_multivariate_batch"):
        raise TypeError(
            f"pipeline {type(pipe).__name__} does not implement forecast_multivariate_batch"
        )
    req_qs = _resolve_quantile_plan(schema, quantiles, pipe, design, multivariate=True).req_qs
    ext_pool = _resolve_ext_pool(pool, met_cols)
    fwd_map, rev_map = _run_directions(
        design.direction,
        df,
        ext_pool,
        _reverse_frame,
        lambda f, p: _one_direction_multivariate(
            f, target_list, design, pipe, met_cols, cols, external_pool=p, quantiles=req_qs
        ),
    )
    idx = pd.DatetimeIndex(df.index)
    return {
        tgt: ICNDrawBank(
            index=idx,
            observed=df[tgt].to_numpy(dtype=float),
            target=tgt,
            design=design,
            forward=fwd_map[tgt] if fwd_map is not None else None,
            reverse=rev_map[tgt] if rev_map is not None else None,
            quantiles=req_qs,
            external_pool=ext_pool is not None,
            schema=schema,
            past_only_cols=tuple(past_only_cols),
        ).aggregate()
        for tgt in target_list
    }


def _one_direction_multisite(
    site_frames: dict[str, pd.DataFrame],
    target: str,
    design: ICNDesign,
    pipeline: ICLPipeline,
    met_cols: list[str],
    cols: list[str],
    external_pool: MetPool | None,
    quantiles: tuple[float, ...] | None,
) -> dict[str, _DirResult]:
    """Execute one orientation across sites, batching co-occurring anchors per slot."""
    qplan = _resolve_quantile_plan("chronos", quantiles, pipeline, design)
    accs = {st: _empty_dir_result(qplan.fan_levels) for st in site_frames}
    has_met = bool(met_cols)
    grouped: dict[tuple[pd.Timestamp, int], list[_PreparedSiteAnchor]] = {}
    for st, df_st in site_frames.items():
        rng = np.random.default_rng(design.seed)
        obs_arr = df_st[target].to_numpy(dtype=float)
        work_arr = _transform_target_values(obs_arr, design.log_transform)
        pool = external_pool if external_pool is not None else MetPool(df_st[met_cols], met_cols)
        cand_counter = [0]
        freeze_idx = _resolve_freeze_idx(df_st, design)
        for (
            s,
            e,
            horizon,
            gap_eff,
            past,
            hist,
            factual_full,
            factual_target,
        ) in _iter_anchor_windows(
            df_st,
            work_arr,
            design,
            skip_reasons=accs[st].skip_reasons,
            candidate_counter=cand_counter,
            freeze_idx=freeze_idx,
        ):
            factual_full, n_imp = _prepare_gap_covariates(factual_full, past, cols, gap_eff, design)
            accs[st].gap_imputations += n_imp
            full_horizon = gap_eff + horizon
            cf_items = _sample_cf_futures(
                hist,
                past,
                factual_full,
                factual_target,
                df_st.index[s - gap_eff : e],
                full_horizon,
                pool,
                met_cols,
                cols,
                design,
                rng,
                accs[st].low_support,
                s,
                skip_reasons=accs[st].skip_reasons,
                observed_support_scores=accs[st].observed_support_scores,
                sampled_draws_meta=accs[st].sampled_draws_meta,
            )
            if cf_items is not None:
                grouped.setdefault((pd.Timestamp(df_st.index[s]), full_horizon), []).append(
                    _PreparedSiteAnchor(
                        st,
                        s,
                        e,
                        gap_eff,
                        obs_arr[s:e],
                        work_arr[s:e],
                        (hist, past, factual_full[cols]),
                        cf_items,
                    )
                )
        accs[st].n_anchors_candidate = cand_counter[0]
        accs[st].n_anchors_skipped = int(sum(accs[st].skip_reasons.values()))
    for group in grouped.values():
        fact_med, fact_q = _run_univariate_batch(
            pipeline,
            [g.factual_item for g in group],
            cols,
            target,
            qplan,
            point_estimate=design.point_estimate,
        )
        cf_med_by_k: list[np.ndarray] = []
        cf_q_by_k: list[np.ndarray] = []
        if has_met:
            for k in range(design.n_resamples):
                k_med, k_q = _run_univariate_batch(
                    pipeline,
                    [g.cf_items[k] for g in group],
                    cols,
                    target,
                    qplan,
                    point_estimate=design.point_estimate,
                )
                cf_med_by_k.append(k_med)
                if k_q is not None:
                    cf_q_by_k.append(k_q)
        for gi, g in enumerate(group):
            pred_fact = fact_med[gi]
            if has_met:
                pred_cf = np.stack([m[gi] for m in cf_med_by_k], axis=0)
                preds_q_cf = (
                    np.stack([qa[gi] for qa in cf_q_by_k], axis=0) if fact_q is not None else None
                )
            else:
                pred_cf = np.repeat(pred_fact[None, :], design.n_resamples, axis=0)
                preds_q_cf = (
                    np.repeat(fact_q[gi][None, :, :], design.n_resamples, axis=0)
                    if fact_q is not None
                    else None
                )
            fact_dq = (
                fact_q[gi, qplan.dist_idx, :] if (fact_q is not None and qplan.dist_idx) else None
            )
            cf_dq = (
                preds_q_cf[:, qplan.dist_idx, :]
                if (preds_q_cf is not None and qplan.dist_idx)
                else None
            )
            if g.gap_eff > 0:
                ge = g.gap_eff
                pred_fact = pred_fact[..., ge:]
                pred_cf = pred_cf[..., ge:]
                preds_q_cf = preds_q_cf[..., ge:] if preds_q_cf is not None else None
                fact_dq = fact_dq[..., ge:] if fact_dq is not None else None
                cf_dq = cf_dq[..., ge:] if cf_dq is not None else None
            _record_anchor_draws(
                accs[g.site],
                g.start,
                g.end,
                g.obs_seg,
                g.z_obs_seg,
                pred_fact,
                pred_cf,
                preds_q_cf,
                design,
                has_met,
                qplan.fan_idx,
                pred_fact_dist_q=fact_dq,
                preds_dist_q_cf=cf_dq,
                dist_q_arr=qplan.dist_q_arr if qplan.dist_idx else None,
                lead_offset=g.gap_eff,
            )
    return accs


def normalise_in_context_multisite(
    estimator: Any,
    frames: Mapping[str, pd.DataFrame],
    target: str,
    design: ICNDesign | None = None,
    pipeline: ICLPipeline | None = None,
    met_features: list[str] | None = None,
    schema: str = "chronos",
    pool: MetPool | pd.DataFrame | None = None,
    quantiles: Sequence[float] | None = None,
    cross_learning: bool = True,
    past_only_covariates: Sequence[str] | None = None,
) -> dict[str, ICNResult]:
    """Run ICN across a station network, optionally sharing cross-site context per slot."""
    if not frames:
        raise ValueError("frames is empty; nothing to normalise")
    names = [str(k) for k in frames]
    site_frames = {str(k): v for k, v in frames.items()}
    design = design or ICNDesign()
    first = site_frames[names[0]]
    if target not in first.columns:
        raise KeyError(f"site {names[0]!r} has no column {target!r}")
    if hasattr(estimator, "_check_index"):
        estimator._check_index(first.index)
    cols, met_cols, past_only_cols = _resolve_met_cols(
        estimator, first, target, met_features, past_only_covariates=past_only_covariates
    )
    need_cols = list(dict.fromkeys([target, *cols, *met_cols, *past_only_cols]))
    for name in names:
        df_st = site_frames[name]
        if target not in df_st.columns:
            raise KeyError(f"site {name!r} has no column {target!r}")
        if hasattr(estimator, "_check_index"):
            estimator._check_index(df_st.index)
        missing = [c for c in need_cols if c not in df_st.columns]
        if missing:
            raise KeyError(f"site {name!r} is missing columns {missing}")
    if not cross_learning:
        return {
            name: normalise_in_context(
                estimator,
                site_frames[name],
                target,
                design=design,
                pipeline=pipeline,
                met_features=met_cols,
                schema=schema,
                pool=pool,
                quantiles=quantiles,
                past_only_covariates=past_only_cols,
            )
            for name in names
        }
    pipe = (
        pipeline
        if pipeline is not None
        else ChronosICLPipeline(estimator, cross_learning=True, past_only_cols=past_only_cols)
    )
    req_qs = _resolve_quantile_plan(schema, quantiles, pipe, design).req_qs
    ext_pool = _resolve_ext_pool(pool, met_cols)
    fwd_map, rev_map = _run_directions(
        design.direction,
        site_frames,
        ext_pool,
        lambda fm: {k: _reverse_frame(v) for k, v in fm.items()},
        lambda fm, p: _one_direction_multisite(fm, target, design, pipe, met_cols, cols, p, req_qs),
    )
    return {
        name: ICNDrawBank(
            index=pd.DatetimeIndex(site_frames[name].index),
            observed=site_frames[name][target].to_numpy(dtype=float),
            target=target,
            design=design,
            forward=fwd_map[name] if fwd_map is not None else None,
            reverse=rev_map[name] if rev_map is not None else None,
            quantiles=req_qs,
            external_pool=ext_pool is not None,
            schema=schema,
            past_only_cols=tuple(past_only_cols),
        ).aggregate()
        for name in names
    }
