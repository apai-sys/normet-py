"""Second-tier WorldModel / Chronos zero-shot decomposition adapters and MC coalition fallback."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError
from ..utils.prepare import process_date
from ._decompose_core import (
    DecomposeConfig,
    _align_date_values,
    _attribute,
    _attribution_method,
    _attribution_plan,
    _met_result,
    _prepare_date_aligner,
)
from .normalise import (
    _draw_sample_indices,
    _is_time_feature,
    _mc_seeds,
    _prepare_resample_context,
)


def _decompose_world_model(
    df: pd.DataFrame, model: object | None, cfg: DecomposeConfig
) -> pd.DataFrame:
    from ..world_model._common import _ensure_datetime_frame
    from ..world_model.latent_wm import SeparableWorldModel, WorldModelConfig, fit_world_model
    from .normalise import _is_time_feature

    log = sys.modules["normet.analysis.decomposition"].log

    if cfg.method not in ("emission", "meteorology"):
        raise ConfigError(
            f"Unsupported decomposition method: '{cfg.method}'. Must be one of 'emission' or 'meteorology'."
        )
    attr_opts = (cfg.groups, cfg.attribution, cfg.n_permutations)
    if cfg.method == "meteorology":
        _attribution_method(cfg)
    elif any(o is not None for o in attr_opts):
        raise ConfigError(
            "`groups`, `n_permutations` and `attribution` apply to the meteorological decomposition (decom_met)."
        )

    df_s = _ensure_datetime_frame(df)
    if isinstance(model, SeparableWorldModel):
        wm = model
    else:
        target_col = cfg.target if cfg.target in df_s.columns else "value"
        met_cols = [
            c for c in (cfg.covariates or []) if not _is_time_feature(c) and c in df_s.columns
        ]
        wm = fit_world_model(
            df_s,
            target_cols=[target_col],
            met_cols=met_cols,
            config=WorldModelConfig(**(cfg.model_config or {}), seed=int(cfg.seed)),
        )
    if len(wm._species) != 1:
        raise ConfigError(
            f"`decompose` needs a world model of one species; this one has {wm._species}."
        )

    paired = wm.normalise(df_s, paired=True, method="exact")
    result = pd.DataFrame({"observed": paired.df["observed"].to_numpy(float)}, index=df_s.index)
    emi_total = paired.df["normalised"].to_numpy(dtype=float)
    X_met, X_met_raw = wm._build_met_features(df_s, fit_state=False)
    base, met = wm._predict_latent_components(
        wm._calendar_basis(pd.DatetimeIndex(df_s.index)), X_met, X_met_raw
    )
    # Hours with missing met carry no weather effect: out of the pools, NaN in the split.
    no_met = ~wm._met_observed(df_s)
    met[no_met] = np.nan
    # Under a seasonal met response the record's weather is integrated at each
    # row's own phase, so the pools below become functions of the phase.
    season = bool(getattr(wm, "_season_on", False))
    phase = wm._frame_phase(df_s) if season else None
    if season:
        met_parts = wm._met_effect_parts(
            wm._build_met_features(df_s, fit_state=False, base_only=True)[0]
        )
        for part in met_parts:
            part[no_met] = np.nan

    def _pool(
        fixed: np.ndarray, parts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    ) -> Any:
        """The pool ``met + fixed``, or its phase-dependent form under a seasonal response."""
        if not season:
            return met + fixed if parts is None else fixed
        use = met_parts if parts is None else parts
        return lambda tau, f=fixed, u=use: wm._at_phase(u, tau) + f

    if cfg.method == "emission":
        calendar_only = (
            wm.normalise(df_s, paired=False, method="exact").df["normalised"].to_numpy(dtype=float)
        )
        terms = wm._calendar_terms(df_s)
        span_days = float((wm._cal_basis or {}).get("span_days", np.inf))
        if "day_julian" in terms and span_days < 360.0:
            log.warning(
                "The model was fitted on %.0f days: below a year its trend (date_unix) and annual cycle (day_julian) cannot be told apart, so read their sum.",
                span_days,
            )
        names = list(terms)
        free = sum((terms[n] for n in names), np.zeros_like(met))
        emi_base = float(np.nanmean(wm._quadrature_mean(base - free, _pool(free), phase=phase)))
        previous: float | np.ndarray = emi_base
        for i, name in enumerate(names):
            free = sum((terms[n] for n in names[i + 1 :]), np.zeros_like(met))
            current = (
                calendar_only
                if i == len(names) - 1
                else wm._quadrature_mean(base - free, _pool(free), phase=phase)
            )
            result[name], previous = current - previous, current
        result["emi_total"], result["emi_noise"], result["emi_base"] = (
            emi_total,
            emi_total - calendar_only,
            emi_base,
        )
    else:
        met_terms = wm._met_terms(df_s)
        term_parts = wm._met_term_parts(df_s) if season else None
        if met_terms is None:
            if any(o is not None for o in (*attr_opts, cfg.variable_order)):
                raise ConfigError(
                    "This world model's meteorological term is not a sum over single variables, so it cannot be attributed to them."
                )
            log.warning(
                "This world model's meteorological term is not a sum over single variables; only the weather's total is reported."
            )
            met_terms = {}
        for part in (*met_terms.values(), *(a for ps in (term_parts or {}).values() for a in ps)):
            part[no_met] = np.nan
        contributions: dict[str, np.ndarray] = {}
        if met_terms:
            ranked = sorted(met_terms, key=lambda c: -float(np.nanstd(met_terms[c])))
            players, how = _attribution_plan(ranked, cfg, default_order=list)
            observed = paired.df[["observed"]].to_numpy(dtype=float)
            latent = np.full_like(base, np.nan)
            finite = np.isfinite(observed[:, 0])
            latent[finite] = wm.encode(observed[finite])
            anchor = base + (latent - (base + met))
            carried = np.where(finite, np.nan_to_num(wm.shortfall(observed)[:, 0], nan=0.0), np.nan)
            clamp_nonneg = wm._has_bg() or bool(getattr(wm, "_nonneg_targets", True))

            def _with_shortfall(q_mean: np.ndarray) -> np.ndarray:
                vals = q_mean + carried
                if clamp_nonneg:
                    vals = np.where(np.isnan(vals), np.nan, np.maximum(0.0, vals))
                return vals

            def value_of(resample: list[str]) -> np.ndarray:
                if len(resample) == len(met_terms):
                    return emi_total
                pool = sum((met_terms[c] for c in resample), np.zeros_like(met))
                if not season or term_parts is None:
                    return _with_shortfall(wm._quadrature_mean(anchor + (met - pool), pool))
                pa, pb, pc = (
                    np.sum([term_parts[c][k] for c in resample], axis=0) for k in range(3)
                )
                return _with_shortfall(
                    wm._quadrature_mean(
                        anchor + (met - pool), _pool(np.zeros_like(met), (pa, pb, pc)), phase=phase
                    )
                )

            emi_total, contributions = _attribute(
                players,
                value_of,
                method=how,
                n_permutations=cfg.n_permutations,
                seed=cfg.seed,
                verbose=cfg.verbose,
            )
        result = _met_result(result, emi_total, contributions)

    result.attrs["method"] = "world_model_exact"
    result.attrs["separability_gain"] = paired.separability_gain
    return result


def _decom_met_zero_shot(
    df: pd.DataFrame, model: object | None, cfg: DecomposeConfig
) -> pd.DataFrame:
    from ..foundation import (
        ChronosEstimator,
        MetPool,
        add_calendar_covariates,
        resolve_chronos_run_spec,
        to_indexed_frame,
    )

    if cfg.target is None:
        raise DataError("`target` must be provided.")
    work = process_date(df.copy()) if "date" not in df.columns else df.copy()
    work = work[work["date"].notna()].sort_values("date").reset_index(drop=True)
    if cfg.target not in work.columns:
        raise DataError(f"`df` does not contain the target column '{cfg.target}'.")
    observed = work[cfg.target].to_numpy()
    if cfg.target != "value":
        work = work.rename(columns={cfg.target: "value"})
    met = [c for c in (cfg.covariates or []) if not _is_time_feature(c) and c in work.columns]
    if not met:
        raise ConfigError(
            "the chronos backend needs meteorological covariates to decompose: pass covariates, excluding time variables"
        )

    spec, runtime = resolve_chronos_run_spec(
        default_method="deweather",
        model_config=cfg.model_config,
        covariates=met,
        variables_resample=met,
        n_samples=cfg.n_samples,
        seed=cfg.seed,
        resample_df=cfg.resample_df,
        estimator=model if isinstance(model, ChronosEstimator) else None,
    )
    method_mode = spec.method
    estimate = spec.estimate
    model_path = runtime["model_path"]
    custom_pipeline = runtime["pipeline"]
    pool_obj = runtime["pool_obj"]

    refuse_names = (
        ("resample_pools", "conditional_on", "stratify_by", "conditional_k")
        if method_mode == "icn"
        else ("resample_df", "resample_pools", "conditional_on", "stratify_by", "conditional_k")
    )
    refused = [n for n in refuse_names if getattr(cfg, n) is not None]
    if cfg.return_uncertainty:
        refused.append("return_uncertainty")
    if cfg.scale != "additive":
        refused.append(f"scale={cfg.scale!r}")
    if refused:
        raise ConfigError(f"{', '.join(refused)} not available on the chronos backend.")
    _attribution_method(cfg)

    indexed = to_indexed_frame(work)
    est = runtime["estimator"]
    if est is None:
        if model_path is not None:
            est = ChronosEstimator.load(model_path, device=spec.device)
            if est.met_covariates is None:
                est.met_covariates = list(met)
        else:
            est = ChronosEstimator(met_covariates=met, **spec.estimator_kwargs)
            if custom_pipeline is None:
                est._load_pipeline()
    est._check_index(indexed.index)

    players, method = _attribution_plan(
        met, cfg, default_order=lambda feats: _rank_by_sensitivity(est, indexed, feats, cfg)
    )
    result = pd.DataFrame({"observed": observed}, index=pd.DatetimeIndex(work["date"], name="date"))
    ext_pool: MetPool | None = None
    indexed_icn: pd.DataFrame | None = None
    if method_mode == "icn":
        indexed_icn = add_calendar_covariates(indexed)
        if pool_obj is not None:
            if isinstance(pool_obj, MetPool):
                ext_pool = pool_obj
            else:
                rw = pool_obj.copy()
                if not isinstance(rw.index, pd.DatetimeIndex) and "date" not in rw.columns:
                    rw = process_date(rw)
                ext_pool = MetPool.from_frame(to_indexed_frame(rw), met)

    def value_of(resample: list[str]) -> np.ndarray:
        if method_mode == "icn":
            assert indexed_icn is not None
            return (
                est.normalise_in_context(
                    indexed_icn,
                    "value",
                    design=spec.design,
                    pipeline=custom_pipeline,
                    met_features=resample,
                    pool=ext_pool,
                    past_only_covariates=spec.past_only_covariates or None,
                )
                .to_normet_frame(estimate=estimate)["normalised"]
                .reindex(result.index)
                .to_numpy()
            )
        return (
            est.deweather(
                indexed,
                "value",
                met_features=resample,
                n_samples=spec.n_samples,
                quantiles=(0.5,),
                random_state=spec.seed,
                schema="normet",
                intervene=spec.intervene,
                head=spec.head,
                point_estimate=spec.point_estimate,
                burn_in=spec.burn_in,
                min_context=spec.min_context,
            )["normalised"]
            .reindex(result.index)
            .to_numpy()
        )

    emi_total, contributions = _attribute(
        players,
        value_of,
        method=method,
        n_permutations=cfg.n_permutations,
        seed=cfg.seed,
        verbose=cfg.verbose,
    )
    return _met_result(
        result, emi_total, contributions, include_diagnostics=cfg.include_diagnostics
    )


def _rank_by_sensitivity(
    est: Any, indexed: pd.DataFrame, met: list[str], cfg: DecomposeConfig
) -> list[str]:
    log = sys.modules["normet.analysis.decomposition"].log
    horizon, n_ctx = est.prediction_length, est.context_length
    if len(indexed) <= n_ctx + horizon:
        log.warning(
            "only %d rows: need more than %d to rank features by covariate sensitivity; given covariate order is kept.",
            len(indexed),
            n_ctx + horizon,
        )
        return met
    target = indexed["value"].to_numpy(dtype=float)
    valid_anchors = [
        indexed.index[i]
        for i in range(n_ctx, len(indexed) - horizon + 1)
        if est._context_coverage(target[i - n_ctx : i]) >= est.min_context_coverage
    ]
    if not valid_anchors:
        log.warning(
            "no %d-h context has %.0f%% observed to rank features by sensitivity; given covariate order is kept.",
            n_ctx,
            100 * est.min_context_coverage,
        )
        return met
    k_anc = max(1, int(cfg.n_sensitivity_anchors))
    anchors = (
        [valid_anchors[-1]]
        if k_anc == 1 or len(valid_anchors) == 1
        else [
            valid_anchors[int(i)]
            for i in np.linspace(
                0, len(valid_anchors) - 1, min(k_anc, len(valid_anchors)), dtype=int
            )
        ]
    )
    scores = {
        feat: float(
            np.mean(
                [
                    float(
                        est.covariate_sensitivity(
                            indexed,
                            "value",
                            anchor=a,
                            horizon=horizon,
                            met_features=[feat],
                            random_state=cfg.seed,
                        )["mean_abs_shift"]
                    )
                    for a in anchors
                ]
            )
        )
        for feat in met
    }
    return sorted(met, key=lambda f: scores[f], reverse=not cfg.importance_ascending)


def _build_fused_coalition_evaluator(
    df_work: pd.DataFrame,
    model: object,
    feat_sorted: list[str],
    all_resample_vars: list[str],
    cfg: DecomposeConfig,
    target_index: pd.Index,
    *,
    norm_log_flag: bool,
    is_mult: bool,
    is_log_space: bool,
    n_cores_eff: int,
) -> Callable[[list[str]], np.ndarray]:
    """Precompute Common-Random-Number pool draw plans once across all coalitions."""
    _, df_checked, _, _, _, df_strata, pool_strata_map, draws_all = _prepare_resample_context(
        df_work,
        feat_sorted,
        all_resample_vars,
        resample_df=cfg.resample_df,
        resample_pools=cfg.resample_pools,
        conditional_on=cfg.conditional_on,
        stratify_by=cfg.stratify_by,
    )
    n_samples, n_rows = int(cfg.n_samples or 300), len(df_checked)
    random_seeds = _mc_seeds(cfg.seed, n_samples)
    eff_batch_size = int(
        max(
            1,
            min(
                (400 * 1024**2) // max(int(df_checked.memory_usage(deep=True).sum()), 1), n_samples
            ),
        )
    )
    seeds_batched = [
        random_seeds[i : i + eff_batch_size] for i in range(0, n_samples, eff_batch_size)
    ]
    dates_idx, dates_unique, order_dates, sorted_idx = _prepare_date_aligner(
        df_checked["date"].to_numpy()
    )

    stream_specs = [(list(cols), pool[cols].to_numpy(), stream) for stream, cols, pool in draws_all]
    batch_draw_idx: list[list[np.ndarray]] = []
    sample_offset = 0
    cycle_cache: dict[tuple[Any, ...], Any] = {}
    for batch_seeds in seeds_batched:
        b_size = len(batch_seeds)
        positions = list(range(sample_offset, sample_offset + b_size))
        sample_offset += b_size
        plans = []
        for _cols, values, stream in stream_specs:
            p_strata, idx = pool_strata_map.get(stream), np.empty((b_size, n_rows), dtype=np.int64)
            for i, (s, pos) in enumerate(zip(batch_seeds, positions, strict=True)):
                idx[i] = _draw_sample_indices(
                    stream,
                    int(s),
                    base_seed=cfg.seed,
                    sample_pos=int(pos),
                    n_pool=len(values),
                    n_rows=n_rows,
                    replace=True,
                    df_strata=df_strata,
                    p_strata=p_strata,
                    cycle_cache=cycle_cache,
                    sampling=cfg.sampling,
                )
            plans.append(idx)
        batch_draw_idx.append(plans)

    zero_pass_cache: np.ndarray | None = None
    ml_predict = sys.modules["normet.analysis.decomposition"].ml_predict

    def _eval_coalition(resample: list[str]) -> np.ndarray:
        nonlocal zero_pass_cache
        if not resample:
            if zero_pass_cache is None:
                vals_zero = (
                    pd.Series(
                        ml_predict(model, df_checked, num_threads=n_cores_eff), index=dates_idx
                    )
                    .groupby(level=0)
                    .mean()
                    .reindex(target_index)
                    .to_numpy(dtype=float)
                )
                if norm_log_flag:
                    vals_zero = np.maximum(np.expm1(vals_zero), 0.0)
                zero_pass_cache = (
                    (
                        np.maximum(vals_zero, 0.0)
                        if is_log_space
                        else np.log1p(np.maximum(vals_zero, 0.0))
                    )
                    if is_mult
                    else vals_zero
                )
            return zero_pass_cache
        res_set, sum_norm, n_completed = set(resample), np.zeros(n_rows, dtype=np.float64), 0
        for b_idx, batch_seeds in enumerate(seeds_batched):
            b_size = len(batch_seeds)
            parts: dict[str, np.ndarray] = {
                c: np.tile(df_checked[c].to_numpy(), b_size)
                for c in df_checked.columns
                if c not in res_set
            }
            for s_idx, (cols, values, _stream) in enumerate(stream_specs):
                if needed := [j for j, c in enumerate(cols) if c in res_set]:
                    picked = values[batch_draw_idx[b_idx][s_idx].ravel()]
                    for j in needed:
                        parts[cols[j]] = picked[:, j]
            for c in df_checked.columns:
                if c not in parts:
                    parts[c] = np.tile(df_checked[c].to_numpy(), b_size)
            sum_norm += (
                ml_predict(
                    model,
                    pd.DataFrame({c: parts[c] for c in df_checked.columns}),
                    num_threads=n_cores_eff,
                )
                .reshape(b_size, n_rows)
                .sum(axis=0)
            )
            n_completed += b_size
        return _align_date_values(
            sum_norm / float(n_completed),
            dates_idx,
            target_index,
            dates_unique=dates_unique,
            order_dates=order_dates,
            sorted_idx=sorted_idx,
            norm_log_flag=norm_log_flag,
            is_mult=is_mult,
            is_log_space=is_log_space,
        )

    return _eval_coalition
