"""Split a normalised series into emission- and meteorology-driven components.

First-tier game-theoretic attribution (:func:`decom_emi_shapley`,
:func:`decom_met` with Shapley / TreeSHAP, :func:`shapley_interactions`) and
the unified :func:`decompose` entry point live here; WorldModel / Chronos
adapters and cross-fitted / TreeSHAP diagnostics live in private submodules
and are re-exported seamlessly.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError, ModelError
from ..model.engines import engine_for, resolve_n_samples
from ..model.engines import fit_regression as build_model
from ..model.predict import ml_predict
from ..model.train import train_model  # noqa: F401
from ..utils import progress
from ..utils.features import extract_features, model_feature_names  # noqa: F401
from ..utils.logging import get_logger
from ..utils.prepare import log1p_target, process_date
from ._decompose_adapters import (  # noqa: F401
    _build_fused_coalition_evaluator,
    _decom_met_zero_shot,
    _decompose_world_model,
    _rank_by_sensitivity,
)
from ._decompose_core import (  # noqa: F401
    _INTERACTION_SUMMARY_COLUMNS,
    _MET_RESULT_COLUMNS,
    _SHAPLEY_EXACT_MAX,
    _TIME_SCALE_RANK,
    _TIME_VARS,
    MET_PHYSICAL_GROUPS,
    DecomposeConfig,
    ShapleyInteractionResult,
    _align_date_values,
    _attribute,
    _attribute_core,
    _attribution_method,
    _attribution_plan,
    _compute_interaction_indices,
    _date_result_frame,
    _derive_extra_time_vars,
    _effective_cores,
    _ensure_time_vars,
    _exact_shapley_planned,
    _lmdi_weight,
    _log_decomposition_progress,
    _mc_se,
    _mean_series,
    _met_result,
    _ordered_time_features,
    _planned_coalitions,
    _Player,
    _players_from_groups,
    _prefetch_coalitions,
    _prepare_date_aligner,
    _resolve_config,
    _step_stratify_by,
    _validate_shared_options,
    suggest_met_groups,
)
from ._decompose_diagnostics import (  # noqa: F401
    _impute_from_train,
    _predict_tree_contrib,
    compare_attributions,
    cross_fit_decompose,
    decom_met_treeshap,
    summarize_attribution,
)
from ._resampling import _drop_unseen_gaps
from .normalise import (
    _apply_conditional_filter,
    _cycle_factor,
    _is_time_feature,
    normalise,
)

__all__ = [
    "DecomposeConfig",
    "MET_PHYSICAL_GROUPS",
    "ShapleyInteractionResult",
    "compare_attributions",
    "cross_fit_decompose",
    "decom_emi",
    "decom_emi_shapley",
    "decom_met",
    "decom_met_treeshap",
    "decompose",
    "long_term_series",
    "shapley_interactions",
    "suggest_met_groups",
    "summarize_attribution",
]

_DEFAULT_NORMALISE = normalise
log = get_logger(__name__)


def decompose(
    df: pd.DataFrame,
    model: object | None = None,
    *,
    config: DecomposeConfig | None = None,
    method: str | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """High-level wrapper for emission or meteorological time series decomposition."""
    if config is None:
        _cfg = _resolve_config(**kwargs)
        if method is not None:
            _cfg.method = method
    else:
        _cfg = _resolve_config(config=config, method=method, **kwargs)
    _cfg.n_samples = resolve_n_samples(_cfg.n_samples, _cfg.backend)

    if df is None:
        raise DataError("`df` must be provided.")
    if _cfg.target is None:
        raise DataError("`target` must be provided.")
    if model is None and _cfg.covariates is None:
        raise ConfigError("Either `model` or `covariates` must be provided.")
    if model is None and _cfg.backend is None:
        raise ConfigError("When training a model, `backend` must be specified.")

    engine = engine_for(_cfg.backend, model)
    if engine.name == "world_model":
        return _decompose_world_model(df=df, model=model, cfg=_cfg)
    if engine.name == "icn":
        if _cfg.method == "emission":
            raise ConfigError(
                "method='emission' is not available on the chronos backend; use method='meteorology' or an AutoML backend."
            )
        if _cfg.method == "meteorology":
            return _decom_met_zero_shot(df=df, model=model, cfg=_cfg)
    if engine.name != "tree":
        raise ConfigError(f"Unsupported decomposition method: {_cfg.method!r} for {engine.name}.")
    if _cfg.method == "emission":
        return decom_emi(df=df, model=model, config=_cfg)
    if _cfg.method == "meteorology":
        return decom_met(df=df, model=model, config=_cfg)
    raise ConfigError(
        f"Unsupported decomposition method: '{_cfg.method}'. Must be one of 'emission' or 'meteorology'."
    )


def long_term_series(frame: pd.DataFrame) -> pd.Series:
    """Return an emission decomposition's separated long-term level (``date_unix + emi_base``)."""
    for col in ("date_unix", "emi_base"):
        if col not in frame.columns:
            raise DataError(f"the table has no {col!r} column")
    s = (frame["date_unix"] + frame["emi_base"]).copy()
    if isinstance(frame.index, pd.DatetimeIndex):
        s.index = frame.index
    elif "date" in frame.columns:
        s.index = pd.to_datetime(frame["date"], errors="coerce")
    s.name = "long-term trend (separated)"
    return s


def _prepare_decomposition_frame(
    df: pd.DataFrame | None,
    cfg: DecomposeConfig,
    *,
    model: object | None,
    drop_na_target: bool,
    sort_by_importance: bool,
) -> tuple[pd.DataFrame, object, list[str], np.ndarray, bool]:
    if df is None:
        raise DataError("`df` must be provided.")
    if cfg.target is None:
        raise DataError("`target` (target column name) must be provided.")
    if model is None and cfg.covariates is None:
        raise ConfigError("Either `model` or `covariates` must be provided.")
    if model is None and cfg.backend is None:
        raise ConfigError("When training a model, `backend` must be specified.")

    work = process_date(df.copy()) if "date" not in df.columns else df.copy()
    if "date" not in work.columns:
        raise DataError("Could not find or create a 'date' column.")
    if cfg.target not in work.columns:
        raise DataError(f"`df` does not contain the target column '{cfg.target}'.")
    if cfg.target != "value":
        work = work.rename(columns={cfg.target: "value"})
    work = (
        work.loc[
            work["date"].notna() & work["value"].notna() if drop_na_target else work["date"].notna()
        ]
        .sort_values("date")
        .reset_index(drop=True)
    )

    is_log_space = bool(cfg.log_transform)
    observed_raw = work["value"].to_numpy(dtype=float)
    observed_conc = (
        np.maximum(np.expm1(observed_raw), 0.0) if cfg.log_transform else observed_raw.copy()
    )
    if cfg.covariates:
        work = _ensure_time_vars(work, cfg.covariates, cfg.verbose)

    if model is None:
        if cfg.covariates is None:
            raise ValueError("covariates must be provided")
        if cfg.scale == "multiplicative" and not is_log_space:
            if (work["value"].to_numpy(dtype=float) < 0.0).any():
                raise DataError("Cannot apply scale='multiplicative' with negative target values.")
            work, is_log_space = log1p_target(work, "value"), True
        work, model = build_model(
            df=work,
            target="value",
            backend=cfg.backend or "flaml",
            covariates=cfg.covariates,
            split_method=cfg.split_method,
            train_fraction=cfg.train_fraction,
            model_config=cfg.model_config,
            seed=cfg.seed,
            n_cores=cfg.n_cores,
            verbose=cfg.verbose,
            cache=cfg.cache,
        )
        obs_after = work["value"].to_numpy(dtype=float)
        observed_conc = np.maximum(np.expm1(obs_after), 0.0) if is_log_space else obs_after.copy()

    try:
        feats = [
            str(c)
            for c in (
                extract_features(model, importance_ascending=cfg.importance_ascending)
                if sort_by_importance
                else extract_features(model)
            )
        ]
    except Exception as exc:
        if not cfg.covariates:
            raise ModelError("Cannot infer model features; please provide `covariates`.") from exc
        feats = [str(c) for c in cfg.covariates]
    work = _ensure_time_vars(work, feats, cfg.verbose)
    if not (feats := [f for f in feats if f in work.columns]):
        raise DataError("No valid model features found in `df`.")
    if cfg.resample_df is not None:
        # Once here, so the closed-form, Rust and sampled paths all read the same pool.
        cfg.resample_df = _drop_unseen_gaps(
            cfg.resample_df,
            [f for f in feats if f != "value"],
            work,
            replace=True,
            label="`resample_df`",
        )
    return work, model, feats, observed_conc, is_log_space


def _can_use_analytic_base(
    model: object, cfg: DecomposeConfig, model_feats: Sequence[str], resample_vars: Sequence[str]
) -> bool:
    if (
        not callable(getattr(model, "predict", None))
        or _step_stratify_by(cfg.stratify_by, resample_vars) is not None
    ):
        return False
    if cfg.resample_pools:
        feat_set = set(model_feats)
        if any(
            isinstance(p, pd.DataFrame) and (set(p.columns) & feat_set)
            for p in cfg.resample_pools.values()
        ):
            return False
    return True


def _analytic_base_value(
    df_work: pd.DataFrame,
    model: object,
    cfg: DecomposeConfig,
    *,
    is_log_space: bool,
    n_cores_eff: int,
    n_rows: int,
) -> np.ndarray:
    base_pool = df_work if cfg.resample_df is None else cfg.resample_df.copy()
    if cfg.conditional_on:
        base_pool = _apply_conditional_filter(base_pool, cfg.conditional_on)
        if base_pool.empty:
            raise DataError("`conditional_on` filter left no rows in the resample pool.")
    mean_pred = float(np.nanmean(ml_predict(model, base_pool, num_threads=n_cores_eff)))
    scalar = (
        (max(mean_pred, 0.0) if is_log_space else float(np.log1p(max(mean_pred, 0.0))))
        if cfg.scale == "multiplicative"
        else (max(float(np.expm1(mean_pred)), 0.0) if cfg.log_transform else mean_pred)
    )
    return np.full(n_rows, scalar, dtype=float)


def _normet_draws_array(
    df_norm: pd.DataFrame, target_index: pd.Index, *, want_draws: bool
) -> np.ndarray:
    aligned = df_norm.reindex(target_index)
    if not want_draws:
        if "normalised" not in aligned.columns:
            raise ModelError(
                "`normalise` must return a DataFrame with column 'normalised' when aggregate=True."
            )
        return aligned["normalised"].to_numpy(dtype=float)
    if not (seed_cols := [c for c in aligned.columns if c != "observed"]):
        raise ModelError("`normalise` with aggregate=False returned no sample columns.")
    return aligned[seed_cols].to_numpy(dtype=float).reshape(len(target_index), -1)


def _try_rust_prep(
    model: object, df_work: pd.DataFrame, cfg: DecomposeConfig
) -> tuple[Any, np.ndarray, np.ndarray] | None:
    if not (
        normalise is _DEFAULT_NORMALISE
        and cfg.normalise_method in ("auto", "fast", "exact")
        and cfg.resample_pools is None
        and cfg.conditional_on is None
        and cfg.stratify_by is None
        and cfg.conditional_k is None
        and cfg.cache is None
    ):
        return None
    from ..core.rust_accel import extract_tree_ensemble, load_rust

    # Compiling the ensemble is pure Python, so check for the kernel itself, as
    # rolling and pdp do: without the extension, take the Python paths instead
    # of building a context whose calls can only fail.
    if load_rust() is None or (ens := extract_tree_ensemble(model)) is None:
        return None
    x_mat = ens.prepare_matrix(df_work)
    pool_frame = df_work if cfg.resample_df is None else cfg.resample_df
    w_mat = x_mat if pool_frame is df_work else ens.prepare_matrix(pool_frame)
    return None if (x_mat is None or w_mat is None) else (ens, x_mat, w_mat)


def _decom_normalise(
    df_work: pd.DataFrame,
    model: object,
    covariates: list[str],
    variables_resample: list[str],
    cfg: DecomposeConfig,
    *,
    n_cores_eff: int,
    aggregate: bool = True,
    stratify_by: str | Sequence[str] | None = None,
    log_transform: bool = False,
) -> pd.DataFrame:
    from ..core.rust_accel import extract_tree_ensemble, load_rust

    use_exact_route = (
        aggregate
        and cfg.normalise_method != "mc"
        and normalise is _DEFAULT_NORMALISE
        and load_rust() is not None
        and extract_tree_ensemble(model) is not None
    )
    return normalise(
        df=df_work,
        model=model,
        covariates=covariates,
        variables_resample=variables_resample,
        n_samples=cfg.n_samples,
        replace=True,
        aggregate=aggregate,
        seed=cfg.seed,
        n_cores=n_cores_eff,
        resample_df=cfg.resample_df,
        resample_pools=cfg.resample_pools,
        conditional_on=cfg.conditional_on,
        stratify_by=stratify_by,
        conditional_k=cfg.conditional_k,
        log_transform=log_transform,
        memory_save=False if use_exact_route else cfg.memory_save,
        cache=cfg.cache,
        method=cfg.normalise_method,
        n_strata=cfg.normalise_n_strata,
        n_anchors=cfg.normalise_n_anchors,
        sampling="iid" if use_exact_route else cfg.sampling,
    )


def _finalise_emission_scale(
    result: pd.DataFrame,
    component_cols: Sequence[str],
    z_or_c_series: Mapping[str, np.ndarray],
    *,
    base_key: str,
    total_key: str,
    scale: str,
    is_log_space: bool,
    main_effects: Mapping[str, np.ndarray] | None = None,
    pairwise: Mapping[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    raw_base, raw_total = (
        np.asarray(z_or_c_series[base_key], dtype=float),
        np.asarray(z_or_c_series[total_key], dtype=float),
    )
    if scale == "additive":
        base_mean = float(np.mean(raw_base))
        for col in component_cols:
            result[col] = np.asarray(z_or_c_series[col], dtype=float)
        for k, arr in (main_effects or {}).items():
            result[f"{k}_main"] = np.asarray(arr, dtype=float)
        for k, arr in (pairwise or {}).items():
            result[k] = np.asarray(arr, dtype=float)
        result["emi_total"], result["emi_noise"], result["emi_base"] = (
            raw_total,
            raw_base - base_mean,
            base_mean,
        )
        return result

    z_base = np.maximum(raw_base, 0.0) if is_log_space else np.log1p(np.maximum(raw_base, 0.0))
    z_total = np.maximum(raw_total, 0.0) if is_log_space else np.log1p(np.maximum(raw_total, 0.0))
    z_base_mean = float(np.mean(z_base))
    emi_total_c, emi_base_c = (
        np.maximum(np.expm1(z_total), 0.0),
        max(float(np.expm1(z_base_mean)), 0.0),
    )
    w = _lmdi_weight(emi_total_c, np.full_like(emi_total_c, emi_base_c))
    result["emi_total"], result["emi_base"], result["emi_noise"] = (
        emi_total_c,
        emi_base_c,
        w * (z_base - z_base_mean),
    )
    for col in component_cols:
        dz = (
            np.asarray(z_or_c_series[col], dtype=float)
            if col in z_or_c_series
            else np.zeros_like(z_total)
        )
        result[col], result[f"{col}_factor"] = w * dz, np.exp(dz)
    for k, arr in (main_effects or {}).items():
        result[f"{k}_main"] = w * np.asarray(arr, dtype=float)
    for k, arr in (pairwise or {}).items():
        result[k] = w * np.asarray(arr, dtype=float)
    return result


def _prepare_emi_run(
    df: pd.DataFrame,
    model: object | None,
    config: DecomposeConfig | None,
    kwargs: dict[str, Any],
    fn_name: str,
) -> tuple[DecomposeConfig, pd.DataFrame, object, list[str], pd.DataFrame, bool]:
    _cfg = _resolve_config(config=config, **kwargs)
    _cfg.n_samples = resolve_n_samples(_cfg.n_samples, _cfg.backend)
    _validate_shared_options(_cfg)
    if _cfg.groups is not None or _cfg.n_permutations is not None or _cfg.attribution is not None:
        raise ConfigError(
            f"`groups`, `n_permutations` and `attribution` apply to the meteorological decomposition (decom_met), not `{fn_name}`."
        )
    df_work, model_out, model_feats, observed_conc, is_log_space = _prepare_decomposition_frame(
        df, _cfg, model=model, drop_na_target=True, sort_by_importance=False
    )
    return (
        _cfg,
        df_work,
        model_out,
        model_feats,
        _date_result_frame(df_work["date"].to_numpy(), observed_conc),
        is_log_space,
    )


def decom_emi(
    df: pd.DataFrame,
    model: object | None = None,
    *,
    config: DecomposeConfig | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Emission-based decomposition sequentially fixing ``base -> date_unix -> day_julian -> weekday -> hour``."""
    _cfg, df_work, model, model_feats, result, is_log_space = _prepare_emi_run(
        df, model, config, kwargs, "decom_emi"
    )
    present_time_vars = ["base"] + _ordered_time_features(model_feats, df_work.columns)
    n_cores_eff, start = _effective_cores(_cfg.n_cores), time.time()
    resample_vars = [v for v in model_feats if v != "value"]
    is_mult = _cfg.scale == "multiplicative"
    norm_log_flag = bool(is_log_space and not is_mult)

    fits: dict[str, np.ndarray] = {}
    if (rust_ctx := _try_rust_prep(model, df_work, _cfg)) is not None:
        from ..core.rust_accel import rust_exact_normalise_multi

        ens, x_mat, w_mat = rust_ctx
        step_masks = np.zeros((len(present_time_vars), len(ens.feature_names)), dtype=np.uint8)
        cur_res = list(resample_vars)
        for idx_s, vfix in enumerate(present_time_vars):
            if vfix != "base":
                cur_res = [v for v in cur_res if v != vfix]
            rset = set(cur_res)
            for j_f, fname in enumerate(ens.feature_names):
                if fname in rset:
                    step_masks[idx_s, j_f] = 1
        if (raw_multi := rust_exact_normalise_multi(ens, x_mat, w_mat, step_masks)) is not None:
            dates_idx, dates_unique, order_dates, sorted_idx = _prepare_date_aligner(
                df_work["date"].to_numpy()
            )
            for idx_s, vfix in enumerate(present_time_vars):
                fits[vfix] = _align_date_values(
                    raw_multi[idx_s],
                    dates_idx,
                    result.index,
                    dates_unique=dates_unique,
                    order_dates=order_dates,
                    sorted_idx=sorted_idx,
                    norm_log_flag=norm_log_flag,
                    is_mult=is_mult,
                    is_log_space=is_log_space,
                )

    if not fits:
        for i, var_to_fix in enumerate(present_time_vars, start=1):
            if var_to_fix != "base":
                resample_vars = [v for v in resample_vars if v != var_to_fix]
            _log_decomposition_progress(_cfg.verbose, start, i, len(present_time_vars), var_to_fix)
            if (
                var_to_fix == "base"
                and _cfg.exact_base
                and _can_use_analytic_base(model, _cfg, model_feats, resample_vars)
            ):
                fits["base"] = _analytic_base_value(
                    df_work,
                    model,
                    _cfg,
                    is_log_space=is_log_space,
                    n_cores_eff=n_cores_eff,
                    n_rows=len(result),
                )
                continue
            with progress.part(i - 1, len(present_time_vars)):
                df_norm = _decom_normalise(
                    df_work,
                    model,
                    model_feats,
                    resample_vars,
                    _cfg,
                    n_cores_eff=n_cores_eff,
                    stratify_by=_step_stratify_by(_cfg.stratify_by, resample_vars),
                    log_transform=norm_log_flag,
                )
            vals = _normet_draws_array(df_norm, result.index, want_draws=False)
            fits[var_to_fix] = (
                (np.maximum(vals, 0.0) if is_log_space else np.log1p(np.maximum(vals, 0.0)))
                if is_mult
                else vals
            )

    series_map: dict[str, np.ndarray] = {
        "__base__": fits["base"],
        "__total__": fits[present_time_vars[-1]],
    }
    lower_fit = fits["base"]
    for var_to_fix in present_time_vars[1:]:
        series_map[var_to_fix], lower_fit = fits[var_to_fix] - lower_fit, fits[var_to_fix]
    return _finalise_emission_scale(
        result,
        present_time_vars[1:],
        series_map,
        base_key="__base__",
        total_key="__total__",
        scale=_cfg.scale,
        is_log_space=True if is_mult else is_log_space,
    )


def decom_emi_shapley(
    df: pd.DataFrame,
    model: object | None = None,
    *,
    config: DecomposeConfig | None = None,
    include_interactions: bool = True,
    exact_base: bool | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Order-independent exact Shapley decomposition over present time-scale components."""
    _cfg, df_work, model, model_feats, result, is_log_space = _prepare_emi_run(
        df, model, config, kwargs, "decom_emi_shapley"
    )
    use_exact_base = bool(_cfg.exact_base) if exact_base is None else bool(exact_base)
    time_players = _ordered_time_features(model_feats, df_work.columns)
    n_cores_eff, is_mult = _effective_cores(_cfg.n_cores), _cfg.scale == "multiplicative"
    norm_log_flag = bool(is_log_space and not is_mult)
    players: list[_Player] = [(t, [t]) for t in time_players]
    met_vars = [v for v in model_feats if v != "value" and v not in time_players]
    met_set = set(met_vars)

    prefetched_emi: dict[frozenset[str], np.ndarray] = {}
    if time_players and (rust_ctx := _try_rust_prep(model, df_work, _cfg)) is not None:
        from ..core.rust_accel import rust_exact_normalise_multi

        ens, x_mat, w_mat = rust_ctx
        k_t = len(time_players)
        if k_t <= _SHAPLEY_EXACT_MAX:
            coal_keys: list[frozenset[str]] = []
            masks = np.zeros((1 << k_t, len(ens.feature_names)), dtype=np.uint8)
            for m_idx in range(1 << k_t):
                rtime = frozenset(time_players[b] for b in range(k_t) if (m_idx >> b) & 1)
                coal_keys.append(rtime)
                rset = met_set | rtime
                for jf, fn in enumerate(ens.feature_names):
                    if fn in rset:
                        masks[m_idx, jf] = 1
            if (raw_multi := rust_exact_normalise_multi(ens, x_mat, w_mat, masks)) is not None:
                dates_idx, dates_unique, order_dates, sorted_idx = _prepare_date_aligner(
                    df_work["date"].to_numpy()
                )
                for m_idx, rtime in enumerate(coal_keys):
                    prefetched_emi[rtime] = _align_date_values(
                        raw_multi[m_idx],
                        dates_idx,
                        result.index,
                        dates_unique=dates_unique,
                        order_dates=order_dates,
                        sorted_idx=sorted_idx,
                        norm_log_flag=norm_log_flag,
                        is_mult=is_mult,
                        is_log_space=is_log_space,
                    )

    fused_emi_eval: Callable[[list[str]], np.ndarray] | None = None
    if (
        not prefetched_emi
        and not _cfg.memory_save
        and _cfg.cache is None
        and _cfg.conditional_k is None
        and _cfg.stratify_by is None
        and int(_cfg.n_samples or 0) > 0
        and normalise is _DEFAULT_NORMALISE
        and callable(getattr(model, "predict", None))
    ):
        fused_emi_eval = _build_fused_coalition_evaluator(
            df_work,
            model,
            model_feats,
            [v for v in model_feats if v != "value"],
            _cfg,
            result.index,
            norm_log_flag=norm_log_flag,
            is_mult=is_mult,
            is_log_space=is_log_space,
            n_cores_eff=n_cores_eff,
        )

    def value_of(resample_time: list[str]) -> np.ndarray:
        rkey = frozenset(resample_time)
        if rkey in prefetched_emi:
            return prefetched_emi[rkey]
        full_res = [v for v in model_feats if v != "value" and (v in met_set or v in rkey)]
        if (
            rkey == frozenset(time_players)
            and use_exact_base
            and _can_use_analytic_base(model, _cfg, model_feats, full_res)
        ):
            return _analytic_base_value(
                df_work,
                model,
                _cfg,
                is_log_space=is_log_space,
                n_cores_eff=n_cores_eff,
                n_rows=len(result),
            )
        if fused_emi_eval is not None:
            return fused_emi_eval(full_res)
        df_norm = _decom_normalise(
            df_work,
            model,
            model_feats,
            full_res,
            _cfg,
            n_cores_eff=n_cores_eff,
            stratify_by=_step_stratify_by(_cfg.stratify_by, full_res),
            log_transform=norm_log_flag,
        )
        vals = _normet_draws_array(df_norm, result.index, want_draws=False)
        return (
            (np.maximum(vals, 0.0) if is_log_space else np.log1p(np.maximum(vals, 0.0)))
            if is_mult
            else vals
        )

    raw_base, phi, coal_vals, _ = _attribute_core(
        players,
        value_of,
        method="shapley",
        n_permutations=None,
        seed=_cfg.seed,
        verbose=_cfg.verbose,
    )
    main_eff, pair_eff = (
        _compute_interaction_indices(time_players, coal_vals, phi)
        if include_interactions and len(time_players) >= 2
        else (None, None)
    )
    series_map: dict[str, np.ndarray] = {
        "__base__": raw_base,
        "__total__": coal_vals[frozenset(range(len(players)))],
        **{n: phi[n] for n in time_players},
    }
    return _finalise_emission_scale(
        result,
        time_players,
        series_map,
        base_key="__base__",
        total_key="__total__",
        scale=_cfg.scale,
        is_log_space=True if is_mult else is_log_space,
        main_effects=main_eff,
        pairwise=pair_eff,
    )


def _run_met_attribution(
    df_work: pd.DataFrame,
    model: object,
    feat_sorted: list[str],
    players: list[_Player],
    method: str,
    cfg: DecomposeConfig,
    observed_conc: np.ndarray,
    is_log_space: bool,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[frozenset[int], np.ndarray]]:
    result = _date_result_frame(df_work["date"].to_numpy(), observed_conc)
    n_cores_eff, want_draws, is_mult = (
        _effective_cores(cfg.n_cores),
        bool(cfg.return_uncertainty),
        cfg.scale == "multiplicative",
    )
    norm_log_flag = bool(is_log_space and not is_mult)

    def _output_scale(values: np.ndarray) -> np.ndarray:
        return (
            np.maximum(np.expm1(values), 0.0)
            if norm_log_flag
            else (
                (np.maximum(values, 0.0) if is_log_space else np.log1p(np.maximum(values, 0.0)))
                if is_mult
                else values
            )
        )

    core_fast_ok = (
        cfg.cache is None
        and cfg.conditional_k is None
        and int(cfg.n_samples or 0) > 0
        and normalise is _DEFAULT_NORMALISE
        and callable(getattr(model, "predict", None))
    )
    base_fast_ok = core_fast_ok and not want_draws
    rust_ctx = _try_rust_prep(model, df_work, cfg) if core_fast_ok else None
    n_pool_fpc = len(df_work if cfg.resample_df is None else cfg.resample_df)
    apply_balanced_fpc = (
        cfg.sampling == "balanced"
        and cfg.stratify_by is None
        and cfg.resample_pools is None
        and cfg.conditional_on is None
        and cfg.conditional_k is None
        and n_pool_fpc > 0
    )

    def _fpc_factor(n_draws: int) -> float:
        if not apply_balanced_fpc or n_draws <= 0:
            return 1.0
        return float(_cycle_factor(np.array([n_pool_fpc]), n_draws)[0])

    value_of: Callable[[list[str]], np.ndarray]
    attribution_span: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
    if rust_ctx is not None:
        from ..core.rust_accel import rust_exact_normalise

        ens, x_mat, w_mat = rust_ctx
        dates_idx, dates_unique, order_dates, sorted_idx = _prepare_date_aligner(
            df_work["date"].to_numpy()
        )
        fnames = ens.feature_names
        prefetched = _prefetch_coalitions(ens, x_mat, w_mat, players, method, cfg.n_permutations)
        if prefetched and not want_draws:
            attribution_span = progress.part(19, 20)

        def value_of(resample: list[str]) -> np.ndarray:
            rset = set(resample)
            raw_v = prefetched.pop(frozenset(rset), None)
            if (
                raw_v is None
                and (
                    raw_v := rust_exact_normalise(
                        ens,
                        x_mat,
                        w_mat,
                        np.array([1 if c in rset else 0 for c in fnames], dtype=np.uint8),
                    )
                )
                is None
            ):
                raise RuntimeError("normet_rust unavailable")
            point = _align_date_values(
                raw_v,
                dates_idx,
                result.index,
                dates_unique=dates_unique,
                order_dates=order_dates,
                sorted_idx=sorted_idx,
                norm_log_flag=norm_log_flag,
                is_mult=is_mult,
                is_log_space=is_log_space,
            )
            if not want_draws:
                return point
            if not rset:
                return np.repeat(point[:, None], max(1, int(cfg.n_samples or 1)), axis=1)
            df_norm = _decom_normalise(
                df_work,
                model,
                feat_sorted,
                resample,
                cfg,
                n_cores_eff=n_cores_eff,
                aggregate=False,
                stratify_by=cfg.stratify_by,
                log_transform=False,
            )
            raw_draws = np.asarray(
                _normet_draws_array(df_norm, result.index, want_draws=True), dtype=float
            )
            draws = _output_scale(raw_draws)
            fpc = _fpc_factor(draws.shape[1])
            if fpc == 0.0:
                return np.repeat(point[:, None], draws.shape[1], axis=1)
            return point[:, None] + (draws - draws.mean(axis=1, keepdims=True)) * fpc
    elif base_fast_ok and not cfg.memory_save:
        value_of = _build_fused_coalition_evaluator(
            df_work,
            model,
            feat_sorted,
            [f for _, feats in players for f in feats],
            cfg,
            result.index,
            norm_log_flag=norm_log_flag,
            is_mult=is_mult,
            is_log_space=is_log_space,
            n_cores_eff=n_cores_eff,
        )
    else:

        def value_of(resample: list[str]) -> np.ndarray:
            df_norm = _decom_normalise(
                df_work,
                model,
                feat_sorted,
                resample,
                cfg,
                n_cores_eff=n_cores_eff,
                aggregate=not want_draws,
                stratify_by=cfg.stratify_by,
                log_transform=False if want_draws else norm_log_flag,
            )
            arr = _normet_draws_array(df_norm, result.index, want_draws=want_draws)
            if not want_draws:
                return (
                    (np.maximum(arr, 0.0) if is_log_space else np.log1p(np.maximum(arr, 0.0)))
                    if is_mult
                    else arr
                )
            raw = np.asarray(arr, dtype=float)
            point, draws = _output_scale(raw.mean(axis=1)), _output_scale(raw)
            fpc = _fpc_factor(draws.shape[1]) if resample else 0.0
            if fpc == 0.0:
                return np.repeat(point[:, None], draws.shape[1], axis=1)
            return point[:, None] + (draws - draws.mean(axis=1, keepdims=True)) * fpc

    with attribution_span:
        raw_emi, raw_contribs, raw_values, perm_se = _attribute_core(
            players,
            value_of,
            method=method,
            n_permutations=cfg.n_permutations,
            seed=cfg.seed,
            verbose=cfg.verbose,
        )
    mean_values = {s: _mean_series(v) for s, v in raw_values.items()}
    mean_contribs = {name: _mean_series(arr) for name, arr in raw_contribs.items()}
    uncertainty_cols: dict[str, np.ndarray] | None = None
    factor_cols: dict[str, np.ndarray] | None = None

    if not is_mult:
        emi_out, contribs_out, out_values = mean_values[frozenset()], mean_contribs, mean_values
        if want_draws:
            uncertainty_cols = {
                "emi_total_se": _mc_se(raw_emi),
                **{
                    f"{name}_se": np.hypot(_mc_se(arr), perm_se[name])
                    for name, arr in raw_contribs.items()
                },
            }
    else:
        emi_out, pred_c = (
            np.maximum(np.expm1(mean_values[frozenset()]), 0.0),
            np.maximum(np.expm1(mean_values[frozenset(range(len(players)))]), 0.0),
        )
        w = _lmdi_weight(pred_c, emi_out)
        contribs_out = {name: w * dz for name, dz in mean_contribs.items()}
        factor_cols = {f"{name}_factor": np.exp(dz) for name, dz in mean_contribs.items()}
        out_values = {s: w * z_s for s, z_s in mean_values.items()}
        if want_draws:
            uncertainty_cols = {
                "emi_total_se": (1.0 + np.maximum(emi_out, 0.0)) * _mc_se(raw_emi),
                **{
                    f"{name}_se": np.abs(w) * np.hypot(_mc_se(arr), perm_se[name])
                    for name, arr in raw_contribs.items()
                },
            }

    return (
        _met_result(
            result,
            emi_out,
            contribs_out,
            include_diagnostics=cfg.include_diagnostics,
            uncertainty=uncertainty_cols,
            factors=factor_cols,
        ),
        contribs_out,
        out_values,
    )


def _prepare_met_run(
    df: pd.DataFrame, model: object | None, _cfg: DecomposeConfig
) -> tuple[pd.DataFrame, object, list[str], np.ndarray, bool, list[_Player], str]:
    _attribution_method(_cfg)
    df_work, model_out, feat_sorted, observed_conc, is_log_space = _prepare_decomposition_frame(
        df, _cfg, model=model, drop_na_target=False, sort_by_importance=True
    )
    players, method = _attribution_plan(
        [f for f in feat_sorted if not _is_time_feature(f)], _cfg, default_order=list
    )
    return df_work, model_out, feat_sorted, observed_conc, is_log_space, players, method


def decom_met(
    df: pd.DataFrame,
    model: object | None = None,
    *,
    config: DecomposeConfig | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Meteorological decomposition by nested normalisation (sequential or Shapley)."""
    _cfg = _resolve_config(config=config, **kwargs)
    _cfg.n_samples = resolve_n_samples(_cfg.n_samples, _cfg.backend)
    df_work, model, feat_sorted, observed_conc, is_log_space, players, method = _prepare_met_run(
        df, model, _cfg
    )
    return _run_met_attribution(
        df_work, model, feat_sorted, players, method, _cfg, observed_conc, is_log_space
    )[0]


def shapley_interactions(
    df: pd.DataFrame,
    model: object | None = None,
    *,
    config: DecomposeConfig | None = None,
    **kwargs: Any,
) -> ShapleyInteractionResult:
    """Decompose meteorological attribution into pure main effects and pairwise Grabisch-Roubens interactions."""
    _cfg = _resolve_config(config=config, **kwargs)
    _cfg.n_samples = resolve_n_samples(_cfg.n_samples, _cfg.backend)
    if _cfg.attribution not in (None, "shapley"):
        raise ConfigError("`shapley_interactions` requires attribution='shapley'.")
    if _cfg.n_permutations is not None:
        raise ConfigError(
            "`shapley_interactions` requires exact Shapley over all 2**k coalitions (`n_permutations=None`)."
        )
    _cfg.attribution, _cfg.include_diagnostics = "shapley", True
    df_work, model, feat_sorted, observed_conc, is_log_space, players, method = _prepare_met_run(
        df, model, _cfg
    )
    player_names = [p[0] for p in players]

    frame, contribs, coal_values = _run_met_attribution(
        df_work, model, feat_sorted, players, method, _cfg, observed_conc, is_log_space
    )
    main_dict, pair_dict = _compute_interaction_indices(player_names, coal_values, contribs)
    main_df, pair_df = (
        pd.DataFrame(main_dict, index=frame.index),
        pd.DataFrame(pair_dict, index=frame.index),
    )

    k = len(player_names)
    mean_mat = pd.DataFrame(np.zeros((k, k), dtype=float), index=player_names, columns=player_names)
    std_mat = pd.DataFrame(np.zeros((k, k), dtype=float), index=player_names, columns=player_names)
    summary_rows: list[dict[str, Any]] = []

    def _record(term: str, kind: str, arr: np.ndarray, i: int, j: int) -> None:
        m_val, s_val = float(np.mean(arr)), float(np.std(arr))
        mean_mat.iloc[i, j] = mean_mat.iloc[j, i] = m_val
        std_mat.iloc[i, j] = std_mat.iloc[j, i] = s_val
        summary_rows.append(
            {
                "term": term,
                "kind": kind,
                "mean": m_val,
                "std": s_val,
                "mean_abs": float(np.mean(np.abs(arr))),
                "max_abs": float(np.max(np.abs(arr))) if arr.size else 0.0,
            }
        )

    for i, name in enumerate(player_names):
        _record(name, "main", main_df[name].to_numpy(dtype=float), i, i)
    for i in range(k):
        for j in range(i + 1, k):
            pname = f"{player_names[i]}:{player_names[j]}"
            _record(pname, "interaction", pair_df[pname].to_numpy(dtype=float), i, j)

    summary_df = pd.DataFrame(summary_rows, columns=_INTERACTION_SUMMARY_COLUMNS)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(
            ["std", "mean_abs"], ascending=[False, False]
        ).reset_index(drop=True)
    return ShapleyInteractionResult(
        decomposition=frame,
        main_effects=main_df,
        pairwise=pair_df,
        mean_matrix=mean_mat,
        std_matrix=std_mat,
        summary=summary_df,
    )
