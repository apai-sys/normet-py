"""Exact, deterministic quantized, cross-fit, DML, and Monte Carlo meteorological normalisation."""

from __future__ import annotations

import warnings
from dataclasses import replace as dataclass_replace
from typing import Any

import numpy as np
import pandas as pd

from ..core.engine import EngineFit, check_options, resolve_engine
from ..core.exceptions import ConfigError, DataError
from ..model.engines import engine_for, non_default_options
from ..model.predict import ml_predict
from ..utils._config import resolve_workers
from ..utils.logging import get_logger
from ..utils.prepare import check_data, compute_duan_smearing, process_date
from ._dml import (  # noqa: F401
    CrossFitNormaliseResult,
    DMLNormaliseResult,
    _build_dml_basis,
    _finalize_oof_metrics,
    _fold_stat_row,
    _nuisance_splits,
    _numeric_matrix,
    _prepare_cv_base,
    _prepare_cv_fold,
    _robinson_time_coefficients,
    crossfit_normalise,
    dml_normalise,
)
from ._normalise_fast import (  # noqa: F401
    _ANCHOR_BUDGET,
    _anchor_fast_track,
    _anchor_projection,
    _choose_anchors,
    _leave_one_stratum_out_se,
    _normalise_quantized_fast,
    _stratified_band,
    _tail_refined_edges,
    _weighted_quantiles_interp,
)
from ._normalise_mc import _run_python_mc, normalise_auto
from ._normalise_shared import (  # noqa: F401
    _CROSSFIT_DEFAULT_EMBARGO,
    _DML_ANNUAL_CALENDAR_COVARIATES,
    _DML_SLOW_TIME_COVARIATES,
    _TIME_VARS_CYCLICAL,
    _TIME_VARS_EXACT,
    INTEGRATION_ATTR,
    NormaliseConfig,
    _attach_paired_columns,
    _back_transform_values,
    _by_date,
    _check_world_model_selection,
    _compute_paired_series,
    _format_quantile_name,
    _format_quantiles_df,
    _geom_back,
    _geom_derivative,
    _is_time_feature,
    _quantile_column_names,
    _reduce_date_means,
    _resolve_normalise_config,
    _resolve_paired_mode,
    _tag_integration,
    _validate_normalise_config,
    _world_model_met_cols,
)
from ._resampling import (  # noqa: F401
    _apply_conditional_filter,
    _balanced_cycle_pick,
    _build_knn_indices,
    _carry_condition_columns,
    _condition_key,
    _conditional_mask,
    _cycle_factor,
    _draw_rows,
    _draw_rows_balanced,
    _draw_rows_block,
    _draw_rows_knn,
    _draw_rows_knn_balanced,
    _draw_rows_stratified,
    _draw_rows_stratified_balanced,
    _draw_sample_indices,
    _extract_strata,
    _mc_seeds,
    _parse_stratify_by,
    _pick_block_start,
    _prepare_control_variate,
    _prepare_resample_context,
    _split_across_pools,
    _stacked_columns,
    _standardize_for_knn,
    _standardize_pool_matrix,
    _stratified_draw_plan,
    generate_resampled,
)

__all__ = [
    "NormaliseConfig",
    "CrossFitNormaliseResult",
    "DMLNormaliseResult",
    "INTEGRATION_ATTR",
    "generate_resampled",
    "normalise",
    "normalise_auto",
    "crossfit_normalise",
    "dml_normalise",
    "_stratified_band",
]

log = get_logger(__name__)


def _validate_world_options(cfg: NormaliseConfig) -> None:
    """Reject requests that would change the estimand or output on other backends."""
    _validate_normalise_config(cfg)
    unsupported = non_default_options(
        cfg,
        (
            "stratify_by",
            "conditional_k",
            "conditional_cols",
            "resample_pools",
            "sampling",
            "block_hours",
            "block_mode",
            "control_variates",
            "log_transform",
            "back_transform",
            "smearing_factor",
            "return_mc_se",
            "return_discretisation_band",
            "aggregate",
            "replace",
            "sample_offset",
            "n_strata",
            "n_anchors",
            "paired_floor",
        ),
    )
    if not isinstance(cfg.paired, bool):
        unsupported.append("paired (only boolean latent pairing is supported)")
    if unsupported:
        raise ConfigError("SeparableWorldModel does not support: " + ", ".join(unsupported))


def _world_frame(
    df: pd.DataFrame, model: Any, cfg: NormaliseConfig, *, first_species_aliases: bool = False
) -> pd.DataFrame:
    """Shared world-model integration for Python, pipelines and archived CLI fits."""
    _validate_world_options(cfg)
    pool = cfg.resample_df
    if pool is None and df.attrs.get("world_model_reference") == "training":
        if "set" not in df:
            raise DataError(
                "The training reference needs the original split or an explicit resample_df."
            )
        pool = df.loc[df["set"] == "training"]
    if cfg.conditional_on:
        source = df if pool is None else pool
        pool = _apply_conditional_filter(source, cfg.conditional_on)
    if pool is not None and pool.empty:
        raise DataError("The resample pool is empty. Check resample_df and conditional_on.")
    # The CLI's historical fast/quantized names select the deterministic quadrature.
    method = "exact" if cfg.method in ("fast", "quantized") else cfg.method
    result = resolve_engine("world_model").intervene(
        EngineFit(df, model),
        variables_resample=cfg.variables_resample,
        n_samples=cfg.n_samples,
        paired=cfg.paired,
        pool_df=pool,
        quantiles=cfg.return_quantiles,
        seed=cfg.seed,
        method=method,
    )
    out = result.df
    if first_species_aliases:
        first = result.species[0]
        for part in ("observed", "normalised", "factual", "paired"):
            if part not in out.columns and (pref := f"{first}_{part}") in out.columns:
                out[part] = out[pref]
        out.index.name = "date"
    return out


def normalise(
    df: pd.DataFrame,
    model: object,
    *,
    config: NormaliseConfig | None = None,
    covariates: list[str] | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Meteorologically normalise a time series using a trained model (Safe-Rust exact, quantized quadrature, or MC)."""
    if covariates is not None:
        kwargs.setdefault("covariates", covariates)
    check_options("normalise", kwargs, NormaliseConfig)
    _cfg = _resolve_normalise_config(config=config, **kwargs)
    engine = engine_for(model=model)
    if engine.name == "world_model":
        return _world_frame(df, model, _cfg, first_species_aliases=True)
    if engine.name != "tree":
        raise ConfigError(
            f"normalise requires a fitted regression or world model, got {engine.name!r}."
        )
    return engine.intervene(EngineFit(df, model), config=_cfg).df


def _tree_frame(df: pd.DataFrame, model: object, _cfg: NormaliseConfig) -> pd.DataFrame:
    _validate_normalise_config(_cfg)
    required_features: set[str] | None = None
    if _cfg.covariates is None:
        if model is None:
            raise ConfigError("`covariates` must be provided (either directly or via config).")
        try:
            from ..utils.features import extract_features

            _cfg.covariates = [str(c) for c in extract_features(model)]
            required_features = set(_cfg.covariates)
        except Exception as exc:
            raise ConfigError(
                "`covariates` must be provided (either directly or via config) -- it could not be auto-detected from `model`."
            ) from exc
    elif model is not None:
        try:
            from ..utils.features import extract_features

            required_features = {str(c) for c in extract_features(model)}
        except Exception:
            required_features = None
        if required_features is not None and (
            missing := sorted(required_features - set(_cfg.covariates))
        ):
            raise ConfigError(
                f"`covariates` is missing {missing}, which `model` requires for prediction. "
                "`covariates` must be a superset of the model's trained features."
            )

    if required_features:
        present = set(df.columns) | ({"date"} if isinstance(df.index, pd.DatetimeIndex) else set())
        if absent := sorted(required_features - present):
            raise ConfigError(f"`df` is missing {absent}, which `model` requires for prediction.")

    if _cfg.cache is None:
        return _normalise_uncached(df, model, _cfg)

    from ..utils.cache import (
        config_hash,
        dataframe_hash,
        dependency_versions,
        make_memory,
        model_hash,
        package_version,
    )

    strat_cols = _parse_stratify_by(_cfg.stratify_by)
    key_cols = sorted(set(_cfg.covariates) | {"value", "date"})
    df_dated_key = process_date(df.copy())
    df_keyed = check_data(df_dated_key, _cfg.covariates, "value")
    set_key = dataframe_hash(df_dated_key[["set"]]) if "set" in df_dated_key.columns else None
    resample_pool = (
        _carry_condition_columns(df_keyed, df_dated_key, _cfg.conditional_on)
        if _cfg.resample_df is None
        else _cfg.resample_df
    )
    derived_strata_cols = {"date"} if {"month", "season"} & set(strat_cols) else set()
    # Nearest-neighbour matching reads its conditioning columns from `df` and from every pool,
    # whether or not they are covariates or resampled.
    explicit_knn_cols: list[str] = []
    if _cfg.conditional_k is not None and _cfg.conditional_cols is not None:
        explicit_knn_cols = (
            [_cfg.conditional_cols]
            if isinstance(_cfg.conditional_cols, str)
            else [str(c) for c in _cfg.conditional_cols]
        )
    knn_cols = (
        set(_cfg.covariates) | set(explicit_knn_cols) if _cfg.conditional_k is not None else set()
    )
    resample_key_cols = sorted(
        c
        for c in set(_cfg.variables_resample or key_cols)
        | set(_cfg.conditional_on or {})
        | set(strat_cols)
        | derived_strata_cols
        | knn_cols
        if c in resample_pool.columns
    )
    pool_key_cols = (
        set(_cfg.covariates)
        | set(_cfg.variables_resample or ())
        | set(_cfg.conditional_on or {})
        | set(strat_cols)
        | derived_strata_cols
        | knn_cols
    )
    pool_keys = [
        (str(name), dataframe_hash(pool[sorted(c for c in pool.columns if c in pool_key_cols)]))
        for name, pool in sorted((_cfg.resample_pools or {}).items(), key=lambda kv: str(kv[0]))
        if isinstance(pool, pd.DataFrame)
    ]
    strata_key = (
        dataframe_hash(
            pd.DataFrame({"_s": _extract_strata(df_dated_key, strat_cols, label="df")}),
            include_index=False,
        )
        if strat_cols
        else None
    )
    conditional_key = (
        {
            str(col): _condition_key(cond)
            for col, cond in sorted(_cfg.conditional_on.items(), key=lambda kv: str(kv[0]))
        }
        if _cfg.conditional_on
        else None
    )
    cache_key = config_hash(
        "mc-position-v3",
        _cfg._auto_batch,
        package_version(),
        dependency_versions(),
        *([pool_keys] if pool_keys else []),
        *([list(strat_cols), strata_key] if strat_cols else []),
        *(
            [
                (
                    "conditional_k",
                    int(_cfg.conditional_k),
                    "random-ties",
                    list(explicit_knn_cols),
                    dataframe_hash(
                        df_dated_key[
                            [
                                c
                                for c in dict.fromkeys(explicit_knn_cols)
                                if c in df_dated_key.columns
                            ]
                        ]
                    ),
                )
            ]
            if _cfg.conditional_k is not None
            else []
        ),
        sorted(_cfg.covariates),
        sorted(_cfg.variables_resample) if _cfg.variables_resample is not None else None,
        _cfg.n_samples,
        _cfg.replace,
        _cfg.aggregate,
        _cfg.seed,
        _cfg.memory_save,
        list(_cfg.return_quantiles) if _cfg.return_quantiles else None,
        conditional_key,
        _cfg.batch_size,
        *(
            [("log_transform", _cfg.back_transform, _cfg.smearing_factor)]
            if _cfg.log_transform
            else []
        ),
        *([("set", set_key)] if set_key is not None else []),
        *([("mc_se", True)] if _cfg.return_mc_se else []),
        *([("discretisation_band", True)] if _cfg.return_discretisation_band else []),
        *([("paired", _cfg.paired, float(_cfg.paired_floor))] if _cfg.paired else []),
        *([("sampling", _cfg.sampling)] if _cfg.sampling != "iid" else []),
        *([("block_hours", int(_cfg.block_hours))] if _cfg.block_hours is not None else []),
        *([("block_mode", _cfg.block_mode)] if _cfg.block_mode != "independent" else []),
        *([("control_variates", True)] if _cfg.control_variates else []),
        *([("method", _cfg.method)] if _cfg.method != "auto" else []),
        *([("n_strata", int(_cfg.n_strata))] if int(_cfg.n_strata) != 160 else []),
        *([("n_anchors", int(_cfg.n_anchors))] if int(_cfg.n_anchors) != 24 else []),
        *([("sample_offset", int(_cfg.sample_offset))] if int(_cfg.sample_offset) != 0 else []),
        dataframe_hash(df_keyed[[c for c in key_cols if c in df_keyed.columns]]),
        dataframe_hash(resample_pool[resample_key_cols]),
        model_hash(model),
    )
    return make_memory(_cfg.cache).cache(_normalise_cached_call, ignore=["df", "model", "cfg"])(
        cache_key, df=df, model=model, cfg=_cfg
    )


def _normalise_cached_call(
    _cache_key: str, *, df: pd.DataFrame, model: object, cfg: NormaliseConfig
) -> pd.DataFrame:
    return _normalise_uncached(df, model, cfg)


def _resolve_smearing_factor(
    df_dated: pd.DataFrame,
    df_checked: pd.DataFrame,
    model: object,
    _cfg: NormaliseConfig,
    n_cores_eff: int,
) -> float:
    if not _cfg.log_transform or _cfg.back_transform != "smearing":
        return 1.0
    if _cfg.smearing_factor is not None:
        return float(_cfg.smearing_factor)
    sub = df_checked
    if "set" in df_dated.columns and len(df_dated) == len(df_checked):
        val_ok = pd.to_numeric(df_checked["value"], errors="coerce").notna().to_numpy()
        test_mask, train_mask = (
            (df_dated["set"].to_numpy() == "testing") & val_ok,
            (df_dated["set"].to_numpy() == "training") & val_ok,
        )
        sub = (
            df_checked.loc[test_mask]
            if int(test_mask.sum()) >= 10
            else (df_checked.loc[train_mask] if bool(train_mask.any()) else df_checked)
        )
    return compute_duan_smearing(sub["value"], ml_predict(model, sub, num_threads=n_cores_eff))


def _normalise_uncached(df: pd.DataFrame, model: object, _cfg: NormaliseConfig) -> pd.DataFrame:
    """Uncached integrator router for :func:`normalise`."""
    assert _cfg.covariates is not None
    df_dated, df, resample_df, variables_resample, strat_cols, df_strata, pool_strata_map, draws = (
        _prepare_resample_context(
            df,
            _cfg.covariates,
            _cfg.variables_resample,
            resample_df=_cfg.resample_df,
            resample_pools=_cfg.resample_pools,
            conditional_on=_cfg.conditional_on,
            stratify_by=_cfg.stratify_by,
            conditional_cols=_cfg.conditional_cols,
            replace=_cfg.replace,
            verbose=_cfg.verbose,
        )
    )
    if _cfg.block_hours is not None and int(_cfg.block_hours) > 1:
        for _, _, pool in draws:
            if len(pool) < int(_cfg.block_hours):
                log.warning(
                    "block_hours=%d exceeds resample pool length %d; blocks wrap cyclically.",
                    int(_cfg.block_hours),
                    len(pool),
                )
                break

    draw_arrays = [
        (stream, cols, pool[cols].to_numpy(), pool_strata_map.get(stream))
        for stream, cols, pool in draws
    ]
    knn_map: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
    if _cfg.conditional_k is not None and variables_resample:
        if _cfg.conditional_cols is not None:
            raw_cc = (
                [_cfg.conditional_cols]
                if isinstance(_cfg.conditional_cols, str)
                else [str(c) for c in _cfg.conditional_cols]
            )
            missing_cc = [c for c in raw_cc if c not in df.columns]
            if missing_cc:
                raise ConfigError(f"`conditional_cols` column(s) {missing_cc} not found in `df`.")
            non_num_cc = [c for c in raw_cc if not pd.api.types.is_numeric_dtype(df[c])]
            if non_num_cc:
                raise ConfigError(
                    f"`conditional_cols` must be numeric for Euclidean k-NN matching, got non-numeric: {non_num_cc}."
                )
            cond_cols = list(dict.fromkeys(raw_cc))
        else:
            cond_cols = [
                c
                for c in _cfg.covariates
                if c not in variables_resample
                and not _is_time_feature(c)
                and c in df.columns
                and pd.api.types.is_numeric_dtype(df[c])
            ]
        if not cond_cols:
            warnings.warn(
                "`conditional_k` was specified, but no unresampled non-time numeric covariates "
                "remain to match on (pass `conditional_cols=[...]` explicitly to match on calendar "
                "or external conditioning columns); falling back to unconditional resampling.",
                UserWarning,
                stacklevel=3,
            )
        else:
            for stream, _, pool in draws:
                if p_cond := [
                    c
                    for c in cond_cols
                    if c in pool.columns and pd.api.types.is_numeric_dtype(pool[c])
                ]:
                    knn_map[stream] = _build_knn_indices(
                        df,
                        pool,
                        p_cond,
                        int(_cfg.conditional_k),
                        df_strata=df_strata,
                        pool_strata=pool_strata_map.get(stream),
                    )

    n_cores_eff = resolve_workers(_cfg.n_cores)
    is_log_arith = bool(_cfg.log_transform and _cfg.back_transform in ("arithmetic", "smearing"))
    is_log_geom = bool(_cfg.log_transform and _cfg.back_transform == "geometric")
    phi = _resolve_smearing_factor(df_dated, df, model, _cfg, n_cores_eff)
    paired_mode = _resolve_paired_mode(_cfg.paired, log_transform=bool(_cfg.log_transform))
    paired_kw: dict[str, Any] = dict(
        phi=phi,
        paired_mode=paired_mode,
        is_log_arith=is_log_arith,
        is_log_geom=is_log_geom,
        n_cores_eff=n_cores_eff,
        predict_fn=ml_predict,
    )
    random_seeds = _mc_seeds(_cfg.seed, _cfg.n_samples, _cfg.sample_offset)

    # 1. Single-pass identity when nothing is resampled.
    if not variables_resample:
        preds = ml_predict(model, df, num_threads=n_cores_eff)
        obs_raw: np.ndarray = df["value"].to_numpy(dtype=float)
        dates_one = df["date"].to_numpy()
        by_date_kw = {"log_scale": bool(_cfg.log_transform), "geometric": is_log_geom}
        observed = _by_date(obs_raw, dates_one, **by_date_kw).rename("observed").to_frame()
        norm_one = _by_date(preds, dates_one, **by_date_kw, smearing_factor=phi)
        if _cfg.aggregate:
            df_out = observed.assign(normalised=norm_one.to_numpy(dtype=float))
            if _cfg.return_mc_se:
                df_out["mc_se"] = 0.0 if _cfg.n_samples >= 2 else np.nan
            if _cfg.return_quantiles:
                q_arr = sorted({float(q) for q in _cfg.return_quantiles})
                df_one_raw = pd.DataFrame({"date": df["date"].to_numpy(), "normalised": preds})
                q_df = (
                    df_one_raw.iloc[np.repeat(np.arange(len(df_one_raw)), _cfg.n_samples)]
                    .groupby("date", as_index=True)["normalised"]
                    .quantile(np.asarray(q_arr))
                    .unstack(level=-1)
                )
                df_out = df_out.join(
                    _format_quantiles_df(q_df, bool(_cfg.log_transform)), how="left"
                )
            df_out = _attach_paired_columns(
                df_out, df, model, _cfg, fact_raw_precomputed=preds, **paired_kw
            )
        else:
            vals = norm_one.to_numpy(dtype=float)
            sorted_seeds = sorted(int(s) for s in random_seeds)
            wide = pd.DataFrame({s: vals for s in sorted_seeds}, index=observed.index)
            wide.columns = pd.Index(sorted_seeds, name="seed")
            df_out = pd.concat([observed, wide], axis=1)
        (log.info if _cfg.verbose else log.debug)(
            "Finished normalisation (no resampled variables; single pass)."
        )
        return _tag_integration(df_out, "single_pass")

    from ..core.rust_accel import (
        extract_tree_ensemble,
        load_rust,
        rust_batch_predict_resampled,
        rust_batch_predict_resampled_matrix,
        rust_exact_normalise,
        rust_exact_normalise_stratified,
    )
    from ..model.predict import ml_predict as _orig_ml_predict

    _rust_ok = ml_predict is _orig_ml_predict and load_rust() is not None
    _knn_exact_active = 0 in knn_map and _cfg.resample_pools is None

    exact_blockers = [
        lbl
        for lbl, active in (
            ("aggregate=False", not _cfg.aggregate),
            ("return_mc_se=True", _cfg.return_mc_se),
            ("return_quantiles", bool(_cfg.return_quantiles)),
            ("return_discretisation_band=True", _cfg.return_discretisation_band),
            ("block_hours", _cfg.block_hours is not None),
            ("resample_pools", _cfg.resample_pools is not None),
            (
                "log_transform with arithmetic/smearing back_transform",
                is_log_arith and not _knn_exact_active,
            ),
        )
        if active
    ]
    mc_soft_flags = (
        _cfg.memory_save
        or not _cfg.replace
        or _cfg.sampling != "iid"
        or _cfg.control_variates
        or _cfg.batch_size is not None
    )

    if _cfg.method == "exact":
        if exact_blockers:
            raise ConfigError(
                f"`method='exact'` cannot be combined with {', '.join(exact_blockers)}; "
                "use method='auto' or method='mc'."
            )
        if not _rust_ok:
            raise ConfigError(
                "`method='exact'` requires the compiled Safe-Rust extension (`normet_rust`) and "
                "standard `ml_predict`."
            )
        if extract_tree_ensemble(model) is None:
            raise ConfigError(
                "`method='exact'` requires a supported additive decision-tree ensemble "
                "(LightGBM, XGBoost, sklearn RandomForest/GradientBoosting/ExtraTrees) or a "
                "SeparableWorldModel; use method='auto' or method='fast' for other models."
            )

    # 2. Safe-Rust exact integrator (global, stratified, or exact k-NN manifold).
    def _try_rust_exact() -> pd.DataFrame | None:
        if not _rust_ok or exact_blockers or (ens := extract_tree_ensemble(model)) is None:
            return None
        res_set = set(variables_resample)
        w_source = resample_df
        missing_unres = [
            c for c in ens.feature_names if c not in w_source.columns and c not in res_set
        ]
        if missing_unres and len(df) > 0 and all(c in df.columns for c in missing_unres):
            w_source = w_source.copy()
            first_row = df.iloc[0]
            for c in missing_unres:
                val0 = first_row[c]
                if isinstance(df[c].dtype, pd.CategoricalDtype):
                    w_source[c] = pd.Categorical(
                        [val0] * len(w_source),
                        categories=df[c].cat.categories,
                        ordered=df[c].cat.ordered,
                    )
                else:
                    w_source[c] = val0
        x_mat, w_mat = ens.prepare_matrix(df), ens.prepare_matrix(w_source)
        if x_mat is None or w_mat is None:
            return None
        is_res_arr = np.array([1 if c in res_set else 0 for c in ens.feature_names], dtype=np.uint8)
        tag_kw: dict[str, int] = {}
        pred_already_back = False
        if _knn_exact_active:
            nbr_idx, valid_counts = knn_map[0]
            bt_mode = (3 if _cfg.back_transform == "smearing" else 1) if is_log_arith else 0
            pred_already_back = is_log_arith
            if valid_counts is None:
                res_knn = rust_batch_predict_resampled(
                    ens,
                    x_mat,
                    w_mat,
                    is_res_arr,
                    nbr_idx,
                    back_transform_mode=bt_mode,
                    smearing_factor=float(phi),
                )
                preds_r = res_knn[0] if res_knn is not None else None
            else:
                preds_r = np.empty(len(df), dtype=np.float64)
                for k_val in np.unique(valid_counts):
                    k_int = int(k_val)
                    if k_int < 1:
                        preds_r = None
                        break
                    pos = np.flatnonzero(valid_counts == k_int)
                    sub_res = rust_batch_predict_resampled(
                        ens,
                        np.ascontiguousarray(x_mat[pos]),
                        w_mat,
                        is_res_arr,
                        np.ascontiguousarray(nbr_idx[pos, :k_int]),
                        back_transform_mode=bt_mode,
                        smearing_factor=float(phi),
                    )
                    if sub_res is None:
                        preds_r = None
                        break
                    preds_r[pos] = sub_res[0]
            tag_kw["conditional_k"] = int(nbr_idx.shape[1])
            if strat_cols and df_strata is not None and 0 in pool_strata_map:
                tag_kw["n_strata"] = int(pd.Series(pool_strata_map[0]).nunique())
        elif strat_cols and df_strata is not None and 0 in pool_strata_map:
            p_str_raw = pool_strata_map[0]
            p_codes, uniques = pd.factorize(p_str_raw, sort=True)
            stratum_to_id = {val: idx for idx, val in enumerate(uniques)}
            r_codes = np.array([stratum_to_id.get(val, -1) for val in df_strata], dtype=np.int32)
            preds_r = rust_exact_normalise_stratified(
                ens,
                x_mat,
                w_mat,
                is_res_arr,
                r_codes,
                np.asarray(p_codes, dtype=np.int32),
                len(uniques),
            )
            tag_kw = {"n_strata": int(len(uniques))}
        else:
            preds_r = rust_exact_normalise(ens, x_mat, w_mat, is_res_arr)
        if preds_r is None:
            return None
        dates_r = df["date"].to_numpy()
        obs_kw = {"log_scale": bool(_cfg.log_transform), "geometric": is_log_geom}
        norm_kw = {"log_scale": False, "geometric": False} if pred_already_back else obs_kw
        df_out = pd.DataFrame(
            {
                "observed": _by_date(df["value"].to_numpy(dtype=float), dates_r, **obs_kw),
                "normalised": _by_date(preds_r, dates_r, **norm_kw),
            }
        )
        return _tag_integration(
            _attach_paired_columns(df_out, df, model, _cfg, **paired_kw),
            "exact",
            **tag_kw,
        )

    # 3. Deterministic Python exact k-NN integrator (non-tree models or quantiles).
    def _try_python_exact_knn() -> pd.DataFrame | None:
        if (
            not _knn_exact_active
            or not _cfg.aggregate
            or _cfg.return_mc_se
            or _cfg.return_discretisation_band
            or _cfg.block_hours is not None
            or not draw_arrays
        ):
            return None
        nbr_idx, valid_counts = knn_map[0]
        _, res_cols, pool_vals, _ = draw_arrays[0]
        width, n_rows = int(nbr_idx.shape[1]), len(df)
        if width < 1 or n_rows < 1 or (valid_counts is not None and int(np.min(valid_counts)) < 1):
            return None
        batch_k = max(
            1,
            min((400 * 1024**2) // max(int(df.memory_usage(deep=True).sum()), 1), width),
        )
        sum_norm = np.zeros(n_rows, dtype=np.float64)
        q_buf = (
            np.full((width, n_rows), np.nan, dtype=np.float64) if _cfg.return_quantiles else None
        )
        for m0 in range(0, width, batch_k):
            m1 = min(width, m0 + batch_k)
            b_size = m1 - m0
            picked = pool_vals[nbr_idx[:, m0:m1].T.ravel()]
            drawn = {c: picked[:, j] for j, c in enumerate(res_cols)}
            frame_dict: dict[str, Any] = {}
            for c in df.columns:
                if c in drawn:
                    frame_dict[c] = drawn[c]
                elif isinstance(df[c].dtype, pd.CategoricalDtype):
                    cat_codes: Any = np.tile(df[c].cat.codes.to_numpy(), b_size)
                    frame_dict[c] = pd.Categorical.from_codes(
                        cat_codes,
                        categories=df[c].cat.categories,
                        ordered=df[c].cat.ordered,
                    )
                else:
                    frame_dict[c] = np.tile(df[c].to_numpy(), b_size)
            batch_z = np.asarray(
                ml_predict(model, pd.DataFrame(frame_dict), num_threads=n_cores_eff),
                dtype=np.float64,
            ).reshape(b_size, n_rows)
            batch_y = (
                _back_transform_values(batch_z, smearing_factor=phi) if is_log_arith else batch_z
            )
            if valid_counts is not None:
                mask = np.arange(m0, m1)[:, None] < valid_counts[None, :]
                if q_buf is not None:
                    q_buf[m0:m1] = np.where(mask, batch_z, np.nan)
                sum_norm += np.where(mask, batch_y, 0.0).sum(axis=0)
            else:
                if q_buf is not None:
                    q_buf[m0:m1] = batch_z
                sum_norm += batch_y.sum(axis=0)
        denom: Any = valid_counts.astype(np.float64) if valid_counts is not None else float(width)
        dates_arr = df["date"].to_numpy()
        df_out, dates_unique, order, _ = _reduce_date_means(
            df["value"].to_numpy(dtype=float),
            sum_norm / denom,
            dates_arr,
            log_transform=bool(_cfg.log_transform),
            is_log_geom=is_log_geom,
        )
        if q_buf is not None:
            q_arr = sorted({float(q) for q in (_cfg.return_quantiles or ())})
            q_log_after = bool(_cfg.log_transform)
            if dates_unique and order is not None:
                q_fn = np.nanquantile if valid_counts is not None else np.quantile
                q_mat = q_fn(q_buf[:, order], q_arr, axis=0)
                if q_log_after:
                    q_mat = _geom_back(q_mat)
                for qi, q_col in enumerate(_quantile_column_names(q_arr)):
                    df_out[q_col] = q_mat[qi]
            else:
                dates_rep = np.tile(dates_arr, width)
                flat_q = q_buf.ravel()
                keep = np.isfinite(flat_q) if valid_counts is not None else slice(None)
                q_df = (
                    pd.DataFrame({"date": dates_rep[keep], "_pred": flat_q[keep]})
                    .groupby("date", as_index=True)["_pred"]
                    .quantile(np.asarray(q_arr))
                    .unstack(level=-1)
                )
                df_out = df_out.join(_format_quantiles_df(q_df, q_log_after), how="left")
        tag_kw: dict[str, int] = {"conditional_k": width}
        if strat_cols and df_strata is not None and 0 in pool_strata_map:
            tag_kw["n_strata"] = int(pd.Series(pool_strata_map[0]).nunique())
        return _tag_integration(
            _attach_paired_columns(df_out, df, model, _cfg, **paired_kw),
            "exact",
            **tag_kw,
        )

    if _cfg.method == "exact":
        if (exact_res := _try_rust_exact()) is None:
            raise ConfigError(
                "`method='exact'` could not encode input matrices for the Safe-Rust tree engine "
                "(check for unsupported categorical/non-numeric feature encodings)."
            )
        return exact_res

    if _cfg.method == "auto" and not mc_soft_flags:
        if not exact_blockers and (exact_res := _try_rust_exact()) is not None:
            return exact_res
        if (exact_knn_res := _try_python_exact_knn()) is not None:
            return exact_knn_res

    # 4. Deterministic response-stratified quantized quadrature.
    mc_only_reasons = [
        lbl
        for lbl, active in (
            ("aggregate=False", not _cfg.aggregate),
            ("return_mc_se=True", _cfg.return_mc_se),
            ("block_hours", _cfg.block_hours is not None),
            ("conditional_k", _cfg.conditional_k is not None),
            ("resample_pools", _cfg.resample_pools is not None),
            ("stratify_by", bool(strat_cols)),
        )
        if active
    ]
    if _cfg.method in ("fast", "quantized") or (
        _cfg.method == "auto" and not mc_only_reasons and not mc_soft_flags
    ):
        if _cfg.method in ("fast", "quantized") and mc_only_reasons:
            raise ConfigError(
                f"`method={_cfg.method!r}` cannot be combined with {', '.join(mc_only_reasons)}; use method='mc' (or method='auto')."
            )
        if (exact_res := _try_rust_exact()) is not None:
            return exact_res
        return _normalise_quantized_fast(
            df, resample_df, model, _cfg, variables_resample, **paired_kw
        )

    # 5 & 6. Monte Carlo fallback preparation (lazy: only computed when exact/quadrature declined).
    _block_active = _cfg.block_hours is not None and int(_cfg.block_hours) > 1
    z_pool_map = (
        {s: _standardize_pool_matrix(pv) for s, _, pv, _ in draw_arrays}
        if (_cfg.block_mode == "markov" and _block_active)
        else None
    )
    _cv_unbiased = not (_block_active and _cfg.block_mode == "markov")
    cv_spec = (
        _prepare_control_variate(
            df,
            draw_arrays,
            model,
            n_cores_eff=n_cores_eff,
            is_log_arith=is_log_arith,
            phi=phi,
            df_strata=df_strata,
            knn_map=knn_map,
            predict_fn=ml_predict,
            block_hours=_cfg.block_hours,
        )
        if (_cfg.control_variates and _cfg.aggregate and _cv_unbiased)
        else None
    )
    draw_cycle_cache: dict[tuple[Any, ...], Any] = {}
    if strat_cols and df_strata is not None:
        for stream, _, _, p_strata in draw_arrays:
            if p_strata is not None:
                _stratified_draw_plan(stream, df_strata, p_strata, cycle_cache=draw_cycle_cache)

    def correct_se(result: pd.DataFrame) -> None:
        if not (_cfg.return_mc_se and _cfg.sampling == "balanced"):
            return

        def replicate_se() -> None:
            cfg2 = dataclass_replace(
                _cfg,
                seed=int(np.random.SeedSequence([_cfg.seed, 319]).generate_state(1)[0]),
                return_mc_se=False,
                paired=False,
                return_quantiles=None,
                method="mc",
                _auto_batch=False,
            )
            alternative = _normalise_uncached(df_dated, model, cfg2)["normalised"].reindex(
                result.index
            )
            if _cfg._auto_batch:
                result["_replicate"] = alternative
            else:
                result["mc_se"] = (result["normalised"] - alternative).abs() / np.sqrt(2.0)
                result.attrs["mc_se_method"] = "two_independent_runs"

        if len(draws) != 1:
            replicate_se()
            return
        stream, _, pool = draws[0]
        width = np.full(len(df), len(pool), dtype=np.int64)
        if stream in knn_map:
            idx, counts = knn_map[stream]
            width[:] = idx.shape[1] if counts is None else counts
        elif df_strata is not None and stream in pool_strata_map:
            for _, pos, cands in _stratified_draw_plan(
                stream, df_strata, pool_strata_map[stream], cycle_cache=draw_cycle_cache
            ):
                width[pos] = len(cands)
        if _block_active:
            rows = np.arange(len(width))
            width = width[rows - rows % int(_cfg.block_hours or 1)]
        by_date = pd.Series(width, index=df["date"].to_numpy()).groupby(level=0)
        if (by_date.nunique() > 1).any():
            replicate_se()
            return
        widths = by_date.first().reindex(result.index).to_numpy()
        if _cfg._auto_batch:
            result["_cycle_width"] = widths
        else:
            result["mc_se"] *= _cycle_factor(widths, _cfg.n_samples, _cfg.sample_offset)
            result.loc[widths == 1, "mc_se"] = 0.0

    # 5. Safe-Rust batch Monte Carlo tree evaluator (both aggregate=True and aggregate=False).
    if (
        _rust_ok
        and not _cfg.return_quantiles
        and not _cfg.control_variates
        and len(draws) == 1
        and not df["date"].duplicated().any()
        and (ens := extract_tree_ensemble(model)) is not None
    ):
        stream0, cols0, pool0 = draws[0]
        x_mat, w_mat = ens.prepare_matrix(df), ens.prepare_matrix(pool0)
        if x_mat is not None and w_mat is not None:
            res_set, n_r, n_s = set(cols0), len(df), int(_cfg.n_samples)
            is_res = np.array([1 if c in res_set else 0 for c in ens.feature_names], dtype=np.uint8)
            idx_mat = np.empty((n_r, n_s), dtype=np.int64)
            p_strata0, knn0, z_pool0 = (
                pool_strata_map.get(stream0),
                knn_map.get(stream0),
                (z_pool_map.get(stream0) if z_pool_map is not None else None),
            )
            for d_i, seed_i in enumerate(random_seeds):
                idx_mat[:, d_i] = _draw_sample_indices(
                    stream0,
                    int(seed_i),
                    base_seed=int(_cfg.seed),
                    sample_pos=int(_cfg.sample_offset) + d_i,
                    n_pool=len(pool0),
                    n_rows=n_r,
                    replace=bool(_cfg.replace),
                    sampling=str(_cfg.sampling),
                    df_strata=df_strata,
                    p_strata=p_strata0,
                    block_hours=_cfg.block_hours,
                    block_mode=str(_cfg.block_mode),
                    z_pool=z_pool0,
                    knn_spec=knn0,
                    cycle_cache=draw_cycle_cache,
                )
            bt_mode = (
                (3 if _cfg.back_transform == "smearing" else 1)
                if is_log_arith
                else (2 if is_log_geom else 0)
            )
            if _cfg.aggregate:
                if (
                    rust_out := rust_batch_predict_resampled(
                        ens,
                        x_mat,
                        w_mat,
                        is_res,
                        idx_mat,
                        back_transform_mode=bt_mode,
                        smearing_factor=float(phi),
                    )
                ) is not None:
                    means_r, stds_r = rust_out
                    obs_raw, idx_dt = (
                        df["value"].to_numpy(dtype=float),
                        pd.Index(df["date"].to_numpy(), name="date"),
                    )
                    df_out = pd.DataFrame(
                        {
                            "observed": np.expm1(obs_raw) if _cfg.log_transform else obs_raw,
                            "normalised": means_r,
                        },
                        index=idx_dt,
                    ).sort_index()
                    if _cfg.return_mc_se:
                        df_out["mc_se"] = pd.Series(
                            stds_r / np.sqrt(n_s) if n_s >= 2 else np.full(n_r, np.nan),
                            index=idx_dt,
                        ).sort_index()
                        correct_se(df_out)
                    return _tag_integration(
                        _attach_paired_columns(df_out, df, model, _cfg, **paired_kw),
                        "monte_carlo",
                        n_samples=n_s,
                    )
            elif (
                mat_r := rust_batch_predict_resampled_matrix(
                    ens,
                    x_mat,
                    w_mat,
                    is_res,
                    idx_mat,
                    back_transform_mode=bt_mode,
                    smearing_factor=float(phi),
                )
            ) is not None:
                dates_arr = df["date"].to_numpy()
                date_order = np.argsort(dates_arr, kind="stable")
                seed_order = np.argsort(random_seeds, kind="mergesort")
                sorted_seed_idx = pd.Index([int(s) for s in random_seeds[seed_order]], name="seed")
                obs_raw = df["value"].to_numpy(dtype=float)[date_order]
                obs_vals = (
                    _geom_back(obs_raw)
                    if is_log_geom
                    else (
                        _back_transform_values(obs_raw, smearing_factor=1.0)
                        if is_log_arith
                        else obs_raw
                    )
                )
                idx_dt = pd.Index(dates_arr[date_order], name="date")
                wide_df = pd.DataFrame(
                    mat_r[date_order][:, seed_order], index=idx_dt, columns=sorted_seed_idx
                )
                df_out = pd.concat(
                    [pd.DataFrame({"observed": obs_vals}, index=idx_dt), wide_df], axis=1
                )
                return _tag_integration(df_out, "monte_carlo", n_samples=n_s)

    # 6. Unified Python streaming Monte Carlo fallback.
    df_out = _run_python_mc(
        df,
        resample_df,
        variables_resample,
        draw_arrays,
        pool_strata_map,
        knn_map,
        z_pool_map,
        df_strata,
        random_seeds,
        draw_cycle_cache,
        cv_spec,
        model,
        _cfg,
        phi=phi,
        is_log_arith=is_log_arith,
        is_log_geom=is_log_geom,
        n_cores_eff=n_cores_eff,
        predict_fn=ml_predict,
    )
    correct_se(df_out)
    df_out = _attach_paired_columns(df_out, df, model, _cfg, **paired_kw)
    (log.info if _cfg.verbose else log.debug)("Finished normalisation.")
    return _tag_integration(df_out, "monte_carlo", n_samples=int(_cfg.n_samples))
