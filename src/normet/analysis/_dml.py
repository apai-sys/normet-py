"""Temporally blocked cross-fitted and Robinson Double-ML meteorological normalisation."""

from __future__ import annotations

import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError
from ..utils._config import DEFAULT_SEED, resolve_workers
from ..utils.metrics import _DEFAULT_STATS, _stats_from_arrays
from ..utils.prepare import (
    add_date_variables,
    compute_duan_smearing,
    impute_values,
    log1p_target,
    prepare_data,
    process_date,
)
from ._normalise_shared import (
    _CROSSFIT_DEFAULT_EMBARGO,
    _DML_ANNUAL_CALENDAR_COVARIATES,
    _DML_SLOW_TIME_COVARIATES,
    _TIME_VARS_EXACT,
    _back_transform_values,
    _by_date,
    _compute_paired_series,
    _geom_back,
    _is_time_feature,
    _quantile_column_names,
    _resolve_paired_mode,
)


@dataclass
class CrossFitNormaliseResult:
    """Result container returned by :func:`crossfit_normalise`."""

    normalised: pd.DataFrame
    oof_metrics: pd.DataFrame
    fold_models: list[object]
    n_splits: int
    embargo: int
    paired_mode: str
    log_transform: bool
    back_transform: str
    smearing_factors: list[float] = field(default_factory=list)


CrossFitNormaliseResult.__module__ = "normet.analysis.normalise"


@dataclass
class DMLNormaliseResult:
    """Result container returned by :func:`dml_normalise`."""

    normalised: pd.DataFrame
    oof_metrics: pd.DataFrame
    fold_models: list[object]
    cutoff_days: float
    n_harmonics: int
    n_splits: int
    embargo: int
    paired_mode: str
    log_transform: bool
    back_transform: str
    smearing_factors: list[float] = field(default_factory=list)
    partialling: str = "robinson"
    effective_cutoff_days: float | None = None


DMLNormaliseResult.__module__ = "normet.analysis.normalise"


def _robinson_time_coefficients(
    folds_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    ridge_alpha: float,
    pen_diag: np.ndarray,
    seed: int,
    n_jobs: int = -1,
) -> np.ndarray:
    """Time-basis coefficients of ``y = Phi(t) theta + g(W) + e`` by Robinson (1988) partialling."""
    from sklearn.ensemble import ExtraTreesRegressor

    n_rows = sum(len(f[4]) for f in folds_data)
    resid = np.full((n_rows, folds_data[0][1].shape[1]), np.nan)
    for W_tr, T_tr, W_te, T_te, rows in folds_data:
        et = ExtraTreesRegressor(
            n_estimators=100, min_samples_leaf=20, n_jobs=n_jobs, random_state=int(seed)
        )
        resid[rows] = T_te - et.fit(W_tr, T_tr).predict(W_te)
    ok = np.all(np.isfinite(resid), axis=1)
    ry, rp = resid[ok, 0], resid[ok, 1:]
    if ridge_alpha == 0:
        return np.linalg.lstsq(rp, ry, rcond=None)[0]
    return np.linalg.solve(rp.T @ rp + np.diag(ridge_alpha * len(ry) / 100.0 * pen_diag), rp.T @ ry)


def _numeric_matrix(
    frame: pd.DataFrame, cols: Sequence[str], *, training: pd.DataFrame | None = None
) -> np.ndarray:
    """Fit category codes and missing-value replacements on the training rows only."""
    fit = frame if training is None else training
    out = []
    for c in cols:
        ref = pd.to_numeric(fit[c], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(ref).any():
            arr = pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float)
        else:
            levels = pd.Index(fit[c].dropna().unique())
            ref = pd.Categorical(fit[c], categories=levels).codes.astype(float)
            arr = pd.Categorical(frame[c], categories=levels).codes.astype(float)
            ref[ref < 0] = np.nan
            arr[arr < 0] = np.nan
        finite = ref[np.isfinite(ref)]
        out.append(np.where(np.isfinite(arr), arr, np.median(finite) if finite.size else 0.0))
    return np.column_stack(out) if out else np.empty((len(frame), 0))


def _nuisance_splits(
    dates: pd.DatetimeIndex, n_splits: int, embargo: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Interleave time blocks, buffering whole timestamp groups even with duplicates."""
    unique = dates.unique().sort_values()
    if len(unique) < 2:
        return []
    groups = unique.get_indexer(dates)
    span = (unique[-1] - unique[0]).total_seconds()
    width = min(14 * 86400.0, max(span / (2 * n_splits), 3600.0))
    blocks = ((unique - unique[0]).total_seconds().to_numpy() // width).astype(int)
    for labels in (blocks % n_splits, np.arange(len(unique)) * n_splits // len(unique)):
        splits = []
        grid = np.arange(len(unique))
        for label in np.unique(labels):
            test = labels == label
            prefix = np.r_[0, test.cumsum()]
            train = (
                prefix[np.minimum(grid + embargo + 1, len(grid))]
                == prefix[np.maximum(grid - embargo, 0)]
            )
            if not train.any():
                break
            splits.append((np.flatnonzero(train[groups]), np.flatnonzero(test[groups])))
        else:
            if len(splits) >= 2:
                return splits
    return []


def _prepare_cv_base(
    df: pd.DataFrame,
    target: str,
    cov_list: list[str],
    check_covs: list[str],
    resample_df: pd.DataFrame | None,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    df_base = prepare_data(
        df,
        target=target,
        covariates=cov_list,
        dropna=True,
        split_method="ts",
        train_fraction=1.0,
        seed=seed,
        impute="none",
    ).drop(columns=["set"])
    if missing := [c for c in check_covs if c not in df_base.columns]:
        raise ConfigError(f"Covariate column(s) {missing} not found after date-feature generation.")
    ext_pool: pd.DataFrame | None = None
    if resample_df is not None:
        ext_pool = process_date(resample_df.copy())
        if any(v in check_covs and v not in ext_pool.columns for v in _TIME_VARS_EXACT):
            ext_pool = add_date_variables(ext_pool)
    return df_base, ext_pool


def _prepare_cv_fold(
    df_base: pd.DataFrame,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    *,
    impute: str,
    max_gap: int | None,
    circular_cols: Sequence[str] | None,
    ext_pool: pd.DataFrame | None,
    log_transform: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_fold = df_base.copy()
    labels = np.full(len(df_fold), "embargo", dtype=object)
    labels[tr_idx], labels[te_idx] = "training", "testing"
    df_fold["set"] = labels
    df_fold = impute_values(
        df_fold,
        dropna=False,
        strategy="train_median" if impute == "median" else impute,
        max_gap=max_gap,
        circular_cols=circular_cols,
    )
    df_tr, df_te = df_fold.iloc[tr_idx].copy(), df_fold.iloc[te_idx].copy()
    pool_k = df_fold.drop(columns=["set"]) if ext_pool is None else ext_pool
    if log_transform:
        df_tr, df_te = log1p_target(df_tr, "value"), log1p_target(df_te, "value")
        if ext_pool is None and "value" in pool_k.columns:
            pool_k = log1p_target(pool_k, "value")
    return df_tr, df_te, pool_k


def _fold_stat_row(
    y_fact: np.ndarray,
    y_obs: np.ndarray,
    fold: str | int,
    n_train: int,
    n_test: int,
    test_start: Any,
    test_end: Any,
) -> pd.DataFrame:
    row = _stats_from_arrays(y_fact, y_obs, _DEFAULT_STATS)
    row["fold"], row["n_train"], row["n_test"], row["test_start"], row["test_end"] = (
        str(fold),
        int(n_train),
        int(n_test),
        test_start,
        test_end,
    )
    return row


def _finalize_oof_metrics(
    fold_frames: list[pd.DataFrame],
    fold_stats: list[pd.DataFrame],
    oof_obs_all: list[np.ndarray],
    oof_fact_all: list[np.ndarray],
    *,
    stat_row_fn: Any = _fold_stat_row,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_df = pd.concat(fold_frames, axis=0).sort_index()
    out_df.index.name = "date"
    obs_cat, fact_cat = (
        (np.concatenate(oof_obs_all) if oof_obs_all else np.array([])),
        (np.concatenate(oof_fact_all) if oof_fact_all else np.array([])),
    )
    all_row = stat_row_fn(
        fact_cat,
        obs_cat,
        "all",
        sum(int(r["n_train"].iloc[0]) for r in fold_stats),
        len(obs_cat),
        out_df.index.min(),
        out_df.index.max(),
    )
    oof_metrics = pd.concat([*fold_stats, all_row], ignore_index=True)
    meta = ["fold", "n_train", "n_test", "test_start", "test_end"]
    return out_df, oof_metrics[meta + [c for c in oof_metrics.columns if c not in meta]]


def crossfit_normalise(
    df: pd.DataFrame,
    target: str = "value",
    *,
    covariates: list[str],
    variables_resample: list[str] | None = None,
    backend: str = "lightgbm",
    model_config: dict[str, Any] | None = None,
    n_splits: int = 5,
    embargo: int = _CROSSFIT_DEFAULT_EMBARGO,
    paired: bool | str = "log_ratio",
    paired_floor: float = 1e-6,
    n_samples: int = 300,
    log_transform: bool = False,
    back_transform: str = "geometric",
    stratify_by: str | Sequence[str] | None = None,
    conditional_k: int | None = None,
    conditional_cols: str | Sequence[str] | None = None,
    conditional_on: Mapping[str, Any] | None = None,
    resample_pools: Mapping[str, pd.DataFrame] | None = None,
    resample_df: pd.DataFrame | None = None,
    return_quantiles: Sequence[float] | None = None,
    return_mc_se: bool = False,
    return_discretisation_band: bool = False,
    sampling: str = "iid",
    block_hours: int | None = None,
    control_variates: bool = False,
    block_mode: str = "independent",
    method: str = "auto",
    n_strata: int = 160,
    n_anchors: int = 24,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
    memory_save: bool = False,
    cache: str | Path | None = None,
    impute: str = "train_median",
    max_gap: int | None = 6,
    circular_cols: Sequence[str] | None = None,
    verbose: bool = False,
) -> CrossFitNormaliseResult:
    """Temporally blocked, embargoed out-of-fold meteorological normalisation."""
    from ..model.train import train_model
    from ..utils.cv import blocked_time_cv

    nmod = sys.modules["normet.analysis.normalise"]
    norm_fn, predict_fn, stat_row_fn = nmod.normalise, nmod.ml_predict, nmod._fold_stat_row

    if not covariates:
        raise ValueError("`covariates` must be a non-empty list.")
    cov_list = list(covariates)
    paired_mode_resolved = _resolve_paired_mode(paired, log_transform=log_transform) or "none"
    df_base, ext_pool = _prepare_cv_base(df, target, cov_list, cov_list, resample_df, seed)

    n_cores_eff = resolve_workers(n_cores)
    fold_frames, fold_stats, fold_models, smearing_factors, oof_obs_all, oof_fact_all = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    folds = list(blocked_time_cv(df_base, n_splits=n_splits, embargo=embargo, date_col="date"))
    for k, (tr_idx, te_idx) in enumerate(folds):
        df_tr, df_te, pool_k = _prepare_cv_fold(
            df_base,
            tr_idx,
            te_idx,
            impute=impute,
            max_gap=max_gap,
            circular_cols=circular_cols,
            ext_pool=ext_pool,
            log_transform=log_transform,
        )
        model_k = train_model(
            df=df_tr,
            target="value",
            backend=backend,
            covariates=cov_list,
            model_config=model_config,
            seed=int(seed) + k,
            verbose=bool(verbose and k == 0),
            n_cores=n_cores,
            cache=cache,
        )
        fold_models.append(model_k)
        phi_k = (
            compute_duan_smearing(
                df_tr["value"], predict_fn(model_k, df_tr, num_threads=n_cores_eff)
            )
            if (log_transform and back_transform == "smearing")
            else 1.0
        )
        smearing_factors.append(float(phi_k))

        norm_k = norm_fn(
            df_te,
            model_k,
            covariates=cov_list,
            variables_resample=variables_resample,
            n_samples=n_samples,
            aggregate=True,
            seed=int(seed),
            n_cores=n_cores,
            resample_df=pool_k,
            resample_pools=resample_pools,
            conditional_on=conditional_on,
            stratify_by=stratify_by,
            conditional_k=conditional_k,
            conditional_cols=conditional_cols,
            return_quantiles=return_quantiles,
            return_mc_se=return_mc_se,
            return_discretisation_band=return_discretisation_band,
            log_transform=log_transform,
            back_transform=back_transform,
            smearing_factor=phi_k if (log_transform and back_transform == "smearing") else None,
            paired=paired,
            paired_floor=paired_floor,
            sampling=sampling,
            block_hours=block_hours,
            control_variates=control_variates,
            block_mode=block_mode,
            method=method,
            n_strata=n_strata,
            n_anchors=n_anchors,
            memory_save=memory_save,
            cache=cache,
            verbose=False,
        )
        norm_k["fold"] = int(k)
        fold_frames.append(norm_k)
        if "factual" in norm_k.columns:
            y_fact, y_obs = (
                norm_k["factual"].to_numpy(dtype=float),
                norm_k["observed"].to_numpy(dtype=float),
            )
        else:
            raw_pred = predict_fn(model_k, df_te, num_threads=n_cores_eff)
            y_fact = (
                _back_transform_values(
                    raw_pred, smearing_factor=phi_k if back_transform == "smearing" else 1.0
                )
                if log_transform
                else raw_pred
            )
            y_obs = (
                np.expm1(df_te["value"].to_numpy(dtype=float))
                if log_transform
                else df_te["value"].to_numpy(dtype=float)
            )
        oof_obs_all.append(y_obs)
        oof_fact_all.append(y_fact)
        fold_stats.append(
            stat_row_fn(
                y_fact,
                y_obs,
                k,
                len(df_tr),
                len(df_te),
                df_te["date"].iloc[0],
                df_te["date"].iloc[-1],
            )
        )

    out_df, oof_metrics = _finalize_oof_metrics(
        fold_frames, fold_stats, oof_obs_all, oof_fact_all, stat_row_fn=stat_row_fn
    )
    return CrossFitNormaliseResult(
        normalised=out_df,
        oof_metrics=oof_metrics,
        fold_models=fold_models,
        n_splits=len(folds),
        embargo=int(embargo),
        paired_mode=paired_mode_resolved,
        log_transform=bool(log_transform),
        back_transform=str(back_transform),
        smearing_factors=smearing_factors,
    )


crossfit_normalise.__module__ = "normet.analysis.normalise"


def _build_dml_basis(
    dates: pd.DatetimeIndex,
    *,
    t0: pd.Timestamp,
    span_seconds: float,
    cutoff_days: float,
    n_harmonics: int | None,
) -> tuple[np.ndarray, int]:
    span_s = max(float(span_seconds), 3600.0)
    span_days = span_s / 86400.0
    if n_harmonics is not None:
        k_harm = max(1, int(n_harmonics))
    else:
        k_ideal = max(1, int(round(2.0 * span_days / max(float(cutoff_days), 1.0))))
        k_cap = max(1, min(512, max(1, len(dates) // 8)))
        k_harm = min(k_cap, k_ideal)
        if k_ideal > k_harm:
            eff_cutoff = 2.0 * span_days / float(k_harm)
            warnings.warn(
                f"dml_normalise: harmonic count capped at {k_harm} (requested cutoff_days={cutoff_days:g} "
                f"implies {k_ideal}); effective cutoff is {eff_cutoff:.2f} days. Pass `n_harmonics` "
                "explicitly to override.",
                RuntimeWarning,
                stacklevel=3,
            )
    u_t = (dates - t0).total_seconds().to_numpy(dtype=np.float64) / span_s
    return np.column_stack([np.cos(np.pi * float(k) * u_t) for k in range(1, k_harm + 1)]), k_harm


def dml_normalise(
    df: pd.DataFrame,
    target: str = "value",
    *,
    covariates: list[str],
    variables_resample: list[str] | None = None,
    backend: str = "lightgbm",
    model_config: dict[str, Any] | None = None,
    cutoff_days: float = 30.0,
    n_harmonics: int | None = None,
    ridge_alpha: float = 10.0,
    partialling: str = "robinson",
    n_splits: int = 5,
    embargo: int = _CROSSFIT_DEFAULT_EMBARGO,
    paired: bool | str = "log_ratio",
    paired_floor: float = 1e-6,
    n_samples: int = 300,
    log_transform: bool = False,
    back_transform: str = "geometric",
    stratify_by: str | Sequence[str] | None = None,
    conditional_k: int | None = None,
    conditional_cols: str | Sequence[str] | None = None,
    conditional_on: Mapping[str, Any] | None = None,
    resample_pools: Mapping[str, pd.DataFrame] | None = None,
    resample_df: pd.DataFrame | None = None,
    return_quantiles: Sequence[float] | None = None,
    return_mc_se: bool = False,
    return_discretisation_band: bool = False,
    sampling: str = "iid",
    control_variates: bool = False,
    block_hours: int | None = None,
    block_mode: str = "independent",
    method: str = "auto",
    n_strata: int = 160,
    n_anchors: int = 24,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
    memory_save: bool = False,
    cache: str | Path | None = None,
    impute: str = "train_median",
    max_gap: int | None = 6,
    circular_cols: Sequence[str] | None = None,
    compute_oof_metrics: bool = True,
    verbose: bool = False,
) -> DMLNormaliseResult:
    """Orthogonal partially linear Double-ML meteorological normalisation."""
    from ..model.train import train_model
    from ..utils.cv import blocked_time_cv

    nmod = sys.modules["normet.analysis.normalise"]
    norm_fn, predict_fn, stat_row_fn = nmod.normalise, nmod.ml_predict, nmod._fold_stat_row

    if not covariates:
        raise ConfigError("`covariates` must be a non-empty list.")
    if float(cutoff_days) <= 0.0:
        raise ConfigError(f"`cutoff_days` must be positive, got {cutoff_days!r}.")
    if float(ridge_alpha) < 0.0:
        raise ConfigError(f"`ridge_alpha` must be non-negative, got {ridge_alpha!r}.")
    if partialling not in ("robinson", "time"):
        raise ConfigError(f"`partialling` must be 'robinson' or 'time', got {partialling!r}.")
    if partialling == "time":
        warnings.warn(
            "partialling='time' in dml_normalise() is deprecated and will be removed in 1.0.0 because "
            "single-pass time "
            "regression absorbs seasonal weather confounding (violating Robinson 1988 "
            "orthogonalization); use partialling='robinson' (the default).",
            DeprecationWarning,
            stacklevel=2,
        )

    cov_list = list(covariates)
    tree_covs = [c for c in cov_list if c not in _DML_SLOW_TIME_COVARIATES]
    if not tree_covs:
        raise ConfigError(
            "dml_normalise requires at least one meteorological or cyclical covariate besides the slow time covariates ('date_unix', 'year', 'day_julian')."
        )
    paired_mode_resolved = _resolve_paired_mode(paired, log_transform=log_transform) or "none"
    df_base, ext_pool = _prepare_cv_base(df, target, cov_list, tree_covs, resample_df, seed)
    all_dates = pd.DatetimeIndex(df_base["date"])
    t0 = all_dates.min()
    span_seconds = float((all_dates.max() - t0).total_seconds())
    span_days = span_seconds / 86400.0
    if span_days <= 540.0 and float(cutoff_days) <= 90.0:
        non_annual_tree = [c for c in tree_covs if c not in _DML_ANNUAL_CALENDAR_COVARIATES]
        if non_annual_tree:
            tree_covs = non_annual_tree
    res_vars = (
        [c for c in variables_resample if c in tree_covs]
        if variables_resample is not None
        else [c for c in tree_covs if not _is_time_feature(c)]
    )
    robinson_covs = [c for c in tree_covs if c not in _DML_ANNUAL_CALENDAR_COVARIATES]
    if partialling == "robinson" and not robinson_covs:
        raise ConfigError("Robinson partialling needs at least one non-annual covariate.")

    phi_all, k_harm_used = _build_dml_basis(
        all_dates,
        t0=t0,
        span_seconds=span_seconds,
        cutoff_days=float(cutoff_days),
        n_harmonics=n_harmonics,
    )
    pen_diag = np.array(
        [(float(k) / float(k_harm_used)) ** 2 for k in range(1, k_harm_used + 1)], dtype=np.float64
    )
    n_cores_eff = resolve_workers(n_cores)
    fold_models, smearing_factors, fold_payloads = [], [], []
    folds = list(blocked_time_cv(df_base, n_splits=n_splits, embargo=embargo, date_col="date"))

    def fit_robinson(rows: np.ndarray) -> np.ndarray | None:
        base = df_base.iloc[rows].reset_index(drop=True)
        splits = _nuisance_splits(pd.DatetimeIndex(base["date"]), int(n_splits), int(embargo))
        if not splits:
            warnings.warn(
                "Insufficient timestamps for Robinson cross-fitting with the requested embargo; using a time-only trend for this fit.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
        data = []
        for tr, te in splits:
            train, test, _ = _prepare_cv_fold(
                base,
                tr,
                te,
                impute=impute,
                max_gap=max_gap,
                circular_cols=circular_cols,
                ext_pool=None,
                log_transform=log_transform,
            )
            data.append(
                (
                    _numeric_matrix(train, robinson_covs),
                    np.column_stack([train["value"], phi_all[rows[tr]]]),
                    _numeric_matrix(test, robinson_covs, training=train),
                    np.column_stack([test["value"], phi_all[rows[te]]]),
                    te,
                )
            )
        return _robinson_time_coefficients(
            data, ridge_alpha=ridge_alpha, pen_diag=pen_diag, seed=seed, n_jobs=n_cores_eff
        )

    theta_rob = fit_robinson(np.arange(len(df_base))) if partialling == "robinson" else None
    if theta_rob is None:
        partialling = "time"

    def time_trend(phi_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
        if ridge_alpha == 0:
            return phi_tr @ np.linalg.lstsq(phi_tr, y_tr - y_tr.mean(), rcond=None)[0]
        return phi_tr @ np.linalg.solve(
            phi_tr.T @ phi_tr + np.diag(ridge_alpha * len(y_tr) * pen_diag),
            phi_tr.T @ (y_tr - y_tr.mean()),
        )

    def fit_weather(
        frame: pd.DataFrame, residual: np.ndarray, fold: int
    ) -> tuple[Any, float, np.ndarray]:
        shift = max(4.0, 2.5 - float(np.nanmin(residual))) if log_transform else 0.0
        shifted = frame.assign(value=residual + shift)
        fitted = train_model(
            df=shifted,
            target="value",
            backend=backend,
            covariates=tree_covs,
            model_config=model_config,
            seed=int(seed) + fold,
            verbose=bool(verbose and fold == 0),
            n_cores=n_cores,
            cache=cache,
        )
        return (
            fitted,
            shift,
            np.asarray(predict_fn(fitted, shifted, num_threads=n_cores_eff), dtype=float) - shift,
        )

    for k, (tr_idx, te_idx) in enumerate(folds):
        df_tr, df_te, pool_k = _prepare_cv_fold(
            df_base,
            tr_idx,
            te_idx,
            impute=impute,
            max_gap=max_gap,
            circular_cols=circular_cols,
            ext_pool=ext_pool,
            log_transform=log_transform,
        )
        y_tr, y_te = (
            df_tr["value"].to_numpy(dtype=np.float64),
            df_te["value"].to_numpy(dtype=np.float64),
        )
        phi_tr = phi_all[tr_idx] - phi_all[tr_idx].mean(axis=0, keepdims=True)
        m_tr_zero = (
            phi_all[tr_idx] @ theta_rob if theta_rob is not None else time_trend(phi_tr, y_tr)
        )
        model_k, g_log_shift, g_tr_pred = fit_weather(df_tr, y_tr - m_tr_zero, k)
        fold_models.append(model_k)
        g_fact = np.asarray(predict_fn(model_k, df_te, num_threads=n_cores_eff)) - g_log_shift
        smear = log_transform and back_transform == "smearing"
        phi_smear = compute_duan_smearing(y_tr, m_tr_zero + g_tr_pred) if smear else 1.0
        smearing_factors.append(float(phi_smear))

        oof_g_tr, oof_g_te, oof_smear = g_tr_pred, g_fact, phi_smear
        inner = None
        if compute_oof_metrics and theta_rob is not None:
            inner = fit_robinson(tr_idx)
            inner_trend = phi_all[tr_idx] @ inner if inner is not None else time_trend(phi_tr, y_tr)
            inner_model, inner_shift, oof_g_tr = fit_weather(df_tr, y_tr - inner_trend, k)
            oof_g_te = (
                np.asarray(predict_fn(inner_model, df_te, num_threads=n_cores_eff)) - inner_shift
            )
            oof_smear = compute_duan_smearing(y_tr, inner_trend + oof_g_tr) if smear else 1.0
        if not compute_oof_metrics:
            oof_work = np.full(len(te_idx), np.nan, dtype=np.float64)
        elif inner is not None:
            intercept = np.mean(y_tr - oof_g_tr - phi_all[tr_idx] @ inner)
            oof_work = intercept + phi_all[te_idx] @ inner + oof_g_te
        else:
            aug = np.column_stack([np.ones(len(tr_idx)), phi_all[tr_idx]])
            coef = (
                np.linalg.lstsq(aug, y_tr - oof_g_tr, rcond=None)[0]
                if ridge_alpha == 0
                else np.linalg.solve(
                    aug.T @ aug + np.diag(np.r_[0.0, ridge_alpha * len(tr_idx) / 100.0 * pen_diag]),
                    aug.T @ (y_tr - oof_g_tr),
                )
            )
            oof_work = coef[0] + phi_all[te_idx] @ coef[1:] + oof_g_te
        df_te_res = df_te.copy()
        df_te_res["value"] = 0.0
        g_norm_df = norm_fn(
            df_te_res,
            model_k,
            covariates=tree_covs,
            variables_resample=res_vars,
            n_samples=n_samples,
            aggregate=True,
            seed=int(seed),
            n_cores=n_cores,
            resample_df=pool_k,
            resample_pools=resample_pools,
            conditional_on=conditional_on,
            stratify_by=stratify_by,
            conditional_k=conditional_k,
            conditional_cols=conditional_cols,
            return_quantiles=return_quantiles,
            return_mc_se=return_mc_se,
            return_discretisation_band=return_discretisation_band,
            log_transform=bool(log_transform),
            back_transform="arithmetic" if back_transform == "smearing" else str(back_transform),
            paired=False,
            sampling=sampling,
            control_variates=control_variates,
            block_hours=block_hours,
            block_mode=block_mode,
            method=method,
            n_strata=n_strata,
            n_anchors=n_anchors,
            memory_save=memory_save,
            cache=cache,
            verbose=False,
        )
        te_dates = pd.Index(df_te["date"].to_numpy(), name="date")
        fold_payloads.append(
            {
                "fold": int(k),
                "index": g_norm_df.index,
                "g_norm_df": g_norm_df,
                "g_norm": g_norm_df["normalised"].to_numpy(dtype=np.float64),
                "g_fact": pd.Series(g_fact, index=te_dates)
                .groupby(level=0)
                .mean()
                .reindex(g_norm_df.index)
                .to_numpy(dtype=np.float64),
                "obs": pd.Series(y_te, index=te_dates)
                .groupby(level=0)
                .mean()
                .reindex(g_norm_df.index)
                .to_numpy(dtype=np.float64),
                "phi_te": pd.DataFrame(phi_all[te_idx], index=te_dates)
                .groupby(level=0)
                .mean()
                .reindex(g_norm_df.index)
                .to_numpy(dtype=np.float64),
                "phi_smear": float(phi_smear),
                "shift": g_log_shift,
                "oof": (
                    np.full(len(g_norm_df), np.nan, dtype=np.float64)
                    if not compute_oof_metrics
                    else _by_date(
                        oof_work,
                        te_dates.to_numpy(),
                        log_scale=log_transform,
                        geometric=back_transform == "geometric",
                        smearing_factor=oof_smear,
                    )
                    .reindex(g_norm_df.index)
                    .to_numpy()
                ),
                "observed": _by_date(
                    y_te,
                    te_dates.to_numpy(),
                    log_scale=log_transform,
                    geometric=back_transform == "geometric",
                )
                .reindex(g_norm_df.index)
                .to_numpy(),
                "g_fact_raw": g_fact,
                "dates": te_dates,
                "n_train": int(len(df_tr)),
                "n_test": int(len(df_te)),
                "test_start": df_te["date"].iloc[0],
                "test_end": df_te["date"].iloc[-1],
            }
        )

    res_all = np.concatenate([p["obs"] for p in fold_payloads]) - np.concatenate(
        [p["g_fact"] for p in fold_payloads]
    )
    phi_full = np.column_stack(
        [np.ones(len(res_all), dtype=np.float64), np.vstack([p["phi_te"] for p in fold_payloads])]
    )
    if theta_rob is not None:
        theta_full = np.r_[float(np.mean(res_all - phi_full[:, 1:] @ theta_rob)), theta_rob]
    else:
        theta_full = (
            np.linalg.lstsq(phi_full, res_all, rcond=None)[0]
            if ridge_alpha == 0
            else np.linalg.solve(
                phi_full.T @ phi_full
                + np.diag([0.0, *(float(ridge_alpha) * (max(len(res_all), 1) / 100.0) * pen_diag)]),
                phi_full.T @ res_all,
            )
        )

    fold_frames, fold_stats, oof_obs_all, oof_fact_all = [], [], [], []
    for p in fold_payloads:
        phi_te_aug = np.column_stack([np.ones(len(p["index"]), dtype=np.float64), p["phi_te"]])
        m_te = phi_te_aug @ theta_full
        m_norm = m_te - p["shift"]
        g_norm, g_norm_df = p["g_norm"], p["g_norm_df"]
        smear_use = p["phi_smear"]
        obs_orig, fact_oof_orig = p["observed"], p["oof"]
        row_m = pd.Series(m_te, index=p["index"]).reindex(p["dates"]).to_numpy()
        fact_orig = (
            _by_date(
                row_m + p["g_fact_raw"],
                p["dates"].to_numpy(),
                log_scale=log_transform,
                geometric=back_transform == "geometric",
                smearing_factor=smear_use,
            )
            .reindex(p["index"])
            .to_numpy()
        )
        norm_orig = (
            _back_transform_values(m_norm + np.log1p(g_norm), smearing_factor=smear_use)
            if log_transform
            else m_te + g_norm
        )
        fold_out = pd.DataFrame({"observed": obs_orig, "normalised": norm_orig}, index=p["index"])
        slope = (
            np.where(
                smear_use * np.exp(m_norm) * (1.0 + g_norm) >= 1.0, smear_use * np.exp(m_norm), 0.0
            )
            if log_transform
            else np.ones_like(g_norm)
        )
        if return_mc_se and "mc_se" in g_norm_df.columns:
            mc_se_raw = g_norm_df["mc_se"].to_numpy(dtype=np.float64)
            fold_out["mc_se"] = slope * mc_se_raw
        if return_discretisation_band and "discretisation_band" in g_norm_df.columns:
            band_raw = g_norm_df["discretisation_band"].to_numpy(dtype=np.float64)
            fold_out["discretisation_band"] = slope * band_raw
        if return_quantiles:
            for q_col in _quantile_column_names(sorted({float(q) for q in return_quantiles})):
                if q_col in g_norm_df.columns:
                    q_res = g_norm_df[q_col].to_numpy(dtype=np.float64)
                    fold_out[q_col] = (
                        _geom_back(m_norm + np.log1p(q_res)) if log_transform else (m_te + q_res)
                    )
        if paired is not False and paired is not None:
            fold_out["factual"], fold_out["weather_effect"] = fact_orig, fact_orig - norm_orig
            fold_out["paired"] = _compute_paired_series(
                obs_orig, fact_orig, norm_orig, mode=paired_mode_resolved, floor=float(paired_floor)
            )
        fold_out["fold"] = int(p["fold"])
        fold_frames.append(fold_out)
        oof_obs_all.append(obs_orig)
        oof_fact_all.append(fact_oof_orig)
        fold_stats.append(
            stat_row_fn(
                fact_oof_orig,
                obs_orig,
                p["fold"],
                p["n_train"],
                p["n_test"],
                p["test_start"],
                p["test_end"],
            )
        )

    out_df, oof_metrics = _finalize_oof_metrics(
        fold_frames, fold_stats, oof_obs_all, oof_fact_all, stat_row_fn=stat_row_fn
    )
    return DMLNormaliseResult(
        normalised=out_df,
        oof_metrics=oof_metrics,
        fold_models=fold_models,
        cutoff_days=float(cutoff_days),
        n_harmonics=k_harm_used,
        effective_cutoff_days=2 * max(span_days, 1 / 24) / k_harm_used,
        n_splits=len(folds),
        embargo=int(embargo),
        paired_mode=paired_mode_resolved,
        log_transform=bool(log_transform),
        back_transform=str(back_transform),
        smearing_factors=smearing_factors,
        partialling=partialling,
    )


dml_normalise.__module__ = "normet.analysis.normalise"
