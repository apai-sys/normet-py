"""TreeSHAP attribution, temporally blocked cross-fitted decomposition, and summary diagnostics."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError, ModelError
from ..foundation.estimator import is_chronos_backend, resolve_n_samples
from ..utils._omp import tree_threads
from ..utils.features import extract_features, model_feature_names
from ..utils.prepare import log1p_target, process_date
from ._decompose_core import (
    _MET_RESULT_COLUMNS,
    DecomposeConfig,
    _attribution_method,
    _date_result_frame,
    _effective_cores,
    _ensure_time_vars,
    _lmdi_weight,
    _met_result,
    _ordered_time_features,
    _players_from_groups,
    _resolve_config,
    _validate_shared_options,
)
from .normalise import _is_time_feature


def _impute_from_train(train: pd.DataFrame, frames: Sequence[pd.DataFrame]) -> list[pd.DataFrame]:
    medians = {
        str(c): float(train[c].median())
        for c in train.select_dtypes(include=[np.number]).columns
        if train[c].isna().any()
    }
    modes = {
        str(c): m.iloc[0]
        for c in train.select_dtypes(include=["object", "category"]).columns
        if train[c].isna().any() and not (m := train[c].mode(dropna=True)).empty
    }
    filled: list[pd.DataFrame] = []
    for frame in frames:
        out = frame.copy()
        for col, med in medians.items():
            if col in out.columns:
                try:
                    out[col] = out[col].fillna(med)
                except (TypeError, ValueError):
                    out[col] = out[col].astype(float).fillna(med)
        for col, mode in modes.items():
            if col in out.columns:
                out[col] = out[col].fillna(mode)
        filled.append(out)
    return filled


def cross_fit_decompose(
    df: pd.DataFrame,
    *,
    target: str = "value",
    covariates: Sequence[str],
    backend: str = "lightgbm",
    method: str = "meteorology",
    n_folds: int = 5,
    block_freq: str | None = None,
    embargo_hours: float = 0.0,
    resample_pool: str = "full",
    config: DecomposeConfig | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Out-of-fold temporally blocked decomposition to prevent emission absorption.

    Equal timestamps stay together. Reconstruct emission totals by adding
    emi_base, emi_fold_offset, emi_noise and the time contributions. For
    multiplicative reconstruction multiply 1 + emi_base by the time factors,
    emi_fold_offset_factor and emi_noise_factor, then subtract one.
    """
    _cfg = _resolve_config(
        config=config, target=target, covariates=list(covariates), backend=backend, **kwargs
    )
    _cfg.n_samples = resolve_n_samples(_cfg.n_samples, _cfg.backend)
    _validate_shared_options(_cfg)
    if is_chronos_backend(_cfg.backend):
        raise ConfigError("`cross_fit_decompose` applies to trained AutoML backends, not chronos.")
    if method not in ("emission", "meteorology", "emission_shapley"):
        raise ConfigError(
            f"Unsupported `method` {method!r}: expected 'meteorology', 'emission', or 'emission_shapley'."
        )
    if resample_pool not in ("full", "train"):
        raise ConfigError(f"`resample_pool` must be 'full' or 'train', got {resample_pool!r}.")
    if float(embargo_hours) < 0.0:
        raise ConfigError(f"`embargo_hours` must be non-negative, got {embargo_hours!r}.")
    if not _cfg.covariates:
        raise ConfigError("`covariates` must be non-empty.")
    if df is None:
        raise DataError("`df` must be provided.")
    if method == "meteorology":
        _attribution_method(_cfg)

    work = process_date(df.copy()) if "date" not in df.columns else df.copy()
    if "date" not in work.columns or _cfg.target not in work.columns:
        raise DataError(f"`df` must contain 'date' and target column {_cfg.target!r}.")
    if _cfg.target != "value":
        work = work.rename(columns={_cfg.target: "value"})
    work = (
        work.loc[work["date"].notna() & work["value"].notna()]
        .sort_values("date")
        .reset_index(drop=True)
    )
    if work.empty:
        raise DataError("No valid dated observations available for `cross_fit_decompose`.")
    use_covs = [str(c) for c in _cfg.covariates]
    work = _ensure_time_vars(work, use_covs, _cfg.verbose)
    if not (use_covs := [c for c in use_covs if c in work.columns]):
        raise DataError("No requested covariates found in `df`.")

    is_log_work, work_fit = bool(_cfg.log_transform), work.copy()
    if _cfg.scale == "multiplicative" and not is_log_work:
        if (work_fit["value"].to_numpy(dtype=float) < 0.0).any():
            raise DataError("Cannot apply scale='multiplicative' with negative target values.")
        work_fit, is_log_work = log1p_target(work_fit, "value"), True

    if block_freq is not None:
        folds: list[np.ndarray] = [
            grp.index.to_numpy(dtype=int)
            for _, grp in work_fit.groupby(pd.Grouper(key="date", freq=block_freq), sort=True)
            if not grp.empty
        ]
    else:
        starts = np.flatnonzero(~work_fit["date"].duplicated().to_numpy())
        if int(n_folds) < 2 or int(n_folds) > len(starts):
            raise ConfigError(
                f"`n_folds` must be between 2 and the number of timestamps ({len(starts)}), got {n_folds}."
            )
        cuts = [chunk[0] for chunk in np.array_split(starts, int(n_folds))[1:]]
        folds = list(np.split(np.arange(len(work_fit)), cuts))
    if len(folds) < 2:
        raise DataError("Temporal partitioning produced fewer than 2 non-empty folds.")

    _dmod = sys.modules["normet.analysis.decomposition"]
    train_model = _dmod.train_model
    dates, delta = pd.DatetimeIndex(work_fit["date"]), pd.Timedelta(hours=float(embargo_hours))
    dispatch = {
        "meteorology": _dmod.decom_met,
        "emission": _dmod.decom_emi,
        "emission_shapley": _dmod.decom_emi_shapley,
    }[method]
    parts: list[pd.DataFrame] = []
    for f_idx, test_idx in enumerate(folds):
        if float(embargo_hours) > 0.0:
            train_mask = np.asarray(
                (dates < (dates[test_idx].min() - delta))
                | (dates > (dates[test_idx].max() + delta)),
                dtype=bool,
            )
        else:
            train_mask = np.ones(len(work_fit), dtype=bool)
            train_mask[test_idx] = False
        if not train_mask.any():
            raise DataError(
                f"Fold {f_idx} has zero training rows after embargo ({embargo_hours} h)."
            )
        df_tr_raw, df_te_raw = (
            work_fit.iloc[train_mask].reset_index(drop=True),
            work_fit.iloc[test_idx].reset_index(drop=True),
        )
        if _cfg.resample_df is not None:
            df_train, df_test = _impute_from_train(df_tr_raw, [df_tr_raw, df_te_raw])
            fold_pool = _cfg.resample_df
        else:
            df_train, df_test, fold_pool = _impute_from_train(
                df_tr_raw,
                [df_tr_raw, df_te_raw, work_fit if resample_pool == "full" else df_tr_raw],
            )
        fold_model = train_model(
            df=df_train,
            target="value",
            backend=_cfg.backend or "lightgbm",
            covariates=use_covs,
            model_config=_cfg.model_config,
            seed=_cfg.seed + f_idx,
            verbose=_cfg.verbose,
            n_cores=_cfg.n_cores,
            cache=_cfg.cache,
        )
        fold_cfg = _resolve_config(
            config=_cfg,
            target="value",
            covariates=use_covs,
            resample_df=fold_pool,
            log_transform=is_log_work,
        )
        parts.append(dispatch(df_test, model=fold_model, config=fold_cfg))

    stitched = pd.concat(parts, axis=0).sort_index()
    if method == "meteorology":
        stitched["met_total"] = stitched["observed"] - stitched["emi_total"]
        stitched["met_base"] = float(stitched["met_total"].mean())
        c_cols = [
            c
            for c in stitched.columns
            if c not in _MET_RESULT_COLUMNS
            and not _is_time_feature(str(c))
            and not str(c).endswith(("_se", "_factor"))
        ]
        c_sum = stitched[c_cols].sum(axis=1) if c_cols else 0.0
        stitched["met_noise"] = stitched["met_total"] - (stitched["met_base"] + c_sum)
        if _cfg.include_diagnostics:
            stitched["predicted"], stitched["met_explained"], stitched["residual"] = (
                stitched["emi_total"] + c_sum,
                c_sum,
                stitched["observed"] - (stitched["emi_total"] + c_sum),
            )
    elif "emi_base" in stitched.columns and "emi_noise" in stitched.columns:
        comp_cols = [
            c for c in _ordered_time_features(use_covs, stitched.columns) if c in stitched.columns
        ]
        # A fold intercept is not a player. Keep its contrast separate, even
        # when an exact pool makes the within-fold baseline noise zero.
        local = stitched["emi_base"].to_numpy(dtype=float)
        if _cfg.scale == "multiplicative":
            total = stitched["emi_total"].to_numpy(dtype=float)
            z_local = np.log1p(local)
            z_global = float(z_local.mean())
            global_base = float(np.expm1(z_global))
            w = _lmdi_weight(total, np.full_like(total, global_base))
            ratio = w / _lmdi_weight(total, local)
            terms = set(comp_cols) | {f"{c}_main" for c in comp_cols} | {"emi_noise"}
            for name in stitched.columns:
                if name in terms or (":" in name and name.split(":", 1)[0] in comp_cols):
                    stitched[name] = stitched[name].to_numpy(dtype=float) * ratio
            stitched["emi_fold_offset"] = w * (z_local - z_global)
            stitched["emi_fold_offset_factor"] = np.exp(z_local - z_global)
            stitched["emi_noise_factor"] = np.exp(stitched["emi_noise"] / w)
        else:
            global_base = float(local.mean())
            stitched["emi_fold_offset"] = local - global_base
        stitched["emi_base"] = global_base
    return stitched


def _predict_tree_contrib(
    model: object, X: pd.DataFrame, feat_names: list[str], n_cores: int | None
) -> np.ndarray:
    pred_fn = getattr(model, "predict_contrib", None)
    if callable(pred_fn):
        try:
            arr = np.asarray(pred_fn(X, num_threads=n_cores), dtype=float)
        except TypeError:
            arr = np.asarray(pred_fn(X), dtype=float)
    else:
        inner = (
            getattr(getattr(model, "model", None), "estimator", None)
            or getattr(model, "model", None)
            or model
        )
        booster = getattr(inner, "booster_", None)
        cap = tree_threads(None)
        threads = {} if cap is None else {"num_threads": cap}
        if inner.__class__.__name__.startswith("LGBM") and callable(
            inner_pred := getattr(inner, "predict", None)
        ):
            arr = np.asarray(inner_pred(X, pred_contrib=True, **threads), dtype=float)
        elif hasattr(inner, "get_booster"):
            import xgboost as xgb

            try:
                dmat = xgb.DMatrix(X, feature_names=feat_names, enable_categorical=True)
            except (TypeError, ValueError):
                dmat = xgb.DMatrix(X.to_numpy(dtype=float), feature_names=feat_names)
            arr = np.asarray(inner.get_booster().predict(dmat, pred_contribs=True), dtype=float)
        elif booster is not None and callable(getattr(booster, "predict", None)):
            try:
                arr = np.asarray(booster.predict(X, pred_contrib=True, **threads), dtype=float)
            except (TypeError, ValueError):
                arr = np.asarray(
                    booster.predict(X.to_numpy(dtype=float), pred_contrib=True, **threads),
                    dtype=float,
                )
        else:
            raise ModelError(
                f"Model type {type(model).__name__!r} does not expose TreeSHAP pred_contrib."
            )
    expected_shape = (len(X), len(feat_names) + 1)
    if arr.ndim != 2 or arr.shape != expected_shape:
        raise ModelError(
            f"TreeSHAP contribution shape mismatch: expected {expected_shape}, got {arr.shape}."
        )
    return arr


def decom_met_treeshap(
    df: pd.DataFrame,
    model: object,
    *,
    target: str = "value",
    groups: Mapping[str, Sequence[str]] | None = None,
    include_diagnostics: bool = True,
    log_transform: bool = False,
    scale: str = "additive",
    n_cores: int | None = None,
) -> pd.DataFrame:
    """Observational path-dependent TreeSHAP meteorological attribution for tree models."""
    if df is None:
        raise DataError("`df` must be provided.")
    if scale not in ("additive", "multiplicative"):
        raise ConfigError(f"`scale` must be 'additive' or 'multiplicative', got {scale!r}.")
    work = process_date(df.copy()) if "date" not in df.columns else df.copy()
    if "date" not in work.columns or target not in work.columns:
        raise DataError(f"`df` must contain 'date' and target column {target!r}.")
    work = work.loc[work["date"].notna()].sort_values("date").reset_index(drop=True)
    _dmod = sys.modules.get("normet.analysis.decomposition")
    _model_feature_names = (
        getattr(_dmod, "model_feature_names", model_feature_names)
        if _dmod is not None
        else model_feature_names
    )
    _extract_features = (
        getattr(_dmod, "extract_features", extract_features)
        if _dmod is not None
        else extract_features
    )
    _predict_contrib = (
        getattr(_dmod, "_predict_tree_contrib", _predict_tree_contrib)
        if _dmod is not None
        else _predict_tree_contrib
    )
    try:
        feat_names = [str(c) for c in _model_feature_names(model)]
    except Exception:
        try:
            feat_names = [str(c) for c in _extract_features(model)]
        except Exception as exc:
            raise ModelError("Could not extract feature names from `model` for TreeSHAP.") from exc
    work = _ensure_time_vars(work, feat_names, False)
    if missing := [f for f in feat_names if f not in work.columns]:
        raise DataError(f"`df` is missing model features required for TreeSHAP: {missing}")

    obs_raw = pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=float)
    obs_conc = np.maximum(np.expm1(obs_raw), 0.0) if log_transform else obs_raw
    arr = _predict_contrib(model, work[feat_names], feat_names, _effective_cores(n_cores))
    shap_by_feat = {f: arr[:, i] for i, f in enumerate(feat_names)}
    emi_raw = arr[:, -1].copy() + sum(
        (shap_by_feat[t] for t in feat_names if _is_time_feature(t)), np.zeros(len(work))
    )
    met_feats = [f for f in feat_names if not _is_time_feature(f)]
    raw_contribs = (
        {
            name: np.sum([shap_by_feat[f] for f in g_feats], axis=0)
            for name, g_feats in _players_from_groups(groups, met_feats)
        }
        if groups is not None
        else {f: shap_by_feat[f] for f in met_feats}
    )

    factor_cols: dict[str, np.ndarray] | None = None
    if log_transform or scale == "multiplicative":
        pred_raw = emi_raw + sum(raw_contribs.values(), np.zeros(len(work)))
        if log_transform:
            z_emi = np.maximum(emi_raw, 0.0)
            z_pred = np.maximum(pred_raw, 0.0)
            raw_dz_total = pred_raw - emi_raw
            eff_dz_total = z_pred - z_emi
            clamp_ratio = np.divide(
                eff_dz_total, raw_dz_total, out=(emi_raw > 0).astype(float), where=raw_dz_total != 0
            )
            dz_contribs = {k: v * clamp_ratio for k, v in raw_contribs.items()}
            emi_total = np.maximum(np.expm1(z_emi), 0.0)
            pred_c = np.maximum(np.expm1(z_pred), 0.0)
        else:
            emi_total = np.maximum(emi_raw, 0.0)
            pred_c = np.maximum(pred_raw, 0.0)
            z_emi, z_pred = np.log1p(emi_total), np.log1p(pred_c)
            raw_dc_total = pred_raw - emi_raw
            # log1p secant via its reciprocal logarithmic mean, including ties.
            conv_ratio = np.divide(
                pred_c - emi_total,
                raw_dc_total,
                out=(emi_raw > 0).astype(float),
                where=raw_dc_total != 0,
            ) / _lmdi_weight(pred_c, emi_total)
            dz_contribs = {k: v * conv_ratio for k, v in raw_contribs.items()}
        w = _lmdi_weight(pred_c, emi_total)
        contributions = {k: w * dz for k, dz in dz_contribs.items()}
        if scale == "multiplicative":
            factor_cols = {f"{k}_factor": np.exp(dz) for k, dz in dz_contribs.items()}
    else:
        emi_total = emi_raw
        contributions = raw_contribs

    return _met_result(
        _date_result_frame(work["date"].to_numpy(), obs_conc),
        emi_total,
        contributions,
        include_diagnostics=include_diagnostics,
        factors=factor_cols,
    )


def compare_attributions(
    interventional: pd.DataFrame, conditional: pd.DataFrame, *, cols: Sequence[str] | None = None
) -> pd.DataFrame:
    """Compare interventional vs. conditional/TreeSHAP attribution tables on shared timestamps."""
    a = interventional.set_index("date") if "date" in interventional.columns else interventional
    b = conditional.set_index("date") if "date" in conditional.columns else conditional
    if (shared_idx := a.index.intersection(b.index)).empty:
        raise DataError("`interventional` and `conditional` share no overlapping timestamps.")
    skip = set(_MET_RESULT_COLUMNS) | {"emi_base", "emi_noise"}
    comp_cols = (
        [str(c) for c in cols]
        if cols is not None
        else [
            c
            for c in a.columns
            if c in b.columns
            and c not in skip
            and not _is_time_feature(str(c))
            and not str(c).endswith(("_se", "_factor", "_ci_low", "_ci_high"))
            and pd.api.types.is_numeric_dtype(a[c])
            and pd.api.types.is_numeric_dtype(b[c])
        ]
    )
    if not comp_cols:
        raise DataError("No shared numeric contribution columns to compare.")
    rows: list[dict[str, Any]] = []
    for col in comp_cols:
        va = pd.to_numeric(a.loc[shared_idx, col], errors="coerce").to_numpy(dtype=float)
        vb = pd.to_numeric(b.loc[shared_idx, col], errors="coerce").to_numpy(dtype=float)
        fin = np.isfinite(va) & np.isfinite(vb)
        va_f, vb_f = va[fin], vb[fin]
        diff = va_f - vb_f
        std_a, std_b = (
            (float(np.std(va_f)) if va_f.size else float("nan")),
            (float(np.std(vb_f)) if vb_f.size else float("nan")),
        )
        rmse = float(np.sqrt(np.mean(diff**2))) if diff.size else float("nan")
        corr = (
            float(np.corrcoef(va_f, vb_f)[0, 1])
            if va_f.size >= 2 and std_a > 1e-12 and std_b > 1e-12
            else float("nan")
        )
        valid_a = np.isfinite(std_a) and std_a > 1e-12
        rows.append(
            {
                "component": col,
                "pearson_r": corr,
                "rmse": rmse,
                "mae": float(np.mean(np.abs(diff))) if diff.size else float("nan"),
                "mean_diff": float(np.mean(diff)) if diff.size else float("nan"),
                "std_interventional": std_a,
                "std_conditional": std_b,
                "std_ratio": std_b / std_a if valid_a else float("nan"),
                "ood_discrepancy": rmse / std_a if valid_a else float("nan"),
            }
        )
    return pd.DataFrame(rows).set_index("component")


def summarize_attribution(
    decom_df: pd.DataFrame,
    *,
    cols: Sequence[str] | None = None,
    freq: str | None = None,
    min_coverage: float = 0.0,
    weight_by_count: bool = True,
) -> pd.DataFrame:
    """Summarize signed and absolute attribution shares with timescale & coverage controls.

    Addresses temporal-cancellation sensitivity in grouped Shapley / sequential
    decompositions (where daily or weekly averaging cancels local diurnal reversals more
    than synoptic/trajectory terms) and prevents partial boundary periods from receiving
    equal weight:

    * ``freq=None`` summarises at the native row resolution of ``decom_df``.
    * ``freq='D'`` / ``'W'`` / ``'MS'`` first averages signed contributions within each
      period, filters periods whose valid count is below ``min_coverage`` of the median
      period count, and weights period absolute values by valid row count when
      ``weight_by_count=True``.
    * Attaches ``df.attrs['interpretation_note']`` clarifying that ``share_abs_pct``
      measures model attribution dependency rather than physical mass/source apportionment.
    """
    if not (0.0 <= float(min_coverage) <= 1.0):
        raise ConfigError(f"`min_coverage` must lie in [0, 1], got {min_coverage!r}.")
    work = decom_df.copy()
    if "date" in work.columns and not isinstance(work.index, pd.DatetimeIndex):
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.loc[work["date"].notna()].set_index("date")
    work = work.sort_index()

    skip = set(_MET_RESULT_COLUMNS) | {"emi_base", "emi_noise", "emi_total"}
    if cols is not None:
        use_cols = [str(c) for c in cols]
        missing = [c for c in use_cols if c not in work.columns]
        if missing:
            raise DataError(f"Attribution column(s) not found in `decom_df`: {missing}")
    else:
        use_cols = [
            str(c)
            for c in work.columns
            if str(c) not in skip
            and not str(c).endswith(("_se", "_factor", "_ci_low", "_ci_high"))
            and pd.api.types.is_numeric_dtype(work[c])
        ]
    if not use_cols:
        raise DataError("No numeric attribution component columns found to summarize.")

    mat_df = work[use_cols].apply(pd.to_numeric, errors="coerce")
    valid_rows = mat_df.notna().all(axis=1)
    mat_df = mat_df.loc[valid_rows]
    if mat_df.empty:
        raise DataError("No finite rows available across the selected attribution columns.")

    n_native = len(mat_df)
    n_periods_kept = n_native
    n_periods_dropped = 0
    weights: np.ndarray
    if freq is not None:
        if not isinstance(mat_df.index, pd.DatetimeIndex):
            raise ConfigError("`freq` resampling requires a DatetimeIndex or 'date' column.")
        grp = mat_df.resample(freq)
        counts = grp.size()
        non_empty = counts[counts > 0]
        if non_empty.empty:
            raise DataError(f"Resampling at freq={freq!r} produced no non-empty periods.")
        ref_count = float(np.median(non_empty.to_numpy(dtype=float)))
        min_req = float(min_coverage) * ref_count
        keep_mask = (counts > 0) & (
            counts.astype(float) >= max(1.0, min_req) if min_coverage > 0 else counts > 0
        )
        n_periods_dropped = int((counts > 0).sum() - keep_mask.sum())
        agg_df = grp.mean().loc[keep_mask]
        kept_counts = counts.loc[keep_mask].to_numpy(dtype=float)
        if agg_df.empty:
            raise DataError(
                f"All periods were filtered out by min_coverage={min_coverage!r} at freq={freq!r}."
            )
        n_periods_kept = len(agg_df)
        vals = agg_df.to_numpy(dtype=float)
        weights = (
            kept_counts / float(np.sum(kept_counts))
            if weight_by_count
            else np.full(n_periods_kept, 1.0 / n_periods_kept)
        )
    else:
        vals = mat_df.to_numpy(dtype=float)
        weights = np.full(n_native, 1.0 / float(n_native), dtype=float)

    mean_signed = weights @ vals
    mean_abs = weights @ np.abs(vals)
    total_abs = float(np.sum(mean_abs))
    shares = 100.0 * mean_abs / total_abs if total_abs > 1e-15 else np.zeros_like(mean_abs)

    rows = []
    for j, col in enumerate(use_cols):
        vj = vals[:, j]
        mu_j = float(mean_signed[j])
        var_j = float(np.sum(weights * ((vj - mu_j) ** 2)))
        rows.append(
            {
                "component": col,
                "mean_signed": mu_j,
                "std": float(np.sqrt(max(var_j, 0.0))),
                "mean_abs": float(mean_abs[j]),
                "share_abs_pct": float(shares[j]),
                "n_valid_rows": int(n_native),
                "n_periods": int(n_periods_kept),
            }
        )
    out = pd.DataFrame(rows).set_index("component")
    out.attrs["freq"] = freq or "native"
    out.attrs["weight_by_count"] = bool(weight_by_count)
    out.attrs["min_coverage"] = float(min_coverage)
    out.attrs["n_periods_dropped"] = int(n_periods_dropped)
    out.attrs["total_mean_abs"] = total_abs
    out.attrs["interpretation_note"] = (
        "share_abs_pct measures each component's share of total mean absolute model attribution "
        "at the chosen aggregation timescale; it is not a physical mass fraction or causal source share."
    )
    return out


cross_fit_decompose.__module__ = "normet.analysis.decomposition"
decom_met_treeshap.__module__ = "normet.analysis.decomposition"
compare_attributions.__module__ = "normet.analysis.decomposition"
summarize_attribution.__module__ = "normet.analysis.decomposition"
