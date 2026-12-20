# src/normet/analysis/mediation.py
"""Causal mediation and dispersion-elimination methods for bidirectional meteorology (Trap 1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError
from ..core.hac import _andrews_bartlett_lags, _default_hac_lags
from ..utils._config import DEFAULT_SEED
from ..utils.prepare import add_date_variables, process_date
from .normalise import (
    _CROSSFIT_DEFAULT_EMBARGO,
    _extract_strata,
    _is_time_feature,
    _parse_stratify_by,
    _standardize_for_knn,
    crossfit_normalise,
    dml_normalise,
    normalise,
)
from .trend import theil_sen

__all__ = [
    "PathConditionalResult",
    "ThermalMediationAudit",
    "TracerRatioResult",
    "normalise_path_conditional",
    "audit_thermal_mediation",
    "normalise_tracer_ratio",
]

_DEFAULT_TIME_COLS: tuple[str, ...] = ("date_unix", "day_julian", "weekday", "hour")


def _ensure_dated_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy sorted by a clean ``date`` column."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise DataError("Input DataFrame must be non-empty.")
    work = df.copy()
    if "date" not in work.columns:
        if isinstance(work.index, pd.DatetimeIndex):
            work = work.reset_index().rename(columns={work.index.name or "index": "date"})
        else:
            raise DataError("Input DataFrame must contain a 'date' column or DatetimeIndex.")
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.loc[work["date"].notna()].sort_values("date").reset_index(drop=True)
    if work.empty:
        raise DataError("Input DataFrame contains no valid timestamps.")
    return work


def _temp_to_celsius(values: np.ndarray, temp_unit: str = "auto") -> tuple[np.ndarray, str]:
    arr = np.asarray(values, dtype=np.float64)
    if temp_unit not in ("auto", "C", "K"):
        raise ConfigError(f"`temp_unit` must be 'auto', 'C', or 'K', got {temp_unit!r}.")
    fin = arr[np.isfinite(arr)]
    if temp_unit == "K" or (temp_unit == "auto" and fin.size > 0 and float(np.median(fin)) > 150.0):
        return arr - 273.15, "K"
    return arr.copy(), "C"


def _safe_theil_sen_per_year(series: pd.Series) -> float:
    """Theil-Sen slope per year, or NaN when the series has no time axis to give one.

    The per-step slope is not a fallback: on an undated index it would be read,
    and reported, as a rate per year.
    """
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 10:
        return float("nan")
    from .trend import _auto_backend

    try:
        res = theil_sen(clean, backend=_auto_backend())
    except Exception:
        return float("nan")
    per_year = res.slope_per_year
    return float(per_year) if per_year is not None and np.isfinite(per_year) else float("nan")


def _conditional_support_metrics(
    df: pd.DataFrame,
    pool: pd.DataFrame,
    cond_cols: Sequence[str],
    k: int,
    stratify_by: str | Sequence[str] | None = None,
) -> dict[str, float | bool | int]:
    cols = [
        c
        for c in cond_cols
        if c in df.columns
        and c in pool.columns
        and pd.api.types.is_numeric_dtype(df[c])
        and pd.api.types.is_numeric_dtype(pool[c])
    ]
    n_pool = len(pool)
    if not cols or n_pool == 0 or len(df) == 0:
        return {
            "n_cond_cols": len(cols),
            "k": int(k),
            "n_pool": int(n_pool),
            "effective_pool_fraction": 0.0,
            "mean_knn_distance": float("nan"),
            "p95_knn_distance": float("nan"),
            "support_ok": False,
        }
    from scipy.spatial import cKDTree

    target_z, pool_z = _standardize_for_knn(df, pool, cols)
    pool_raw = pool[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    pool_fin_mask = np.all(np.isfinite(pool_raw), axis=1)
    if not np.any(pool_fin_mask):
        pool_fin_mask = np.ones(n_pool, dtype=bool)
    pool_z_fin = pool_z[pool_fin_mask]
    strata = _parse_stratify_by(stratify_by)
    target_groups = _extract_strata(df, strata, label="df") if strata else np.zeros(len(df))
    pool_groups = _extract_strata(pool, strata, label="pool") if strata else np.zeros(n_pool)
    kth = np.empty(len(df), dtype=float)
    k_eff = min(int(k), len(pool_z_fin))
    fallback = False
    for group in np.unique(target_groups):
        target_mask = target_groups == group
        candidates = pool_z[(pool_groups == group) & pool_fin_mask] if strata else pool_z_fin
        if not len(candidates):
            candidates = pool_z_fin
            fallback = True
        width = min(int(k), len(candidates))
        k_eff = min(k_eff, width)
        kth[target_mask] = cKDTree(candidates).query(target_z[target_mask], k=[width])[0][:, 0]
    complete = len(cols) == len(cond_cols) and bool(
        np.isfinite(df[cols].to_numpy(dtype=float)).all()
        and np.isfinite(pool[cols].to_numpy(dtype=float)).all()
    )
    norm_d = kth / float(np.sqrt(len(cols)))
    p95_d = float(np.percentile(norm_d, 95.0))
    return {
        "n_cond_cols": len(cols),
        "k": int(k_eff),
        "n_pool": int(n_pool),
        "effective_pool_fraction": float(k_eff / max(1, n_pool)),
        "mean_knn_distance": float(np.mean(norm_d)),
        "p95_knn_distance": p95_d,
        "used_stratum_fallback": fallback,
        "support_ok": bool(complete and not fallback and p95_d <= 1.25 and k_eff >= 15),
    }


def _ols_hac_cov(
    X: np.ndarray,
    y: np.ndarray,
    *,
    ridge_mask: np.ndarray | None = None,
    ridge_alpha: float = 1e-8,
    bandwidth: str = "andrews",
    maxlags: int | None = None,
    segments: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n, p = X.shape
    if n <= p + 2:
        raise DataError(f"Insufficient observations ({n}) for {p} design columns.")
    xtx = X.T @ X
    if ridge_mask is not None and ridge_alpha > 0.0:
        xtx = xtx + np.diag(np.where(ridge_mask, float(ridge_alpha), 0.0))
    try:
        inv_xtx = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        inv_xtx = np.linalg.pinv(xtx)
    beta = inv_xtx @ (X.T @ y)
    resid = y - X @ beta
    scores = X * resid[:, None]
    if maxlags is not None:
        lags = max(0, min(int(maxlags), n - 2))
    elif bandwidth == "andrews":
        lags = _andrews_bartlett_lags(resid)
    elif bandwidth == "newey_west":
        lags = _default_hac_lags(n)
    else:
        raise ConfigError(
            f"Unknown HAC bandwidth {bandwidth!r}; expected 'andrews' or 'newey_west'."
        )
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        left, right = scores[lag:], scores[:-lag]
        if segments is not None:
            same = segments[lag:] == segments[:-lag]
            left, right = left[same], right[same]
        gamma_l = left.T @ right
        meat = meat + (1.0 - float(lag) / float(lags + 1)) * (gamma_l + gamma_l.T)
    cov = (float(n) / float(max(1, n - p))) * (inv_xtx @ meat @ inv_xtx)
    return beta, cov, resid, int(lags)


def _ols_hac_inference(
    X: np.ndarray,
    y: np.ndarray,
    *,
    ridge_mask: np.ndarray | None = None,
    ridge_alpha: float = 1e-8,
    bandwidth: str = "andrews",
    maxlags: int | None = None,
    segments: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    beta, cov, resid, lags = _ols_hac_cov(
        X,
        y,
        ridge_mask=ridge_mask,
        ridge_alpha=ridge_alpha,
        bandwidth=bandwidth,
        maxlags=maxlags,
        segments=segments,
    )
    return beta, np.sqrt(np.maximum(np.diag(cov), 0.0)), resid, lags


def _oof_linear_r2(X: np.ndarray, y: np.ndarray, n_splits: int = 3) -> float:
    """Blocked out-of-fold ridge linear R^2."""
    n = len(y)
    if n < 15 or X.shape[1] == 0:
        return float("nan")
    edges = np.linspace(0, n, min(n_splits, max(2, n // 5)) + 1, dtype=int)
    preds, all_idx = np.full(n, np.nan, dtype=np.float64), np.arange(n)
    for s_i, e_i in zip(edges[:-1], edges[1:], strict=True):
        te, tr = np.arange(s_i, e_i), np.concatenate([all_idx[:s_i], all_idx[e_i:]])
        if tr.size < X.shape[1] + 2 or te.size == 0:
            continue
        mu = np.mean(X[tr], axis=0)
        sd = np.where((s := np.std(X[tr], axis=0)) > 1e-12, s, 1.0)
        X_tr = np.column_stack([np.ones(tr.size), (X[tr] - mu) / sd])
        X_te = np.column_stack([np.ones(te.size), (X[te] - mu) / sd])
        xtx = X_tr.T @ X_tr
        xtx[1:, 1:] += np.eye(X.shape[1])
        preds[te] = X_te @ (np.linalg.pinv(xtx) @ (X_tr.T @ y[tr]))
    ok = np.isfinite(preds) & np.isfinite(y)
    if (
        int(ok.sum()) < 5
        or (ss_tot := float(np.sum((y[ok] - float(np.mean(y[ok]))) ** 2))) <= 1e-12
    ):
        return float("nan")
    return float(max(0.0, 1.0 - float(np.sum((y[ok] - preds[ok]) ** 2)) / ss_tot))


@dataclass
class PathConditionalResult:
    """Output of :func:`normalise_path_conditional` (Estimands A, B, and optional C)."""

    df: pd.DataFrame
    dispersion_vars: list[str]
    thermal_vars: list[str]
    activity_vars: list[str]
    conditional_k: int
    method: str
    trend_observed_per_year: float
    trend_dispersion_per_year: float
    trend_full_per_year: float | None
    trend_divergence_per_year: float | None
    thermal_variance_share: float | None
    conditional_support: dict[str, float | bool | int]
    warnings: list[str] = field(default_factory=list)
    model: Any = None
    trend_mediated_per_year: float | None = None
    mediation_audit: ThermalMediationAudit | None = None
    full_reference_support: dict[str, float | bool | int] | None = None

    def to_normet_frame(self, estimand: str = "dispersion") -> pd.DataFrame:
        """Return standard ``observed/normalised`` frame for ``dispersion``/``full``/``mediated``."""
        col_map = {
            "dispersion": "dispersion_normalised",
            "full": "full_normalised",
            "mediated": "mediated_normalised",
        }
        if estimand not in col_map:
            raise ConfigError(
                f"`estimand` must be 'dispersion', 'full', or 'mediated', got {estimand!r}."
            )
        col = col_map[estimand]
        if col not in self.df.columns:
            raise ConfigError(
                f"Estimand {estimand!r} is unavailable (column {col!r} was not computed)."
            )
        out = pd.DataFrame(
            {
                "observed": self.df["observed"].to_numpy(dtype=float),
                "normalised": self.df[col].to_numpy(dtype=float),
            },
            index=self.df.index,
        )
        for extra in (
            "factual",
            "paired",
            "thermal_divergence",
            "direct_thermal_effect",
            "thermal_kink_effect",
        ):
            if extra in self.df.columns:
                out[extra] = self.df[extra].to_numpy(dtype=float)
        return out

    def summary(self) -> str:
        """Concise scientific summary of the causal estimands."""
        lines = [
            f"Path-Conditional Deweathering ({self.method}, k={self.conditional_k})",
            f"  Dispersion vars resampled : {', '.join(self.dispersion_vars)}",
            f"  Thermal vars conditioned  : {', '.join(self.thermal_vars)}",
        ]
        if self.activity_vars:
            lines.append(f"  Activity covariates fixed: {', '.join(self.activity_vars)}")
        tr_line = f"  Annual trends (Theil-Sen) : observed={self.trend_observed_per_year:+.4g}/yr, Estimand A (disp-only)={self.trend_dispersion_per_year:+.4g}/yr"
        if self.trend_mediated_per_year is not None and np.isfinite(self.trend_mediated_per_year):
            tr_line += f", Estimand C (mediated)={self.trend_mediated_per_year:+.4g}/yr"
        if self.trend_full_per_year is not None and self.trend_divergence_per_year is not None:
            tr_line += f", Estimand B (full)={self.trend_full_per_year:+.4g}/yr (Δ={self.trend_divergence_per_year:+.4g}/yr)"
        lines.append(tr_line)
        if self.thermal_variance_share is not None and np.isfinite(self.thermal_variance_share):
            lines.append(
                f"  Thermal-path divergence   : {100.0 * self.thermal_variance_share:.1f}% of observed variance (Estimand A − Estimand B)"
            )
        lines.append(
            f"  Conditional A2 support    : k={self.conditional_support.get('k')}, "
            f"pool_frac={float(self.conditional_support.get('effective_pool_fraction', float('nan'))):.3f}, "
            f"p95_std_dist={float(self.conditional_support.get('p95_knn_distance', float('nan'))):.2f}"
        )
        if self.full_reference_support is not None:
            lines.append(
                f"  Full reference support    : k={self.full_reference_support['k']}, p95_std_dist={self.full_reference_support['p95_knn_distance']:.2f}"
            )
        if self.warnings:
            lines.append("  Warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def normalise_path_conditional(
    df: pd.DataFrame,
    target: str = "value",
    *,
    dispersion_vars: Sequence[str],
    thermal_vars: Sequence[str],
    activity_vars: Sequence[str] | None = None,
    time_vars: Sequence[str] | None = None,
    model: Any | None = None,
    method: str = "standard",
    backend: str = "lightgbm",
    model_config: dict[str, Any] | None = None,
    conditional_k: int | None = None,
    stratify_by: str | Sequence[str] | None = None,
    resample_df: pd.DataFrame | None = None,
    n_samples: int = 200,
    log_transform: bool = False,
    back_transform: str = "arithmetic",
    paired: bool | str = False,
    compute_full_reference: bool = True,
    decouple_direct_thermal: bool = False,
    temp_col: str | None = None,
    heating_base_c: float | None = None,
    include_warm_kink: bool = False,
    cooling_base_c: float = 24.0,
    smooth_degree: int = 1,
    temp_unit: str = "auto",
    cutoff_days: float = 30.0,
    n_splits: int = 5,
    embargo: int = _CROSSFIT_DEFAULT_EMBARGO,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
    verbose: bool = False,
) -> PathConditionalResult:
    """Path-specific deweathering resampling ``P(M_disp | M_dual)`` (Estimands A, B, and optional C)."""
    if method not in ("standard", "crossfit", "dml"):
        raise ConfigError(f"`method` must be 'standard', 'crossfit', or 'dml', got {method!r}.")
    if smooth_degree not in (1, 2):
        raise ConfigError(f"`smooth_degree` must be 1 or 2, got {smooth_degree!r}.")
    work = _ensure_dated_frame(df)
    if target not in work.columns:
        raise DataError(f"Target column {target!r} not found in DataFrame.")

    disp_list = list(dict.fromkeys(str(c) for c in dispersion_vars))
    therm_list = list(dict.fromkeys(str(c) for c in thermal_vars))
    act_list = list(dict.fromkeys(str(c) for c in (activity_vars or ())))
    if not disp_list:
        raise ConfigError("`dispersion_vars` must contain at least one dispersion covariate.")
    if not therm_list:
        raise ConfigError("`thermal_vars` must contain at least one thermal/radiative covariate.")
    if overlap := set(disp_list) & set(therm_list):
        raise ConfigError(
            f"Variables cannot appear in both `dispersion_vars` and `thermal_vars`: {sorted(overlap)}."
        )
    if bad_act := set(act_list) & (set(disp_list) | set(therm_list)):
        raise ConfigError(
            f"`activity_vars` must be disjoint from meteorological variables: {sorted(bad_act)}."
        )
    if missing_cols := [c for c in (*disp_list, *therm_list, *act_list) if c not in work.columns]:
        raise DataError(f"Missing columns in DataFrame: {missing_cols}.")

    if time_vars is None:
        if any(c not in work.columns for c in _DEFAULT_TIME_COLS):
            work = add_date_variables(work)
        t_list = [c for c in _DEFAULT_TIME_COLS if c in work.columns]
    else:
        t_list = list(dict.fromkeys(str(c) for c in time_vars))
        if any(c not in work.columns for c in t_list):
            work = add_date_variables(work)
            if still_missing := [c for c in t_list if c not in work.columns]:
                raise DataError(f"Time variables not found: {still_missing}.")

    all_covariates = list(dict.fromkeys([*t_list, *disp_list, *therm_list, *act_list]))
    if target != "value" and "value" in all_covariates:
        raise ConfigError(
            "Covariate cannot be named 'value' when `target != 'value'` because 'value' is reserved internally."
        )
    pool = _ensure_dated_frame(resample_df) if resample_df is not None else work
    n_pool = len(pool)
    if conditional_k is None:
        k_eff = min(max(25, int(round(0.10 * n_pool))), 250, max(1, n_pool))
    else:
        if int(conditional_k) < 1:
            raise ConfigError(f"`conditional_k` must be >= 1, got {conditional_k!r}.")
        k_eff = min(int(conditional_k), max(1, n_pool))

    need_full = bool(compute_full_reference or decouple_direct_thermal)

    def matching_columns(resampled: Sequence[str]) -> list[str]:
        return [c for c in all_covariates if c not in resampled and not _is_time_feature(c)]

    sup = _conditional_support_metrics(work, pool, matching_columns(disp_list), k_eff, stratify_by)
    full_sup = (
        _conditional_support_metrics(
            work, pool, matching_columns([*disp_list, *therm_list]), k_eff, stratify_by
        )
        if need_full and act_list
        else None
    )
    fitted_model = model

    if method == "standard":
        if fitted_model is None:
            from ..model.train import build_model

            _, fitted_model = build_model(
                work,
                target=target,
                backend=backend,
                covariates=all_covariates,
                model_config=model_config,
                seed=seed,
                n_cores=n_cores,
                verbose=verbose,
                log_transform=log_transform,
            )
        work_for_norm = process_date(work.copy())
        raw_y = pd.to_numeric(work_for_norm[target], errors="coerce")
        work_for_norm["value"] = np.log1p(np.maximum(raw_y, 0.0)) if log_transform else raw_y
        pool_for_norm = process_date(pool.copy())
        if target in pool_for_norm.columns:
            raw_py = pd.to_numeric(pool_for_norm[target], errors="coerce")
            pool_for_norm["value"] = np.log1p(np.maximum(raw_py, 0.0)) if log_transform else raw_py

    def _run_norm(res_vars: list[str], use_cond_k: bool) -> pd.DataFrame:
        extra: dict[str, Any] = (
            {"conditional_k": k_eff, "method": "auto"} if use_cond_k else {"method": "auto"}
        )
        shared: dict[str, Any] = {
            "covariates": all_covariates,
            "variables_resample": res_vars,
            "n_samples": n_samples,
            "stratify_by": stratify_by,
            "log_transform": log_transform,
            "back_transform": back_transform,
            "seed": seed,
            "n_cores": n_cores,
            "verbose": verbose,
            **extra,
        }
        if method == "standard":
            return normalise(
                work_for_norm,
                model=fitted_model,
                resample_df=pool_for_norm,
                paired=paired,
                **shared,
            )
        cf_kw: dict[str, Any] = {
            "target": target,
            "backend": backend,
            "model_config": model_config,
            "n_splits": n_splits,
            "embargo": embargo,
            "paired": paired if paired else False,
            "resample_df": pool,
            **shared,
        }
        return (
            dml_normalise(work, cutoff_days=cutoff_days, compute_oof_metrics=False, **cf_kw)
            if method == "dml"
            else crossfit_normalise(work, **cf_kw)
        ).normalised

    res_disp = _run_norm(disp_list, True)
    res_full = _run_norm([*disp_list, *therm_list], bool(act_list)) if need_full else None

    use_col = "paired" if (paired and "paired" in res_disp.columns) else "normalised"
    out_df = pd.DataFrame(index=pd.DatetimeIndex(res_disp.index, name="date"))
    out_df["observed"] = pd.to_numeric(res_disp["observed"], errors="coerce").to_numpy(dtype=float)
    disp_vals = pd.to_numeric(res_disp[use_col], errors="coerce").to_numpy(dtype=float)
    out_df["normalised"] = out_df["dispersion_normalised"] = disp_vals
    for passthrough in ("factual", "paired"):
        if passthrough in res_disp.columns:
            out_df[passthrough] = pd.to_numeric(res_disp[passthrough], errors="coerce").to_numpy(
                dtype=float
            )

    trend_obs = _safe_theil_sen_per_year(out_df["observed"])
    trend_disp = _safe_theil_sen_per_year(out_df["dispersion_normalised"])
    trend_full = trend_div = therm_var_share = None
    full_vals_arr: np.ndarray | None = None
    if res_full is not None:
        full_col = "paired" if (paired and "paired" in res_full.columns) else "normalised"
        full_vals_arr = (
            pd.to_numeric(res_full[full_col], errors="coerce")
            .reindex(out_df.index)
            .to_numpy(dtype=float)
        )
        if compute_full_reference:
            out_df["full_normalised"] = full_vals_arr
            out_df["thermal_divergence"] = (
                out_df["dispersion_normalised"] - out_df["full_normalised"]
            )
            trend_full = _safe_theil_sen_per_year(out_df["full_normalised"])
            trend_div = (
                float(trend_disp - trend_full)
                if (np.isfinite(trend_disp) and np.isfinite(trend_full))
                else float("nan")
            )
            obs_var = float(np.nanvar(out_df["observed"].to_numpy(dtype=float)))
            therm_var_share = (
                float(np.nanvar(out_df["thermal_divergence"].to_numpy(dtype=float)) / obs_var)
                if obs_var > 1e-12
                else float("nan")
            )

    trend_mediated: float | None = None
    med_audit_res: ThermalMediationAudit | None = None
    if decouple_direct_thermal:
        if temp_col is not None:
            if temp_col not in work.columns:
                raise DataError(f"`temp_col` {temp_col!r} not found in DataFrame.")
            t_col_use = str(temp_col)
        else:
            t_col_use = next(
                (
                    c
                    for c in therm_list
                    if c.lower() in {"t2m", "temp", "temperature", "air_temp", "tas", "t_2m"}
                ),
                therm_list[0],
            )
        other_therm = [c for c in therm_list if c != t_col_use]
        work_idx = work.set_index("date")
        if not work_idx.index.is_unique:
            work_idx = work_idx.groupby(level=0).mean(numeric_only=True)
        aligned_meta = work_idx.reindex(out_df.index)

        assert full_vals_arr is not None
        g_disp = np.log1p(np.maximum(disp_vals, 0.0)) if log_transform else disp_vals
        g_full = np.log1p(np.maximum(full_vals_arr, 0.0)) if log_transform else full_vals_arr
        delta_g = g_disp - g_full
        audit_in = pd.DataFrame(
            {
                "date": out_df.index,
                "__delta__": delta_g,
                **{
                    c: pd.to_numeric(aligned_meta[c], errors="coerce").to_numpy(dtype=float)
                    for c in (t_col_use, *other_therm)
                    if c in aligned_meta.columns
                },
            }
        )
        t_vals_all, unit_det_dec = _temp_to_celsius(
            audit_in[t_col_use].to_numpy(dtype=np.float64), temp_unit=temp_unit
        )
        ok_dec = np.isfinite(delta_g) & np.isfinite(g_disp) & np.isfinite(t_vals_all)
        med_vals, direct_phys, kink_phys = (
            np.full(len(out_df), np.nan),
            np.full(len(out_df), np.nan),
            np.full(len(out_df), np.nan),
        )
        if int(ok_dec.sum()) >= 30:
            y_delta, t_sub = delta_g[ok_dec], t_vals_all[ok_dec]
            sub_dates_dec = pd.DatetimeIndex(out_df.index[ok_dec])
            fit_other_df = audit_in.loc[ok_dec].reset_index(drop=True)
            pool_other_cols = [c for c in other_therm if c in pool.columns]
            pool_eval_df: pd.DataFrame | None = None
            if other_therm and pool_other_cols:
                pool_num = pool[pool_other_cols].apply(pd.to_numeric, errors="coerce")
                pool_fin_m = np.all(np.isfinite(pool_num.to_numpy(dtype=np.float64)), axis=1)
                if np.any(pool_fin_m):
                    pool_eval_df = pool.iloc[np.flatnonzero(pool_fin_m)].reset_index(drop=True)
                elif len(pool) > 0:
                    pool_eval_df = pool.reset_index(drop=True)
            Z_other, _, Z_other_pool = (
                _fit_eval_nuisance_vars(fit_other_df, other_therm, eval_df=pool_eval_df)
                if other_therm
                else (np.empty((len(t_sub), 0)), [], None)
            )

            def _kink_contrast(col_mat: np.ndarray) -> np.ndarray:
                if col_mat.shape[1] <= 1:
                    return np.ones(col_mat.shape[1], dtype=np.float64)
                s1 = float(np.sum(col_mat[:, 0]))
                hbar = float(np.sum(col_mat[:, 1]) / s1) if s1 > 1e-12 else 0.0
                return np.array([1.0, hbar], dtype=np.float64)

            def _build_dec_design(
                t0_val: float,
            ) -> tuple[np.ndarray, np.ndarray, list[int], list[int], list[int]]:
                dt_v, hdd_v = t_sub - t0_val, np.maximum(0.0, t0_val - t_sub)
                parts_v: list[np.ndarray] = [np.ones(len(t_sub)), dt_v]
                s_idxs = [1]
                if smooth_degree == 2:
                    parts_v.append(dt_v * dt_v)
                    s_idxs.append(2)
                h_idxs = [len(parts_v)]
                parts_v.append(hdd_v)
                if float(np.std(hdd_v)) > 1e-9:
                    h_idxs.append(len(parts_v))
                    parts_v.append(hdd_v * hdd_v)
                w_idxs: list[int] = []
                if (
                    include_warm_kink
                    and float(np.std(cdd_v := np.maximum(0.0, t_sub - float(cooling_base_c))))
                    > 1e-9
                ):
                    w_idxs = [len(parts_v), len(parts_v) + 1]
                    parts_v.extend([cdd_v, cdd_v * cdd_v])
                n_core_v = len(parts_v)
                if Z_other.shape[1] > 0:
                    parts_v.append(Z_other)
                X_v = np.column_stack(parts_v)
                return X_v, np.arange(X_v.shape[1]) >= n_core_v, s_idxs, h_idxs, w_idxs

            profile_rows_d: list[dict[str, float]] = []
            if heating_base_c is not None:
                cand_grid_d = np.array([float(heating_base_c)], dtype=np.float64)
                t0 = float(heating_base_c)
                X_f0, rm_f0, _, h_f0, _ = _build_dec_design(t0)
                c_f0 = np.linalg.pinv(X_f0.T @ X_f0 + np.diag(np.where(rm_f0, 1e-6, 0.0))) @ (
                    X_f0.T @ y_delta
                )
                profile_rows_d.append(
                    {
                        "threshold_c": t0,
                        "rss": float(np.sum((y_delta - X_f0 @ c_f0) ** 2)),
                        "kink_slope": float(_kink_contrast(X_f0[:, h_f0]) @ c_f0[h_f0]),
                    }
                )
            else:
                lo_d = max(8.0, float(np.percentile(t_sub, 15.0)))
                hi_d = min(22.0, float(np.percentile(t_sub, 85.0)))
                cand_grid_d = (
                    np.array([float(np.median(t_sub))], dtype=np.float64)
                    if hi_d <= lo_d + 0.5
                    else np.arange(np.floor(lo_d * 2.0) / 2.0, hi_d + 1e-9, 0.5, dtype=np.float64)
                )
                p5_t, p95_t = (
                    float(np.percentile(t_sub, 5.0)),
                    float(np.percentile(t_sub, 95.0)),
                )
                in_search = (t_sub >= p5_t) & (t_sub <= p95_t)
                if int(in_search.sum()) < 30:
                    in_search = np.ones(len(t_sub), dtype=bool)
                y_search, t_search = y_delta[in_search], t_sub[in_search]
                best_pos_rss, best_pos_t0 = float("inf"), None
                best_any_rss, best_any_t0 = float("inf"), float(cand_grid_d[0])
                for t0_try in cand_grid_d:
                    X_full_t, rm_t, _, h_t, _ = _build_dec_design(float(t0_try))
                    X_t = X_full_t[in_search]
                    c_t = np.linalg.pinv(X_t.T @ X_t + np.diag(np.where(rm_t, 1e-6, 0.0))) @ (
                        X_t.T @ y_search
                    )
                    rss_t = float(np.sum((y_search - X_t @ c_t) ** 2))
                    profile_rows_d.append(
                        {
                            "threshold_c": float(t0_try),
                            "rss": rss_t,
                            "kink_slope": float(_kink_contrast(X_full_t[:, h_t]) @ c_t[h_t]),
                        }
                    )
                    if rss_t < best_any_rss:
                        best_any_rss, best_any_t0 = rss_t, float(t0_try)
                    hdd_try = np.maximum(0.0, float(t0_try) - t_search)
                    hdd_curve = X_t[:, h_t] @ c_t[h_t]
                    cold_active = hdd_try > 0.0
                    mean_hdd_eff = (
                        float(np.mean(hdd_curve[cold_active])) if np.any(cold_active) else 0.0
                    )
                    q75_hdd_eff = (
                        float(np.percentile(hdd_curve[cold_active], 75.0))
                        if np.any(cold_active)
                        else 0.0
                    )
                    if mean_hdd_eff > 0.0 and q75_hdd_eff > 0.0 and rss_t < best_pos_rss:
                        best_pos_rss, best_pos_t0 = rss_t, float(t0_try)
                t0 = best_pos_t0 if best_pos_t0 is not None else best_any_t0

            X_dec, rmask, smooth_idxs, hdd_cols, cdd_cols = _build_dec_design(t0)
            kink_idxs = [*hdd_cols, *cdd_cols]
            n_core_d = int(np.flatnonzero(~rmask)[-1]) + 1
            coef_d = np.linalg.pinv(X_dec.T @ X_dec + np.diag(np.where(rmask, 1e-6, 0.0))) @ (
                X_dec.T @ y_delta
            )
            direct_t = X_dec[:, smooth_idxs] @ coef_d[smooth_idxs]
            # Center smooth direct thermal response against the reference pool distribution P_ref.
            ref_direct_mean = float(np.mean(direct_t))
            if t_col_use in pool.columns:
                t_pool_all, _ = _temp_to_celsius(
                    pd.to_numeric(pool[t_col_use], errors="coerce").to_numpy(dtype=np.float64),
                    temp_unit=temp_unit,
                )
                t_pool_fin = t_pool_all[np.isfinite(t_pool_all)]
                if t_pool_fin.size > 0:
                    dt_p = t_pool_fin - t0
                    X_p_sm = (
                        np.column_stack([dt_p, dt_p * dt_p])
                        if smooth_degree == 2
                        else dt_p[:, None]
                    )
                    ref_direct_mean = float(np.mean(X_p_sm @ coef_d[smooth_idxs]))
            direct_other = (
                X_dec[:, n_core_d:] @ coef_d[n_core_d:]
                if Z_other.shape[1] > 0
                else np.zeros_like(direct_t)
            )
            ref_other_mean = (
                float(np.mean(Z_other_pool @ coef_d[n_core_d:]))
                if (Z_other_pool is not None and Z_other_pool.shape[1] == Z_other.shape[1] > 0)
                else float(np.mean(direct_other))
            )
            y_med_scale = g_disp[ok_dec] - (
                (direct_t - ref_direct_mean) + (direct_other - ref_other_mean)
            )
            kink_scale = X_dec[:, kink_idxs] @ coef_d[kink_idxs]
            if log_transform:
                med_sub = np.maximum(0.0, np.expm1(y_med_scale))
                kink_sub = med_sub - np.maximum(0.0, np.expm1(y_med_scale - kink_scale))
            else:
                med_sub, kink_sub = y_med_scale, kink_scale
            med_vals[ok_dec], direct_phys[ok_dec], kink_phys[ok_dec] = (
                med_sub,
                disp_vals[ok_dec] - med_sub,
                kink_sub,
            )

            # Build `mediation_audit` directly from the eq. (2.6b) decomposition model so its
            # smooth slope, kink statistics, searched-threshold p-value and variance shares
            # describe the decomposition actually subtracted above.
            from scipy import stats as sp_stats

            def _dec_hdd_z(t0_g: float, fixed_lags: int | None = None) -> float:
                X_g, rm_g, _, h_g, _ = _build_dec_design(t0_g)
                try:
                    b_g, cov_g, _, _ = _ols_hac_cov(
                        X_g, y_delta, ridge_mask=rm_g, ridge_alpha=1e-6, maxlags=fixed_lags
                    )
                except DataError:
                    return float("nan")
                c_g = _kink_contrast(X_g[:, h_g])
                sl_g = float(c_g @ b_g[h_g])
                se_g = float(np.sqrt(max(float(c_g @ cov_g[np.ix_(h_g, h_g)] @ c_g), 0.0)))
                return float(sl_g / se_g) if se_g > 1e-12 else 0.0

            try:
                b_dec, cov_dec, resid_dec, hac_lags_dec = _ols_hac_cov(
                    X_dec, y_delta, ridge_mask=rmask, ridge_alpha=1e-6
                )
                c_hdd_dec = _kink_contrast(X_dec[:, hdd_cols])
                kink_slope_dec = float(c_hdd_dec @ b_dec[hdd_cols])
                kink_se_dec = float(
                    np.sqrt(
                        max(float(c_hdd_dec @ cov_dec[np.ix_(hdd_cols, hdd_cols)] @ c_hdd_dec), 0.0)
                    )
                )
                kink_z_dec = float(kink_slope_dec / kink_se_dec) if kink_se_dec > 1e-12 else 0.0
                kink_p_dec = _searched_kink_p_value(
                    kink_z_dec,
                    [_dec_hdd_z(float(tg), fixed_lags=hac_lags_dec) for tg in cand_grid_d]
                    if len(cand_grid_d) > 1
                    else None,
                )
                sm_slope_dec = float(b_dec[1])
                sm_se_dec = float(np.sqrt(max(float(cov_dec[1, 1]), 0.0)))

                sm_alt = X_dec.copy()
                for j_p, col_i in enumerate(hdd_cols, start=1):
                    sm_alt[:, col_i] = (t_sub - t0) ** (smooth_degree + j_p)
                sm_alt_c = np.linalg.pinv(
                    sm_alt.T @ sm_alt + np.diag(np.where(rmask, 1e-6, 0.0))
                ) @ (sm_alt.T @ y_delta)
                sm_explains_dec = float(np.sum((y_delta - sm_alt @ sm_alt_c) ** 2)) <= float(
                    np.sum(resid_dec**2)
                )

                w_base_d = w_slope_d = w_se_d = w_p_d = None
                if include_warm_kink and cdd_cols:
                    c_cdd_dec = _kink_contrast(X_dec[:, cdd_cols])
                    w_base_d = float(cooling_base_c)
                    w_slope_d = float(c_cdd_dec @ b_dec[cdd_cols])
                    w_se_d = float(
                        np.sqrt(
                            max(
                                float(c_cdd_dec @ cov_dec[np.ix_(cdd_cols, cdd_cols)] @ c_cdd_dec),
                                0.0,
                            )
                        )
                    )
                    w_p_d = float(
                        2.0 * sp_stats.norm.sf(abs(w_slope_d / w_se_d if w_se_d > 1e-12 else 0.0))
                    )

                hdd_curve_dec = X_dec[:, hdd_cols] @ b_dec[hdd_cols]
                warm_curve_dec = (
                    (X_dec[:, cdd_cols] @ b_dec[cdd_cols])
                    if (include_warm_kink and cdd_cols)
                    else 0.0
                )
                var_hdd_dec = float(np.var(hdd_curve_dec))
                var_tot_dec = float(np.var(direct_t + hdd_curve_dec + warm_curve_dec))
                hdd_share_dec = (
                    float(
                        np.clip(
                            var_hdd_dec / max(var_hdd_dec + float(np.var(direct_t)), 1e-12),
                            0.0,
                            1.0,
                        )
                    )
                    if (kink_slope_dec > 0.0 and var_tot_dec > 1e-12)
                    else 0.0
                )
                therm_r2_dec = float(
                    np.clip(var_tot_dec / max(float(np.var(y_delta)), 1e-12), 0.0, 1.0)
                )
                hdd_sig_dec = bool(
                    np.isfinite(kink_p_dec)
                    and kink_p_dec < 0.05
                    and kink_slope_dec > 0.0
                    and not sm_explains_dec
                )
                warm_sig_dec = bool(
                    w_p_d is not None
                    and np.isfinite(w_p_d)
                    and w_p_d < 0.05
                    and (w_slope_d or 0.0) > 0.0
                )
                risk_dec = (
                    "high"
                    if (hdd_sig_dec and hdd_share_dec >= 0.30)
                    else ("moderate" if (hdd_sig_dec or warm_sig_dec) else "low")
                )
                warns_dec: list[str] = []
                if sm_explains_dec and kink_p_dec < 0.05:
                    deg_hi = smooth_degree + len(hdd_cols)
                    p_lbl = {2: "quadratic", 3: "cubic", 4: "quartic"}.get(
                        deg_hi, f"degree-{deg_hi} polynomial"
                    )
                    warns_dec.append(
                        f"A smooth {p_lbl} fits at least as well as the heating kink; the HDD test is sensitive to curvature."
                    )
                if risk_dec in ("high", "moderate"):
                    warns_dec.append(
                        f"Temperature kink near {t0:.1f} C (risk={risk_dec}). It is compatible with heating "
                        "emissions, but also with semi-volatile gas-particle partitioning (solid ammonium "
                        "nitrate evaporates completely above a threshold temperature, a genuine kink) or with "
                        "curvature the smooth term misses. Attribute it to heating only with independent "
                        "evidence (activity data, a switch-date jump, or the same kink in a non-volatile "
                        "co-emitted species such as CO, BC or SO2)."
                    )
                if float(np.mean(t_sub < t0)) < 0.10 or float(np.mean(t_sub >= t0)) < 0.10:
                    warns_dec.append(
                        f"Temperature support on one side of {t0:.1f} C is < 10%; kink slope identification may be noisy."
                    )
                med_audit_res = ThermalMediationAudit(
                    n_obs=len(y_delta),
                    target_col="__delta__",
                    temp_col=t_col_use,
                    temp_unit_detected=unit_det_dec,
                    heating_base_c=t0,
                    heating_kink_slope=kink_slope_dec,
                    heating_kink_se=kink_se_dec,
                    heating_kink_z=kink_z_dec,
                    heating_kink_p_value=kink_p_dec,
                    smooth_temp_slope=sm_slope_dec,
                    smooth_temp_se=sm_se_dec,
                    warm_base_c=w_base_d,
                    warm_kink_slope=w_slope_d,
                    warm_kink_se=w_se_d,
                    warm_kink_p_value=w_p_d,
                    hdd_variance_share=hdd_share_dec,
                    thermal_signal_r2=therm_r2_dec,
                    hac_lags=hac_lags_dec,
                    rdd_jump=None,
                    rdd_se=None,
                    rdd_p_value=None,
                    over_adjustment_risk=risk_dec,
                    hdd_contribution=pd.Series(
                        hdd_curve_dec, index=sub_dates_dec, name="hdd_contribution"
                    ),
                    profile_curve=pd.DataFrame(profile_rows_d),
                    warnings=warns_dec,
                    working_scale="log1p(A) - log1p(B)" if log_transform else "raw",
                    smooth_degree=int(smooth_degree),
                )
            except DataError:
                med_audit_res = None
        else:
            med_audit_res = audit_thermal_mediation(
                audit_in,
                target="__delta__",
                temp_col=t_col_use,
                dispersion_vars=other_therm or None,
                heating_base_c=heating_base_c,
                include_warm_kink=include_warm_kink,
                cooling_base_c=cooling_base_c,
                smooth_degree=smooth_degree,
                n_harmonics=0,
                include_trend=False,
                log_transform=False,
                temp_unit=temp_unit,
            )
        (
            out_df["mediated_normalised"],
            out_df["direct_thermal_effect"],
            out_df["thermal_kink_effect"],
        ) = med_vals, direct_phys, kink_phys
        trend_mediated = _safe_theil_sen_per_year(out_df["mediated_normalised"])

    warn_list: list[str] = []
    if not bool(sup["support_ok"]):
        warn_list.append(
            f"Thin conditional support for Estimand A (k={sup['k']}, p95_std_dist={float(sup['p95_knn_distance']):.2f}); consider increasing pool span or adjusting conditional_k."
        )
    if full_sup is not None and not full_sup["support_ok"]:
        warn_list.append(
            "Thin conditional support for the activity-conditioned full reference (Estimand B)."
        )
    if therm_var_share is not None and np.isfinite(therm_var_share) and therm_var_share > 0.15:
        warn_list.append(
            f"Large Estimand A vs. B divergence ({100.0 * therm_var_share:.1f}% of observed variance): full deweathering removes substantial thermal-linked variability (potential T -> E -> Y over-adjustment; run audit_thermal_mediation to test for a heating/volatilisation kink)."
        )

    return PathConditionalResult(
        df=out_df,
        dispersion_vars=disp_list,
        thermal_vars=therm_list,
        activity_vars=act_list,
        conditional_k=k_eff,
        method=method,
        trend_observed_per_year=trend_obs,
        trend_dispersion_per_year=trend_disp,
        trend_full_per_year=trend_full,
        trend_divergence_per_year=trend_div,
        thermal_variance_share=therm_var_share,
        conditional_support=sup,
        full_reference_support=full_sup,
        warnings=warn_list,
        model=fitted_model,
        trend_mediated_per_year=trend_mediated,
        mediation_audit=med_audit_res,
    )


@dataclass
class ThermalMediationAudit:
    """Output of :func:`audit_thermal_mediation` (RKD/HDD + optional switch RDD)."""

    n_obs: int
    target_col: str
    temp_col: str
    temp_unit_detected: str
    heating_base_c: float
    heating_kink_slope: float
    heating_kink_se: float
    heating_kink_z: float
    heating_kink_p_value: float
    smooth_temp_slope: float
    smooth_temp_se: float
    warm_base_c: float | None
    warm_kink_slope: float | None
    warm_kink_se: float | None
    warm_kink_p_value: float | None
    hdd_variance_share: float
    thermal_signal_r2: float
    hac_lags: int
    rdd_jump: float | None
    rdd_se: float | None
    rdd_p_value: float | None
    over_adjustment_risk: str
    hdd_contribution: pd.Series
    profile_curve: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    working_scale: str = "raw"
    smooth_degree: int = 1

    def to_dict(self) -> dict[str, Any]:
        opt_f = (
            "warm_base_c",
            "warm_kink_slope",
            "warm_kink_se",
            "warm_kink_p_value",
            "rdd_jump",
            "rdd_se",
            "rdd_p_value",
        )
        req_f = (
            "heating_base_c",
            "heating_kink_slope",
            "heating_kink_se",
            "heating_kink_z",
            "heating_kink_p_value",
            "smooth_temp_slope",
            "smooth_temp_se",
            "hdd_variance_share",
            "thermal_signal_r2",
        )
        return {
            "n_obs": int(self.n_obs),
            "target_col": self.target_col,
            "temp_col": self.temp_col,
            "temp_unit_detected": self.temp_unit_detected,
            "hac_lags": int(self.hac_lags),
            "working_scale": self.working_scale,
            "smooth_degree": int(self.smooth_degree),
            "over_adjustment_risk": self.over_adjustment_risk,
            "warnings": list(self.warnings),
            **{k: float(getattr(self, k)) for k in req_f},
            **{k: None if (v := getattr(self, k)) is None else float(v) for k in opt_f},
        }

    def summary(self) -> str:
        lines = [
            f"Thermal Mediation Audit (RKD/HDD, n={self.n_obs}, HAC lags={self.hac_lags})",
            f"  Target={self.target_col}, Temp={self.temp_col} (detected {self.temp_unit_detected}); scale={self.working_scale}, smooth degree={self.smooth_degree}",
            f"  Heating kink (T < {self.heating_base_c:.1f} C): slope={self.heating_kink_slope:+.4g} ± {self.heating_kink_se:.4g} (z={self.heating_kink_z:+.2f}, p={self.heating_kink_p_value:.4g})",
            f"  Smooth direct T slope   : {self.smooth_temp_slope:+.4g} ± {self.smooth_temp_se:.4g} /C",
            f"  HDD share of thermal var: {100.0 * self.hdd_variance_share:.1f}% (thermal R²={self.thermal_signal_r2:.3f})",
        ]
        if self.warm_base_c is not None and self.warm_kink_slope is not None:
            lines.append(
                f"  Warm kink (T > {self.warm_base_c:.1f} C)   : slope={self.warm_kink_slope:+.4g} ± {self.warm_kink_se or 0.0:.4g} (p={self.warm_kink_p_value or float('nan'):.4g})"
            )
        if self.rdd_jump is not None:
            lines.append(
                f"  Heating-switch RDD jump : {self.rdd_jump:+.4g} ± {self.rdd_se or 0.0:.4g} (p={self.rdd_p_value or float('nan'):.4g})"
            )
        lines.append(f"  Over-adjustment risk    : {self.over_adjustment_risk.upper()}")
        if self.warnings:
            lines.append("  Warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


_CIRCULAR_DEG_LOWER: frozenset[str] = frozenset({"wd", "wind_dir", "wind_direction", "wind_deg"})


def _fit_eval_nuisance_vars(
    fit_df: pd.DataFrame,
    dispersion_vars: Sequence[str] | None,
    *,
    eval_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray | None]:
    """Build nuisance covariates on *fit_df* and optionally evaluate the same map on *eval_df*."""
    n = len(fit_df)
    n_ev = len(eval_df) if eval_df is not None else 0
    cols: list[np.ndarray] = []
    ev_cols: list[np.ndarray] | None = [] if eval_df is not None else None
    names: list[str] = []

    def _add_z_pair(arr_f: np.ndarray, arr_e: np.ndarray | None, name: str) -> None:
        if (sd_f := float(np.std(arr_f))) > 1e-12:
            mu_f = float(np.mean(arr_f))
            cols.append((arr_f - mu_f) / sd_f)
            names.append(name)
            if ev_cols is not None:
                ev_cols.append(
                    (arr_e - mu_f) / sd_f if arr_e is not None else np.zeros(n_ev, dtype=np.float64)
                )

    pos_inv_terms: list[tuple[str, np.ndarray, np.ndarray | None]] = []
    for c in dispersion_vars or ():
        if c not in fit_df.columns or _is_time_feature(c):
            continue
        vals = pd.to_numeric(fit_df[c], errors="coerce").to_numpy(dtype=np.float64)
        fin = np.isfinite(vals)
        if int(fin.sum()) < max(10, n // 4) or (sd := float(np.nanstd(vals))) <= 1e-12:
            continue
        ev_vals: np.ndarray | None = None
        ev_fin: np.ndarray | None = None
        if eval_df is not None and c in eval_df.columns:
            ev_vals = pd.to_numeric(eval_df[c], errors="coerce").to_numpy(dtype=np.float64)
            ev_fin = np.isfinite(ev_vals)

        if str(c).lower() in _CIRCULAR_DEG_LOWER:
            rad_f = np.deg2rad(vals)
            rad_e = np.deg2rad(ev_vals) if ev_vals is not None else None
            for k_ang, sfx in ((1, ""), (2, "_2")):
                sin_f = np.where(fin, np.sin(k_ang * rad_f), 0.0)
                cos_f = np.where(fin, np.cos(k_ang * rad_f), 0.0)
                sin_e = (
                    np.where(ev_fin, np.sin(k_ang * rad_e), float(np.mean(sin_f)))
                    if (rad_e is not None and ev_fin is not None)
                    else None
                )
                cos_e = (
                    np.where(ev_fin, np.cos(k_ang * rad_e), float(np.mean(cos_f)))
                    if (rad_e is not None and ev_fin is not None)
                    else None
                )
                _add_z_pair(sin_f, sin_e, f"disp_{c}_sin{sfx}")
                _add_z_pair(cos_f, cos_e, f"disp_{c}_cos{sfx}")
            continue

        mu_v = float(np.nanmean(vals))
        z = np.where(fin, (vals - mu_v) / sd, 0.0)
        cols.append(z)
        names.append(f"disp_{c}")
        z_ev: np.ndarray | None = None
        if ev_cols is not None:
            z_ev = (
                np.where(ev_fin, (ev_vals - mu_v) / sd, 0.0)
                if (ev_vals is not None and ev_fin is not None)
                else np.zeros(n_ev, dtype=np.float64)
            )
            ev_cols.append(z_ev)
        _add_z_pair(z * z, z_ev * z_ev if z_ev is not None else None, f"disp_{c}_sq")
        if float(np.min(fin_vals := vals[fin])) > 0.0:
            floor_c = max(1e-6, float(np.percentile(fin_vals, 2.0)))
            med_c = float(np.median(fin_vals))
            safe_v = np.where(fin, np.maximum(vals, floor_c), med_c)
            safe_ev = (
                np.where(ev_fin, np.maximum(ev_vals, floor_c), med_c)
                if (ev_vals is not None and ev_fin is not None)
                else None
            )
            _add_z_pair(
                np.log(safe_v),
                np.log(safe_ev) if safe_ev is not None else None,
                f"disp_{c}_log",
            )
            inv_v = 1.0 / safe_v
            inv_ev = (1.0 / safe_ev) if safe_ev is not None else None
            if float(np.std(inv_v)) > 1e-12:
                _add_z_pair(inv_v, inv_ev, f"disp_{c}_inv")
                pos_inv_terms.append((c, inv_v, inv_ev))

    if 2 <= len(pos_inv_terms) <= 5:
        for i in range(len(pos_inv_terms)):
            for j in range(i + 1, len(pos_inv_terms)):
                ci, vi, ei = pos_inv_terms[i]
                cj, vj, ej = pos_inv_terms[j]
                _add_z_pair(
                    vi * vj,
                    (ei * ej) if (ei is not None and ej is not None) else None,
                    f"disp_inv_{ci}_x_{cj}",
                )

    fit_mat = np.column_stack(cols) if cols else np.empty((n, 0), dtype=np.float64)
    ev_mat = (
        (np.column_stack(ev_cols) if ev_cols else np.empty((n_ev, 0), dtype=np.float64))
        if ev_cols is not None
        else None
    )
    return fit_mat, names, ev_mat


def _build_mediation_nuisance(
    dates: pd.DatetimeIndex,
    df: pd.DataFrame,
    dispersion_vars: Sequence[str] | None,
    n_harmonics: int,
    include_trend: bool,
) -> tuple[np.ndarray, list[str]]:
    n = len(dates)
    cols: list[np.ndarray] = []
    names: list[str] = []

    doy, hour = dates.dayofyear.to_numpy(dtype=np.float64), dates.hour.to_numpy(dtype=np.float64)
    has_subdaily = len(np.unique(hour)) > 1
    for k in range(1, max(0, int(n_harmonics)) + 1):
        ang_y = 2.0 * np.pi * k * doy / 365.25
        cols.extend([np.sin(ang_y), np.cos(ang_y)])
        names.extend([f"doy_sin_{k}", f"doy_cos_{k}"])
        if has_subdaily and k <= 2:
            ang_h = 2.0 * np.pi * k * hour / 24.0
            cols.extend([np.sin(ang_h), np.cos(ang_h)])
            names.extend([f"hour_sin_{k}", f"hour_cos_{k}"])

    if include_trend:
        t_days = (dates - dates[0]).total_seconds().to_numpy(dtype=np.float64) / 86400.0
        if (t_span := float(np.max(t_days) - np.min(t_days))) > 1e-6:
            cols.append((t_days - float(np.mean(t_days))) / t_span)
            names.append("time_trend")

    var_mat, var_names, _ = _fit_eval_nuisance_vars(df, dispersion_vars)
    if var_mat.shape[1] > 0:
        cols.append(var_mat)
        names.extend(var_names)

    return (np.column_stack(cols), names) if cols else (np.empty((n, 0), dtype=np.float64), [])


def _evaluate_switch_rdd(
    dates: pd.DatetimeIndex,
    y: np.ndarray,
    t_c: np.ndarray,
    Z_nuis: np.ndarray,
    switch_dates: Sequence[str | pd.Timestamp],
    window_days: float,
    hac_bandwidth: str,
) -> tuple[float | None, float | None, float | None]:
    if not switch_dates:
        return None, None, None
    t_sec = dates.to_numpy(dtype="datetime64[ns]").astype(np.int64).astype(np.float64) / 1e9
    w_sec = float(window_days) * 86400.0
    keep_idx, run_parts, post_parts = [], [], []
    centers = set()
    for raw_d in switch_dates:
        ts = pd.Timestamp(raw_d)
        if dates.tz is not None and ts.tz is None:
            ts = ts.tz_localize(dates.tz)
        elif dates.tz is None and ts.tz is not None:
            ts = ts.tz_localize(None)
        centers.add(float(ts.value) / 1e9)
    centers_sorted = sorted(centers)
    for j, center in enumerate(centers_sorted):
        diff = t_sec - center
        keep = np.abs(diff) <= w_sec
        if j > 0:
            keep &= t_sec > 0.5 * (centers_sorted[j - 1] + center)
        if j + 1 < len(centers_sorted):
            keep &= t_sec <= 0.5 * (center + centers_sorted[j + 1])
        idx = np.flatnonzero(keep)
        if idx.size >= 10:
            post = (diff[idx] >= 0.0).astype(np.float64)
            if float(post.sum()) >= 3 and float((1.0 - post).sum()) >= 3:
                keep_idx.append(idx)
                run_parts.append(diff[idx] / 86400.0)
                post_parts.append(post)
    if not keep_idx:
        return None, None, None

    all_idx, run_d, post_arr = (
        np.concatenate(keep_idx),
        np.concatenate(run_parts),
        np.concatenate(post_parts),
    )
    parts = [
        np.ones(len(all_idx)),
        post_arr,
        run_d,
        run_d * post_arr,
        t_c[all_idx] - float(np.mean(t_c[all_idx])),
    ]
    segments = np.repeat(np.arange(len(keep_idx)), [len(idx) for idx in keep_idx])
    parts.extend((segments == j).astype(float) for j in range(1, len(keep_idx)))
    if Z_nuis.shape[1] > 0:
        parts.append(Z_nuis[all_idx])
    X_rdd = np.column_stack(parts)
    try:
        beta, se, _, _ = _ols_hac_inference(
            X_rdd,
            y[all_idx],
            ridge_mask=np.arange(X_rdd.shape[1]) >= 4,
            ridge_alpha=1e-4,
            bandwidth=hac_bandwidth,
            segments=segments,
        )
    except DataError:
        return None, None, None
    jump, se_j = float(beta[1]), float(se[1])
    if not np.isfinite(se_j) or se_j <= 1e-12:
        return jump, se_j, float("nan")
    from scipy import stats as sp_stats

    return jump, se_j, float(2.0 * sp_stats.norm.sf(abs(jump / se_j)))


# Offset of the audit's log scale, as a fraction of the median positive concentration.
# log1p(Y) behaves like log Y only where Y >> 1, so it changed with the units: a record in
# mg/m3 was fitted nearly linearly, the same record in ug/m3 on a log scale. A fixed
# fraction of the median keeps the scale unit-free; 0.03 matches log1p on ug/m3 records
# near 30 ug/m3, on which the audit was first calibrated.
_LOG_OFFSET_FRACTION = 0.03


def _searched_kink_p_value(z_selected: float, z_grid: Sequence[float] | None) -> float:
    """Two-sided p-value of a hinge whose threshold was chosen from a candidate grid.

    With one fixed threshold this is the usual normal p-value. With a searched
    threshold the statistic is (at most) the supremum of ``|Z(theta)|`` over the
    grid, a smooth process under "no kink", so the nominal p-value is too small.
    Two valid upper bounds on ``P(sup |Z| > u)`` are combined (both bound the same
    tail, so their minimum is still a valid p-value): Bonferroni over the grid,
    and Davies (1987, Biometrika 74:33) for a chi-square(1) process,
    ``2 Phi(-u) + V exp(-u^2 / 2) / sqrt(2 pi)``, with ``V`` the total variation
    of ``|Z|`` along the grid. Davies uses the correlation between neighbouring
    thresholds that Bonferroni ignores, and is much the tighter on fine grids.
    """
    from scipy import stats as sp_stats

    u = abs(float(z_selected))
    p_point = float(2.0 * sp_stats.norm.sf(u))
    if z_grid is None or len(z_grid) <= 1:
        return p_point
    z_fin = np.asarray(z_grid, dtype=float)
    z_fin = z_fin[np.isfinite(z_fin)]
    bonferroni = min(1.0, p_point * len(z_grid))
    if z_fin.size < 2:
        return bonferroni
    # Piecewise-linear total variation of |Z(theta)| equals sum_i |Z_i - Z_{i-1}|,
    # accounting for zero-crossing bounces |Z_{i-1}| -> 0 -> |Z_i| that diff(|Z|) drops.
    variation = float(np.sum(np.abs(np.diff(z_fin))))
    davies = p_point + variation * float(np.exp(-0.5 * u * u)) / float(np.sqrt(2.0 * np.pi))
    return float(min(bonferroni, davies, 1.0))


def audit_thermal_mediation(
    df: pd.DataFrame,
    target: str = "value",
    *,
    temp_col: str = "t2m",
    dispersion_vars: Sequence[str] | None = None,
    heating_base_c: float | None = None,
    search_range_c: tuple[float, float] = (8.0, 22.0),
    include_warm_kink: bool = False,
    cooling_base_c: float = 24.0,
    smooth_degree: int | None = None,
    n_harmonics: int = 2,
    include_trend: bool = True,
    log_transform: bool | str = "auto",
    temp_unit: str = "auto",
    switch_dates: Sequence[str | pd.Timestamp] | None = None,
    rdd_window_days: float = 14.0,
    hac_bandwidth: str = "andrews",
) -> ThermalMediationAudit:
    """Screen the temperature response for a heating-type kink (RKD/HDD), with an optional switch RDD.

    The test asks whether, given a smooth polynomial in temperature and the dispersion,
    calendar and trend controls, the response has a convex corner at a threshold
    ``T0``: a steeper slope below it, as space heating would produce. It does not
    identify heating. Any temperature path with a corner passes it, and so does
    curvature sharper than the polynomial: semi-volatile partitioning in particular
    (solid ammonium nitrate evaporates completely above the temperature where
    ``Kp = [NH3][HNO3]``, a genuine kink; aqueous partitioning bends over ~4 K).
    Attribute a kink to heating only with independent evidence: activity data, a
    heating switch-date jump, or the same kink in a non-volatile co-emitted species.

    ``log_transform="auto"`` (the default) fits a non-negative target on the scale
    ``log(Y + 0.03 median(Y))`` and any other target as it is. On that scale a
    multiplicative dilution becomes additive, the kink keeps its location (a smooth
    monotone transform moves no corner), and the result does not depend on the
    concentration units. ``smooth_degree=None`` uses a cubic on the log scale,
    which absorbs the curvature the transform puts into additive or quadratic terms
    of the raw response, and a straight line on the raw scale. In either case a
    significant kink raises the risk only if the polynomial one degree higher does
    not fit as well as the kink.
    """
    if smooth_degree is not None and smooth_degree not in (1, 2, 3):
        raise ConfigError(f"`smooth_degree` must be 1, 2, 3 or None, got {smooth_degree!r}.")
    if not isinstance(log_transform, (bool, np.bool_)) and log_transform != "auto":
        raise ConfigError(f"`log_transform` must be True, False or 'auto', got {log_transform!r}.")
    work = _ensure_dated_frame(df)
    for col, lbl in ((target, "Target"), (temp_col, "Temperature")):
        if col not in work.columns:
            raise DataError(f"{lbl} column {col!r} not found.")

    y_raw = pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=np.float64)
    t_c_all, unit_det = _temp_to_celsius(
        pd.to_numeric(work[temp_col], errors="coerce").to_numpy(dtype=np.float64),
        temp_unit=temp_unit,
    )
    finite = np.isfinite(y_raw) & np.isfinite(t_c_all)
    use_log = (
        bool(np.all(y_raw[finite] >= 0.0) and np.any(y_raw[finite] > 0.0))
        if log_transform == "auto"
        else bool(log_transform)
    )
    smooth_degree = smooth_degree if smooth_degree is not None else (3 if use_log else 1)
    ok = finite & ((y_raw >= 0.0) if use_log else True)
    if int(ok.sum()) < 30:
        raise DataError(f"Need at least 30 finite observations for RKD audit, got {int(ok.sum())}.")

    sub = work.loc[ok].reset_index(drop=True)
    dates = pd.DatetimeIndex(sub["date"])
    if use_log:
        positive = y_raw[ok][y_raw[ok] > 0.0]
        offset = _LOG_OFFSET_FRACTION * float(np.median(positive)) if positive.size else 1.0
        y = np.log(y_raw[ok] + offset)
        working_scale = f"log(Y + {offset:.4g})"
    else:
        y = y_raw[ok]
        working_scale = "raw"
    t_c = t_c_all[ok]
    dropped_thermal_nuis = [
        str(c)
        for c in (dispersion_vars or ())
        if str(c) == temp_col or str(c).lower() in {"hdd", "cdd"}
    ]
    clean_disp_vars = (
        [c for c in dispersion_vars if str(c) != temp_col and str(c).lower() not in {"hdd", "cdd"}]
        if dispersion_vars is not None
        else None
    )
    Z_nuis, _ = _build_mediation_nuisance(
        dates, sub, clean_disp_vars, n_harmonics=n_harmonics, include_trend=include_trend
    )

    if heating_base_c is not None:
        cand_grid = np.array([float(heating_base_c)], dtype=np.float64)
    else:
        lo_s = max(float(search_range_c[0]), float(np.percentile(t_c, 15.0)))
        hi_s = min(float(search_range_c[1]), float(np.percentile(t_c, 85.0)))
        cand_grid = (
            np.array([float(np.median(t_c))], dtype=np.float64)
            if hi_s <= lo_s + 0.5
            else np.arange(np.floor(lo_s * 2.0) / 2.0, hi_s + 1e-9, 0.5, dtype=np.float64)
        )

    def _design(t0: float) -> tuple[np.ndarray, np.ndarray, int | None]:
        dt = t_c - t0
        parts: list[np.ndarray] = [np.ones(len(t_c))]
        parts.extend(dt**k for k in range(1, smooth_degree + 1))
        parts.append(np.maximum(0.0, t0 - t_c))
        warm_idx: int | None = None
        if (
            include_warm_kink
            and float(np.std(cdd := np.maximum(0.0, t_c - float(cooling_base_c)))) > 1e-9
        ):
            warm_idx = len(parts)
            parts.append(cdd)
        n_core = len(parts)
        if Z_nuis.shape[1] > 0:
            parts.append(Z_nuis)
        X_full = np.column_stack(parts)
        return X_full, np.arange(X_full.shape[1]) >= n_core, warm_idx

    def _hdd_z(t0: float, fixed_lags: int | None = None) -> float:
        X_g, rmask_g, _ = _design(t0)
        try:
            b_g, se_g, _, _ = _ols_hac_inference(
                X_g,
                y,
                ridge_mask=rmask_g,
                ridge_alpha=1e-6,
                bandwidth=hac_bandwidth,
                maxlags=fixed_lags,
            )
        except DataError:
            return float("nan")
        h = smooth_degree + 1
        return float(b_g[h] / se_g[h]) if se_g[h] > 1e-12 else 0.0

    hdd_idx = smooth_degree + 1
    profile_rows = []
    best_pos_rss, best_pos_t0 = float("inf"), None
    best_any_rss, best_any_t0 = float("inf"), float(cand_grid[0])
    for t0 in cand_grid:
        X_try, rmask_try, _ = _design(float(t0))
        coef = np.linalg.pinv(X_try.T @ X_try + np.diag(np.where(rmask_try, 1e-6, 0.0))) @ (
            X_try.T @ y
        )
        rss = float(np.sum((y - X_try @ coef) ** 2))
        profile_rows.append(
            {"threshold_c": float(t0), "rss": rss, "kink_slope": float(coef[hdd_idx])}
        )
        if rss < best_any_rss:
            best_any_rss, best_any_t0 = rss, float(t0)
        if float(coef[hdd_idx]) > 0.0 and rss < best_pos_rss:
            best_pos_rss, best_pos_t0 = rss, float(t0)
    best_t0, best_rss = (
        (best_pos_t0, best_pos_rss) if best_pos_t0 is not None else (best_any_t0, best_any_rss)
    )

    X_best, rmask_best, warm_idx = _design(best_t0)
    beta, se, _, hac_lags = _ols_hac_inference(
        X_best, y, ridge_mask=rmask_best, ridge_alpha=1e-6, bandwidth=hac_bandwidth
    )
    from scipy import stats as sp_stats

    smooth_slope, smooth_se = float(beta[1]), float(se[1])
    kink_slope, kink_se = float(beta[hdd_idx]), float(se[hdd_idx])
    kink_z = float(kink_slope / kink_se) if kink_se > 1e-12 else 0.0
    kink_p = _searched_kink_p_value(
        kink_z,
        [_hdd_z(float(t0), fixed_lags=hac_lags) for t0 in cand_grid]
        if len(cand_grid) > 1
        else None,
    )

    # The smooth polynomial one degree higher and the polynomial with one hinge have the
    # same dimension. Check whether observable curvature explains the apparent kink
    # under the identical nuisance ridge regularisation.
    smooth_design = X_best.copy()
    smooth_design[:, hdd_idx] = (t_c - best_t0) ** (smooth_degree + 1)
    smooth_coef = np.linalg.pinv(
        smooth_design.T @ smooth_design + np.diag(np.where(rmask_best, 1e-6, 0.0))
    ) @ (smooth_design.T @ y)
    smooth_explains = float(np.sum((y - smooth_design @ smooth_coef) ** 2)) <= best_rss

    warm_base_out = warm_slope_out = warm_se_out = warm_p_out = None
    if include_warm_kink and warm_idx is not None:
        warm_base_out, warm_slope_out, warm_se_out = (
            float(cooling_base_c),
            float(beta[warm_idx]),
            float(se[warm_idx]),
        )
        warm_p_out = float(
            2.0
            * sp_stats.norm.sf(abs(warm_slope_out / warm_se_out if warm_se_out > 1e-12 else 0.0))
        )

    hdd_contrib_arr = kink_slope * np.maximum(0.0, best_t0 - t_c)
    dt_best = t_c - best_t0
    smooth_contrib = sum(float(beta[k]) * dt_best**k for k in range(1, smooth_degree + 1))
    warm_contrib = (
        warm_slope_out * np.maximum(0.0, t_c - float(cooling_base_c))
        if (warm_slope_out is not None and warm_base_out is not None)
        else 0.0
    )
    var_hdd = float(np.var(hdd_contrib_arr))
    var_total_therm = float(np.var(smooth_contrib + hdd_contrib_arr + warm_contrib))
    hdd_share = (
        float(np.clip(var_hdd / max(var_hdd + float(np.var(smooth_contrib)), 1e-12), 0.0, 1.0))
        if (kink_slope > 0.0 and var_total_therm > 1e-12)
        else 0.0
    )
    thermal_r2 = float(np.clip(var_total_therm / max(float(np.var(y)), 1e-12), 0.0, 1.0))

    rdd_jump, rdd_se, rdd_p = _evaluate_switch_rdd(
        dates, y, t_c, Z_nuis, switch_dates or (), rdd_window_days, hac_bandwidth
    )
    warm_sig = bool(
        warm_p_out is not None
        and np.isfinite(warm_p_out)
        and warm_p_out < 0.05
        and (warm_slope_out or 0.0) > 0.0
    )
    hdd_sig = bool(
        np.isfinite(kink_p) and kink_p < 0.05 and kink_slope > 0.0 and not smooth_explains
    )
    rdd_sig = bool(
        rdd_p is not None and np.isfinite(rdd_p) and rdd_p < 0.05 and (rdd_jump or 0.0) > 0.0
    )
    risk = (
        "high"
        if ((hdd_sig and hdd_share >= 0.30) or (hdd_sig and rdd_sig))
        else ("moderate" if (hdd_sig or warm_sig or rdd_sig) else "low")
    )

    warn_list: list[str] = []
    if dropped_thermal_nuis:
        warn_list.append(
            f"Excluded degree-day/temperature columns {dropped_thermal_nuis} from `dispersion_vars` to avoid collinearity with the heating kink test."
        )
    if smooth_explains and kink_p < 0.05:
        power = {2: "quadratic", 3: "cubic", 4: "quartic"}[smooth_degree + 1]
        warn_list.append(
            f"A smooth {power} fits at least as well as the heating kink; the HDD test is sensitive to curvature."
        )
    if risk in ("high", "moderate"):
        warn_list.append(
            f"Temperature kink near {best_t0:.1f} C (risk={risk}). It is compatible with heating "
            "emissions, but also with semi-volatile gas-particle partitioning (solid ammonium "
            "nitrate evaporates completely above a threshold temperature, a genuine kink) or with "
            "curvature the smooth term misses. Attribute it to heating only with independent "
            "evidence (activity data, a switch-date jump, or the same kink in a non-volatile "
            "co-emitted species such as CO, BC or SO2). If it is heating, use "
            "normalise_path_conditional() for Estimand A or fix an explicit activity mediator."
        )
    if float(np.mean(t_c < best_t0)) < 0.10 or float(np.mean(t_c >= best_t0)) < 0.10:
        warn_list.append(
            f"Temperature support on one side of {best_t0:.1f} C is < 10%; kink slope identification may be noisy."
        )

    return ThermalMediationAudit(
        n_obs=len(y),
        target_col=target,
        temp_col=temp_col,
        temp_unit_detected=unit_det,
        heating_base_c=best_t0,
        heating_kink_slope=kink_slope,
        heating_kink_se=kink_se,
        heating_kink_z=kink_z,
        heating_kink_p_value=kink_p,
        smooth_temp_slope=smooth_slope,
        smooth_temp_se=smooth_se,
        warm_base_c=warm_base_out,
        warm_kink_slope=warm_slope_out,
        warm_kink_se=warm_se_out,
        warm_kink_p_value=warm_p_out,
        hdd_variance_share=hdd_share,
        thermal_signal_r2=thermal_r2,
        hac_lags=hac_lags,
        rdd_jump=rdd_jump,
        rdd_se=rdd_se,
        rdd_p_value=rdd_p,
        over_adjustment_risk=risk,
        hdd_contribution=pd.Series(hdd_contrib_arr, index=dates, name="hdd_contribution"),
        profile_curve=pd.DataFrame(profile_rows),
        warnings=warn_list,
        working_scale=working_scale,
        smooth_degree=int(smooth_degree),
    )


@dataclass
class TracerRatioResult:
    """Output of :func:`normalise_tracer_ratio`."""

    df: pd.DataFrame
    target_col: str
    tracer_col: str
    target_bg_median: float
    tracer_bg_median: float
    reference_tracer_excess: float
    min_tracer_excess: float
    masked_low_snr_fraction: float
    dispersion_r2_observed: float | None
    dispersion_r2_normalised: float | None
    dispersion_mrf: float | None
    trend_observed_per_year: float
    trend_normalised_per_year: float
    trend_ratio_per_year: float
    warnings: list[str] = field(default_factory=list)

    def to_normet_frame(self) -> pd.DataFrame:
        return self.df[["observed", "normalised", "ratio"]].copy()

    def summary(self) -> str:
        lines = [
            f"Conservative Tracer-Ratio Deweathering ({self.target_col} / {self.tracer_col})",
            f"  Backgrounds (median)    : target={self.target_bg_median:.4g}, tracer={self.tracer_bg_median:.4g}",
            f"  Ref tracer excess       : {self.reference_tracer_excess:.4g} (floor={self.min_tracer_excess:.4g}, masked={100.0 * self.masked_low_snr_fraction:.1f}%)",
            f"  Annual trends (Theil-Sen): observed={self.trend_observed_per_year:+.4g}/yr, normalised={self.trend_normalised_per_year:+.4g}/yr, ratio={self.trend_ratio_per_year:+.4g}/yr",
        ]
        if self.dispersion_mrf is not None and np.isfinite(self.dispersion_mrf):
            lines.append(
                f"  Dispersion cancellation : MRF={100.0 * self.dispersion_mrf:.1f}% (R² {self.dispersion_r2_observed:.3f} -> {self.dispersion_r2_normalised:.3f})"
            )
        if self.warnings:
            lines.append("  Warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def _estimate_background(
    values: np.ndarray,
    dates: pd.DatetimeIndex,
    spec: float | pd.Series | str,
    quantile: float,
    window_days: float,
) -> np.ndarray:
    if isinstance(spec, pd.Series):
        return pd.to_numeric(spec, errors="coerce").reindex(dates).to_numpy(dtype=np.float64)
    if isinstance(spec, (int, float, np.floating)):
        return np.full(len(values), float(spec), dtype=np.float64)
    if spec == "quantile":
        fin = values[np.isfinite(values)]
        return np.full(
            len(values),
            float(np.percentile(fin, 100.0 * float(quantile))) if fin.size else 0.0,
            dtype=np.float64,
        )
    if spec == "rolling_quantile":
        win = f"{max(1, int(round(float(window_days))))}D"
        roll = (
            pd.Series(values, index=dates)
            .rolling(win, center=True, min_periods=max(5, int(round(window_days))))
            .quantile(float(quantile))
        )
        return (
            roll.ffill()
            .bfill()
            .fillna(float(np.nanpercentile(values, 100.0 * float(quantile))))
            .to_numpy(dtype=np.float64)
        )
    raise ConfigError(
        f"Background spec must be float, Series, 'quantile', or 'rolling_quantile'; got {spec!r}."
    )


def normalise_tracer_ratio(
    df: pd.DataFrame,
    target: str = "value",
    *,
    tracer_col: str,
    target_bg: float | pd.Series | str = "quantile",
    tracer_bg: float | pd.Series | str = "quantile",
    bg_quantile: float = 0.05,
    bg_window_days: float = 30.0,
    min_tracer_excess: float | None = None,
    tracer_floor_quantile: float = 0.10,
    reference_tracer_excess: float | str = "median",
    tracer_normalised_col: str | None = None,
    chem_vars: Sequence[str] | None = None,
    dispersion_vars: Sequence[str] | None = None,
    allow_negative_excess: bool = False,
) -> TracerRatioResult:
    """Algebraically eliminate shared physical dilution via a co-emitted conservative tracer ratio.

    Under the steady box balance ``C - C0 = E / (H (a + q))`` with advection rate
    ``a = u / L``, loss rate ``q = k_chem + (v_d + Lambda P) / H``, and zero-local-source
    baseline ``C0 = a C_bg / (a + q)``, the excess ratio is
    ``(E_target / E_ref) * (Phi_target / Phi_ref)`` where ``Phi = 1 / (1 + q L / u)``:

    - Exact dilution cancellation holds only when loss is negligible for both species
      (``q << a``) or matched (``q_target == q_ref``). When one species decays or washes
      out faster (e.g. reactive ``NO2`` against ``CO``, or soluble species under rain),
      ``Phi_target / Phi_ref`` still depends on wind speed, BLH and precipitation, which
      ``chem_vars`` (restricted to non-dispersion columns) cannot remove.
    - For reactive or scavenged species ``C0`` varies with wind and loss rather than
      equalling a constant or low-quantile regional ``C_bg``.
    - ``chem_vars`` regresses ``log R`` on chemical/radiation covariates without time
      controls, so any shared seasonality or trend between ``chem_vars`` and emissions is
      also removed; always compare against the unadjusted ratio.
    """
    if not (0.0 <= float(bg_quantile) < 0.5):
        raise ConfigError(f"`bg_quantile` must lie in [0, 0.5), got {bg_quantile!r}.")
    if not (0.0 <= float(tracer_floor_quantile) < 0.9):
        raise ConfigError(
            f"`tracer_floor_quantile` must lie in [0, 0.9), got {tracer_floor_quantile!r}."
        )
    work = _ensure_dated_frame(df)
    for col, lbl in ((target, "Target"), (tracer_col, "Tracer")):
        if col not in work.columns:
            raise DataError(f"{lbl} column {col!r} not found.")
    if target == tracer_col:
        raise ConfigError("`target` and `tracer_col` must be distinct columns.")

    dates = pd.DatetimeIndex(work["date"], name="date")
    y_obs = pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=np.float64)
    tr_obs = pd.to_numeric(work[tracer_col], errors="coerce").to_numpy(dtype=np.float64)
    y_bg = _estimate_background(y_obs, dates, target_bg, bg_quantile, bg_window_days)
    tr_bg = _estimate_background(tr_obs, dates, tracer_bg, bg_quantile, bg_window_days)

    y_exc = y_obs - y_bg
    if not allow_negative_excess:
        y_exc = np.where(np.isfinite(y_exc), np.maximum(0.0, y_exc), np.nan)
    tr_exc = tr_obs - tr_bg
    pos_tr = tr_exc[np.isfinite(tr_exc) & (tr_exc > 0.0)]
    if pos_tr.size < 5:
        raise DataError("Tracer column has fewer than 5 positive above-background observations.")
    if min_tracer_excess is None:
        floor_val = max(1e-9, float(np.percentile(pos_tr, 100.0 * float(tracer_floor_quantile))))
    else:
        floor_val = float(min_tracer_excess)
        if floor_val <= 0.0:
            raise ConfigError(f"`min_tracer_excess` must be positive, got {floor_val!r}.")

    both_finite = np.isfinite(y_exc) & np.isfinite(tr_exc)
    valid_ratio = both_finite & (tr_exc >= floor_val)
    ratio = np.full(len(work), np.nan, dtype=np.float64)
    ratio[valid_ratio] = y_exc[valid_ratio] / tr_exc[valid_ratio]
    masked_frac = (
        float(1.0 - np.mean(tr_exc[both_finite] >= floor_val)) if np.any(both_finite) else 1.0
    )

    if set(chem_vars or ()) & set(dispersion_vars or ()):
        raise ConfigError("chem_vars and dispersion_vars must be disjoint.")
    ratio_adj = ratio.copy()
    if chem_vars and (
        use_chem := [
            c for c in chem_vars if c in work.columns and pd.api.types.is_numeric_dtype(work[c])
        ]
    ):
        pos_r = valid_ratio & (ratio > 0.0)
        if int(pos_r.sum()) >= len(use_chem) + 10:
            Xc = (
                work.loc[pos_r, use_chem]
                .apply(pd.to_numeric, errors="coerce")
                .to_numpy(dtype=np.float64)
            )
            c_ok = np.all(np.isfinite(Xc), axis=1)
            idx_pos = np.flatnonzero(pos_r)[c_ok]
            if idx_pos.size >= len(use_chem) + 10:
                Xc_fin = Xc[c_ok]
                Zc = (Xc_fin - np.mean(Xc_fin, axis=0)) / np.where(
                    (sd := np.std(Xc_fin, axis=0)) > 1e-12, sd, 1.0
                )
                X_des = np.column_stack([np.ones(len(idx_pos)), Zc])
                xtx = X_des.T @ X_des
                xtx[1:, 1:] += np.eye(len(use_chem))
                coef = np.linalg.pinv(xtx) @ (X_des.T @ np.log(ratio[idx_pos]))
                ratio_adj[idx_pos] = ratio[idx_pos] * np.exp(-(Zc @ coef[1:]))

    if isinstance(reference_tracer_excess, (int, float, np.floating)):
        ref_exc = float(reference_tracer_excess)
    elif reference_tracer_excess in ("median", "mean"):
        agg = np.median if reference_tracer_excess == "median" else np.mean
        fin_tr_all = tr_exc[np.isfinite(tr_exc)]
        untrunc_tr = fin_tr_all if allow_negative_excess else np.maximum(0.0, fin_tr_all)
        cand_ref = float(agg(untrunc_tr)) if untrunc_tr.size else 0.0
        ref_exc = (
            cand_ref
            if cand_ref > 1e-9
            else float(agg(tr_exc[valid_ratio] if np.any(valid_ratio) else pos_tr))
        )
    else:
        raise ConfigError(
            f"`reference_tracer_excess` must be a float, 'median', or 'mean'; got {reference_tracer_excess!r}."
        )

    if tracer_normalised_col is not None:
        if tracer_normalised_col not in work.columns:
            raise DataError(f"Column {tracer_normalised_col!r} not found in DataFrame.")
        scale_arr = np.maximum(
            0.0,
            pd.to_numeric(work[tracer_normalised_col], errors="coerce").to_numpy(dtype=np.float64)
            - tr_bg,
        )
    else:
        scale_arr = np.full(len(work), ref_exc, dtype=np.float64)

    y_norm = y_bg + ratio_adj * scale_arr
    out_df = pd.DataFrame(
        {
            "observed": y_obs,
            "tracer": tr_obs,
            "target_bg": y_bg,
            "tracer_bg": tr_bg,
            "target_excess": y_exc,
            "tracer_excess": tr_exc,
            "ratio": ratio_adj,
            "normalised": y_norm,
        },
        index=dates,
    )

    disp_r2_obs = disp_r2_norm = disp_mrf = None
    if dispersion_vars and (
        d_cols := [
            c
            for c in dispersion_vars
            if c in work.columns and pd.api.types.is_numeric_dtype(work[c])
        ]
    ):
        Xd = work[d_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        ok_d = np.all(np.isfinite(Xd), axis=1) & np.isfinite(y_obs) & np.isfinite(y_norm)
        if int(ok_d.sum()) >= 20:
            disp_r2_obs, disp_r2_norm = (
                _oof_linear_r2(Xd[ok_d], y_obs[ok_d]),
                _oof_linear_r2(Xd[ok_d], y_norm[ok_d]),
            )
            if np.isfinite(disp_r2_obs) and np.isfinite(disp_r2_norm) and disp_r2_obs > 1e-6:
                disp_mrf = float(1.0 - disp_r2_norm / disp_r2_obs)

    warn_list: list[str] = []
    if chem_vars:
        warn_list.append(
            "Chemical adjustment removes associations with the selected variables, including emission changes correlated with them."
        )
    if masked_frac > 0.30:
        warn_list.append(
            f"{100.0 * masked_frac:.1f}% of rows were masked due to low tracer excess (< {floor_val:.4g}); check tracer background or lower `min_tracer_excess`."
        )
    if disp_mrf is not None and np.isfinite(disp_mrf) and disp_mrf < 0.30:
        warn_list.append(
            f"Low dispersion cancellation MRF ({100.0 * disp_mrf:.1f}%): the tracer and target may not share the same source footprint or dispersion regime."
        )

    return TracerRatioResult(
        df=out_df,
        target_col=target,
        tracer_col=tracer_col,
        target_bg_median=float(np.nanmedian(y_bg)),
        tracer_bg_median=float(np.nanmedian(tr_bg)),
        reference_tracer_excess=ref_exc,
        min_tracer_excess=floor_val,
        masked_low_snr_fraction=masked_frac,
        dispersion_r2_observed=disp_r2_obs,
        dispersion_r2_normalised=disp_r2_norm,
        dispersion_mrf=disp_mrf,
        trend_observed_per_year=_safe_theil_sen_per_year(out_df["observed"]),
        trend_normalised_per_year=_safe_theil_sen_per_year(out_df["normalised"]),
        trend_ratio_per_year=_safe_theil_sen_per_year(out_df["ratio"]),
        warnings=warn_list,
    )
