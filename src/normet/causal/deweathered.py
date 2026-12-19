# src/normet/causal/deweathered.py
"""Two-stage deweathered SCM with uncertainty propagation and transport-spillover-adjusted SCM."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..analysis.normalise import (
    _CROSSFIT_DEFAULT_EMBARGO,
    _is_time_feature,
    crossfit_normalise,
    dml_normalise,
    normalise,
)
from ..core.exceptions import ConfigError, DataError
from ..model.train import build_model
from ..utils._config import DEFAULT_SEED
from ._common import (
    _att_noise_variance,
    _format_cutoff_timestamp,
    _resolve_std_backend,
    _welch_dof,
    newey_west_se_mean,
    pivot_panel,
)
from .run_scm import run_scm

__all__ = [
    "DeweatheredSCMResult",
    "TransportSCMResult",
    "deweathered_scm",
    "transport_adjusted_scm",
]


@dataclass
class DeweatheredSCMResult:
    """Output of :func:`deweathered_scm`."""

    synthetic: pd.DataFrame
    deweathered_panel: pd.DataFrame
    att: float
    att_se_total: float
    att_se_met: float
    att_se_scm: float
    att_ci_low: float
    att_ci_high: float
    att_p_value: float
    met_variance_share: float
    confidence_level: float
    scm_backend: str
    deweather_method: str
    unit_diagnostics: pd.DataFrame


@dataclass
class TransportSCMResult:
    """Output of :func:`transport_adjusted_scm`."""

    synthetic: pd.DataFrame
    gamma: float
    gamma_se: float
    gamma_p_value: float
    att_naive: float
    att_debiased: float
    spillover_bias: float
    weights: pd.Series
    scm_backend: str
    # Slope of donor outcomes on exposure that held before the cutoff too: transport
    # of the treated site's air that the treatment did not cause. NaN when the
    # exposure is zero before the cutoff, so that it cannot be told apart.
    pre_transport_coef: float = float("nan")
    # Sampling SE of `spillover_bias` from gamma's (the SCM's own error is not in it).
    spillover_bias_se: float = float("nan")


def _block_correlated_normal(
    rng: np.random.Generator, n_rows: int, n_cols: int, block_length: int
) -> np.ndarray:
    """Zero-mean, unit-variance block-correlated Gaussian noise ``(n_rows, n_cols)``."""
    if block_length <= 1 or n_rows <= 1:
        return rng.standard_normal((n_rows, n_cols))
    L = min(int(block_length), n_rows)
    out = np.empty((n_rows, n_cols), dtype=np.float64)
    for pos in range(0, n_rows, L):
        end = min(n_rows, pos + L)
        out[pos:end] = np.sqrt(0.8) * rng.standard_normal((1, n_cols)) + np.sqrt(
            0.2
        ) * rng.standard_normal((end - pos, n_cols))
    return out


def _fit_scm_with_weights(
    df_panel: pd.DataFrame,
    *,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    treated_unit: str,
    cutoff_str: str,
    donors: list[str],
    scm_backend: str,
    scm_kwargs: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series | None, float | None]:
    """Run SCM backend, returning ``(synthetic_df, weights_or_None, ridge_lambda_or_None)``."""
    backend_l = (scm_backend or "ascm").lower()
    common = {
        "date_col": date_col,
        "unit_col": unit_col,
        "outcome_col": outcome_col,
        "treated_unit": treated_unit,
        "cutoff_date": cutoff_str,
        "donors": donors,
        **scm_kwargs,
    }
    if (fn := _resolve_std_backend(backend_l)) is not None:
        res = fn(df_panel, **common)
        return (
            res["synthetic"],
            res.get("weights"),
            (res.get("ridge_lambda") if backend_l == "ascm" else None),
        )
    return run_scm(df=df_panel, scm_backend=backend_l, **common), None, None


_DEFAULT_FIT_SCM_WITH_WEIGHTS = _fit_scm_with_weights


def _prepare_work_panel(
    df: pd.DataFrame,
    date_col: str,
    unit_col: str,
    treated_unit: str,
    cutoff_date: str | pd.Timestamp,
) -> tuple[pd.DataFrame, str, pd.Timestamp, str]:
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work[work[date_col].notna()].copy()
    work[unit_col] = work[unit_col].astype(str)
    cutoff_ts = pd.to_datetime(cutoff_date)
    return work, str(treated_unit), cutoff_ts, _format_cutoff_timestamp(cutoff_ts)


def deweathered_scm(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    unit_col: str = "ID",
    outcome_col: str = "value",
    treated_unit: str,
    cutoff_date: str | pd.Timestamp,
    donors: Sequence[str] | None = None,
    covariates: Sequence[str] | None = None,
    variables_resample: Sequence[str] | None = None,
    deweather_method: str = "dml",
    ml_backend: str = "lightgbm",
    model_config: dict[str, Any] | None = None,
    scm_backend: str = "ascm",
    scm_kwargs: Mapping[str, Any] | None = None,
    cutoff_days: float = 30.0,
    n_splits: int = 5,
    embargo: int = _CROSSFIT_DEFAULT_EMBARGO,
    n_samples: int = 100,
    log_transform: bool = False,
    use_paired: bool = True,
    n_scm_draws: int = 100,
    block_length: int | None = None,
    confidence_level: float = 0.95,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
    verbose: bool = False,
    fit_period: str = "full",
) -> DeweatheredSCMResult:
    """Two-stage meteorological normalisation + SCM with Law-of-Total-Variance uncertainty propagation.

    ``deweather_method='exact'`` fits one tree model per unit and normalises with the
    zero-variance Safe-Rust analytical engine (no weather-resampling MC error). With
    ``fit_period='pre_cutoff'`` the weather model *and* the reference weather pool use only
    pre-``cutoff_date`` rows, so post-policy observations cannot shape the deweathered
    pre-period (required for leak-free placebo-in-time checks). Only ``'exact'`` and
    ``'standard'`` support ``fit_period='pre_cutoff'``.
    """
    from scipy.stats import norm

    if not treated_unit:
        raise ConfigError("`treated_unit` must be a non-empty string.")
    if deweather_method not in ("dml", "crossfit", "standard", "world_model", "exact"):
        raise ConfigError(
            f"`deweather_method` must be 'dml', 'crossfit', 'standard', 'world_model', or 'exact', got {deweather_method!r}."
        )
    if fit_period not in ("full", "pre_cutoff"):
        raise ConfigError(f"`fit_period` must be 'full' or 'pre_cutoff', got {fit_period!r}.")
    if fit_period == "pre_cutoff" and deweather_method not in ("exact", "standard"):
        raise ConfigError(
            "`fit_period='pre_cutoff'` requires deweather_method 'exact' or 'standard'."
        )
    if not (0.0 < float(confidence_level) < 1.0):
        raise ConfigError(f"`confidence_level` must lie in (0, 1), got {confidence_level!r}.")
    for req in (date_col, unit_col, outcome_col):
        if req not in df.columns:
            raise DataError(f"Required column {req!r} not found in `df`.")

    work, treated_key, cutoff_ts, cutoff_str = _prepare_work_panel(
        df, date_col, unit_col, treated_unit, cutoff_date
    )
    all_units = list(dict.fromkeys(work[unit_col].tolist()))
    if treated_key not in all_units:
        raise DataError(f"Treated unit {treated_unit!r} not found in `{unit_col}`.")
    donor_pool = (
        [u for u in all_units if u != treated_key]
        if donors is None
        else [
            str(u) for u in dict.fromkeys(donors) if str(u) != treated_key and str(u) in all_units
        ]
    )
    if not donor_pool:
        raise DataError("No valid donor units available after excluding treated unit.")

    if covariates is None:
        excluded = {date_col, unit_col, outcome_col, "set"}
        met_inferred = [
            str(c)
            for c in work.columns
            if str(c) not in excluded
            and not _is_time_feature(str(c))
            and pd.api.types.is_numeric_dtype(work[c])
        ]
        cov_list = [*met_inferred, "day_julian", "weekday", "hour"] + (
            ["date_unix"] if deweather_method != "dml" else []
        )
    else:
        cov_list = [str(c) for c in covariates]
    res_list = (
        [str(c) for c in variables_resample]
        if variables_resample is not None
        else [c for c in cov_list if not _is_time_feature(c)]
    )

    dew_frames, diag_rows, se_by_unit, raw_by_unit = [], [], {}, {}
    for u_idx, unit in enumerate([treated_key, *donor_pool]):
        df_u = work[work[unit_col] == unit].copy()
        if date_col != "date":
            df_u = df_u.rename(columns={date_col: "date"})
        u_seed = int(seed) + 31 * u_idx

        if deweather_method == "world_model" or str(ml_backend).lower() == "world_model":
            from ..analysis.normalise import _world_model_met_cols
            from ..world_model.latent_wm import WorldModelConfig, fit_world_model

            if variables_resample is not None:
                _world_model_met_cols(df_u, cov_list, variables_resample)
            wm_kwargs = {**dict(model_config or {})}
            wm_kwargs.setdefault("seed", u_seed)
            res_u = (
                fit_world_model(df_u, [outcome_col], res_list, config=WorldModelConfig(**wm_kwargs))
                .normalise(df_u, paired=bool(use_paired), method="auto")
                .to_normet_frame(outcome_col)
            )
        elif deweather_method in ("dml", "crossfit"):
            shared_kw: dict[str, Any] = {
                "target": outcome_col,
                "covariates": cov_list,
                "variables_resample": res_list,
                "backend": ml_backend,
                "model_config": model_config,
                "n_splits": n_splits,
                "embargo": embargo,
                "paired": "log_ratio" if log_transform else "additive",
                "n_samples": n_samples,
                "log_transform": log_transform,
                "return_mc_se": True,
                "sampling": "balanced",
                "seed": u_seed,
                "n_cores": n_cores,
                "verbose": verbose,
            }
            res_u = (
                dml_normalise(df_u, cutoff_days=cutoff_days, compute_oof_metrics=False, **shared_kw)
                if deweather_method == "dml"
                else crossfit_normalise(df_u, **shared_kw)
            ).normalised
        else:
            is_exact = deweather_method == "exact"
            if fit_period == "pre_cutoff":
                from ..utils.prepare import (
                    add_date_variables,
                    check_data,
                    impute_values,
                    log1p_target,
                    process_date,
                )

                df_full = (
                    df_u.copy()
                    .pipe(process_date)
                    .pipe(check_data, covariates=cov_list, target=outcome_col)
                    .dropna(subset=["value"])
                    .reset_index(drop=True)
                )
                df_full = add_date_variables(df_full)
                dts = pd.to_datetime(df_full["date"])
                pre_mask = (dts < cutoff_ts).to_numpy()
                if int(pre_mask.sum()) < 30:
                    raise DataError(
                        f"Unit {unit!r} has only {int(pre_mask.sum())} pre-cutoff rows for fit_period='pre_cutoff'."
                    )
                df_full["set"] = np.where(pre_mask, "training", "testing")
                df_full = impute_values(
                    df_full,
                    dropna=False,
                    strategy="train_median",
                    within_split=True,
                )
                df_pre_raw = df_full.loc[pre_mask].drop(columns=["set"]).reset_index(drop=True)
                pool_u, mdl = build_model(
                    df_pre_raw,
                    target="value",
                    backend=ml_backend,
                    covariates=cov_list,
                    model_config=model_config,
                    seed=u_seed,
                    n_cores=n_cores,
                    verbose=verbose,
                    log_transform=bool(log_transform),
                )
                df_prep = log1p_target(df_full, "value") if log_transform else df_full
            else:
                df_prep, mdl = build_model(
                    df_u,
                    target=outcome_col,
                    backend=ml_backend,
                    covariates=cov_list,
                    model_config=model_config,
                    seed=u_seed,
                    n_cores=n_cores,
                    verbose=verbose,
                    log_transform=bool(log_transform),
                )
                pool_u = None
            norm_kw: dict[str, Any] = (
                {"method": "exact"}
                if is_exact
                else {"return_mc_se": True, "sampling": "balanced", "n_samples": n_samples}
            )
            res_u = normalise(
                df_prep,
                mdl,
                covariates=cov_list,
                variables_resample=res_list,
                resample_df=pool_u,
                paired="log_ratio" if log_transform else True,
                seed=u_seed,
                n_cores=n_cores,
                verbose=verbose,
                log_transform=bool(log_transform),
                **norm_kw,
            )

        est_vals = pd.to_numeric(
            res_u["paired" if (use_paired and "paired" in res_u.columns) else "normalised"],
            errors="coerce",
        )
        obs_vals = pd.to_numeric(res_u["observed"], errors="coerce")
        mc_se_s = (
            pd.to_numeric(res_u["mc_se"], errors="coerce").fillna(0.0)
            if "mc_se" in res_u.columns
            else pd.Series(0.0, index=res_u.index)
        )
        se_by_unit[unit], raw_by_unit[unit] = mc_se_s, obs_vals
        dew_frames.append(
            pd.DataFrame(
                {date_col: res_u.index, unit_col: unit, outcome_col: est_vals.to_numpy(dtype=float)}
            )
        )
        diag_rows.append(
            {
                "unit": unit,
                "role": "treated" if unit == treated_key else "donor",
                "n_obs": int(est_vals.notna().sum()),
                "mean_observed": float(np.nanmean(obs_vals)),
                "mean_deweathered": float(np.nanmean(est_vals)),
                "median_mc_se": float(np.nanmedian(mc_se_s)),
                "uncertainty_basis": "exact_zero_mc"
                if deweather_method in ("world_model", "exact")
                else "mc_weather_resampling",
            }
        )

    df_dew, scm_kw = pd.concat(dew_frames, ignore_index=True), dict(scm_kwargs or {})
    backend_l = (scm_backend or "ascm").lower()
    scm_fit_kw = dict(scm_kw)
    if backend_l in {"mcnnm", "mlscm"} and "pre_holdout" not in scm_fit_kw:
        scm_fit_kw["pre_holdout"] = True
    syn_df, weights_s, ridge_lam = _fit_scm_with_weights(
        df_dew,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        treated_unit=treated_key,
        cutoff_str=cutoff_str,
        donors=donor_pool,
        scm_backend=scm_backend,
        scm_kwargs=scm_fit_kw,
    )
    idx_all = pd.DatetimeIndex(syn_df.index)
    n_t, pre_mask, post_mask = len(idx_all), idx_all < cutoff_ts, idx_all >= cutoff_ts
    panel_wide, resolved_donors = pivot_panel(
        df_dew,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        treated_unit=treated_key,
        donors=donor_pool,
    )
    unit_list_p = [treated_key, *resolved_donors]
    se_mat = np.column_stack(
        [se_by_unit[u].reindex(idx_all).fillna(0.0).to_numpy(dtype=np.float64) for u in unit_list_p]
    )

    n_draws = max(10, int(n_scm_draws))
    blk_len = (
        max(1, int(block_length))
        if block_length is not None
        else max(1, round(float(max(int(pre_mask.sum()), 1)) ** (1.0 / 3.0)))
    )
    rng = np.random.default_rng(int(seed) + 999)
    eff_arr = syn_df["effect"].to_numpy(dtype=np.float64)
    kw_prop = dict(scm_kw)
    if backend_l == "ascm" and ridge_lam is not None and "ridge_lambda" not in kw_prop:
        kw_prop["ridge_lambda"] = float(ridge_lam)

    if not np.any(se_mat > 0.0):
        se_met = np.zeros(n_t, dtype=np.float64)
        att_se_met = 0.0
    else:
        eff_met_draws = np.empty((n_draws, n_t), dtype=np.float64)
        base_mat = panel_wide.reindex(idx_all)[unit_list_p].to_numpy(dtype=np.float64)
        # Only fixed-weight linear estimators without per-period cross-donor ridge re-estimation
        # use the closed-form perturbation; demeaned backends also perturb the pre-period intercept.
        use_linear = weights_s is not None and backend_l in {"ascm", "abadie", "did"}
        is_demeaned = (
            True if backend_l == "did" else bool(scm_kw.get("demean", backend_l == "ascm"))
        )
        if use_linear:
            assert weights_s is not None
            w_arr = weights_s.reindex(resolved_donors).fillna(0.0).to_numpy(dtype=np.float64)

        for m in range(n_draws):
            noise = _block_correlated_normal(rng, n_t, len(unit_list_p), blk_len) * se_mat
            if use_linear:
                raw_diff = noise[:, 0] - (noise[:, 1:] @ w_arr)
                pre_shift = (
                    float(np.nanmean(raw_diff[pre_mask]))
                    if (is_demeaned and np.any(pre_mask))
                    else 0.0
                )
                eff_met_draws[m] = eff_arr + (raw_diff - pre_shift)
            else:
                df_pert = pd.DataFrame(
                    {
                        date_col: np.tile(idx_all.to_numpy(), len(unit_list_p)),
                        unit_col: np.repeat(unit_list_p, n_t),
                        outcome_col: (base_mat + noise).T.ravel(),
                    }
                )
                syn_m, _, _ = _fit_scm_with_weights(
                    df_pert,
                    date_col=date_col,
                    unit_col=unit_col,
                    outcome_col=outcome_col,
                    treated_unit=treated_key,
                    cutoff_str=cutoff_str,
                    donors=resolved_donors,
                    scm_backend=scm_backend,
                    scm_kwargs=kw_prop,
                )
                eff_met_draws[m] = syn_m["effect"].reindex(idx_all).to_numpy(dtype=np.float64)

        se_met = np.nanstd(eff_met_draws, axis=0, ddof=1)
        att_se_met = (
            float(
                np.nanstd(
                    np.nanmean(eff_met_draws[:, post_mask], axis=1)
                    if np.any(post_mask)
                    else np.zeros(n_draws),
                    ddof=1,
                )
            )
            if n_draws >= 2
            else 0.0
        )

    pre_resid = eff_arr[pre_mask][np.isfinite(eff_arr[pre_mask])]
    if "effect_holdout" in syn_df.columns:
        held = syn_df["effect_holdout"].to_numpy(dtype=np.float64)[pre_mask]
        held = held[np.isfinite(held)]
        if held.size >= 4:
            pre_resid = held
    post_resid = eff_arr[post_mask][np.isfinite(eff_arr[post_mask])]

    from scipy import stats as _stats

    v1, v0, _lrv0, nu1, nu0 = _att_noise_variance(post_resid, pre_resid)
    dof_scm = float("inf")
    if pre_resid.size >= 3:
        s_pre = float(np.std(pre_resid, ddof=1))
        if np.isfinite(v1):
            v0_eff = v0 if np.isfinite(v0) else 0.0
            att_se_scm = float(np.sqrt(max(v1 + v0_eff, 0.0)))
            dof_scm = _welch_dof([(v1, float(nu1)), (v0_eff, float(nu0))])
            se_scm = np.where(post_mask, float(np.sqrt(s_pre * s_pre + max(v0_eff, 0.0))), s_pre)
        else:
            l_scm = min(blk_len, len(pre_resid))
            max_st = max(1, len(pre_resid) - l_scm + 1)
            n_pre_eff, n_post_eff = max(int(pre_resid.size), 1), max(int(post_resid.size), 1)
            n_blk = int(np.ceil((n_pre_eff + n_post_eff) / l_scm))
            boot_draws = np.array(
                [
                    pre_resid[
                        np.concatenate(
                            [np.arange(s, s + l_scm) for s in rng.integers(0, max_st, size=n_blk)]
                        )[: n_pre_eff + n_post_eff]
                    ]
                    for _ in range(n_draws)
                ],
                dtype=np.float64,
            )
            att_se_scm = (
                float(
                    np.nanstd(
                        np.nanmean(boot_draws[:, n_pre_eff:], axis=1)
                        - np.nanmean(boot_draws[:, :n_pre_eff], axis=1),
                        ddof=1,
                    )
                )
                if int(post_mask.sum()) > 0
                else 0.0
            )
            v0_boot = float(np.nanvar(np.nanmean(boot_draws[:, :n_pre_eff], axis=1), ddof=1))
            se_scm = np.where(post_mask, float(np.sqrt(s_pre * s_pre + v0_boot)), s_pre)
            dof_scm = float(max(pre_resid.size - 1, 1))
    else:
        se_scm, att_se_scm = np.zeros(n_t, dtype=np.float64), 0.0

    se_total = np.hypot(se_met, se_scm)
    att = float(np.nanmean(eff_arr[post_mask])) if np.any(post_mask) else float("nan")
    att_se_total = float(np.hypot(att_se_met, att_se_scm))
    dof_total = _welch_dof(
        [
            (att_se_met * att_se_met, float(max(n_draws - 1, 1))),
            (att_se_scm * att_se_scm, dof_scm if np.isfinite(dof_scm) else 1e6),
        ]
    )
    t_crit = (
        float(_stats.t.ppf(0.5 + 0.5 * float(confidence_level), dof_total))
        if np.isfinite(dof_total)
        else float(norm.ppf(0.5 + 0.5 * float(confidence_level)))
    )
    att_p = (
        float(
            2.0
            * (
                _stats.t.sf(abs(att) / att_se_total, dof_total)
                if np.isfinite(dof_total)
                else (1.0 - norm.cdf(abs(att) / att_se_total))
            )
        )
        if (np.isfinite(att) and att_se_total > 1e-12)
        else float("nan")
    )
    met_share = float((att_se_met**2) / (att_se_total**2)) if att_se_total**2 > 1e-15 else 0.0

    out_syn = syn_df.copy()
    out_syn["observed_raw"] = raw_by_unit[treated_key].reindex(idx_all).to_numpy(dtype=float)
    out_syn["se_met"], out_syn["se_scm"], out_syn["se_total"] = se_met, se_scm, se_total
    out_syn["ci_low"], out_syn["ci_high"] = eff_arr - t_crit * se_total, eff_arr + t_crit * se_total
    return DeweatheredSCMResult(
        synthetic=out_syn,
        deweathered_panel=df_dew,
        att=att,
        att_se_total=att_se_total,
        att_se_met=att_se_met,
        att_se_scm=att_se_scm,
        att_ci_low=att - t_crit * att_se_total if np.isfinite(att) else float("nan"),
        att_ci_high=att + t_crit * att_se_total if np.isfinite(att) else float("nan"),
        att_p_value=att_p,
        met_variance_share=met_share,
        confidence_level=float(confidence_level),
        scm_backend=scm_backend,
        deweather_method=deweather_method,
        unit_diagnostics=pd.DataFrame(diag_rows),
    )


def _two_way_demean(
    A: np.ndarray, valid: np.ndarray, *, time_fe: bool, tol: float = 1e-12, max_iter: int = 1000
) -> np.ndarray:
    """Sweep out unit (column) and, with ``time_fe``, time (row) means over ``valid`` cells.

    Alternating projections: exact after one pass on a balanced panel, and they
    converge to the two-way fixed-effects residual on an unbalanced one.
    """
    X = np.where(valid, A, 0.0)
    n_unit, n_time = np.maximum(valid.sum(axis=0), 1), np.maximum(valid.sum(axis=1), 1)
    scale = max(float(np.max(np.abs(X))) if X.size else 0.0, 1.0)
    for _ in range(max_iter):
        X = np.where(valid, X - X.sum(axis=0) / n_unit, 0.0)
        if not time_fe:
            break
        X = np.where(valid, X - (X.sum(axis=1) / n_time)[:, None], 0.0)
        if float(np.max(np.abs(X.sum(axis=0) / n_unit))) <= tol * scale:
            break
    return X


def _spillover_slope_change(
    Y: np.ndarray, F: np.ndarray, post: np.ndarray
) -> tuple[float, float, float, float, bool, str]:
    """Change in the donor outcome-exposure slope at the cutoff, with its HAC SE.

    Donor j at time t: ``Y = a_j + l_t + theta F + delta F*post + e``. ``theta`` is
    the transport of the treated site's air that predates the treatment; ``delta``
    is the change the treatment made to it, the spillover per unit exposure. Two-way
    fixed effects, then Frisch-Waugh for ``delta``; its SE is Newey-West over the
    per-time score sums, so it allows errors correlated across donors at a time and
    over time. Returns ``(delta, se, p, theta, theta_identified, status)``.
    """
    from scipy.stats import norm

    nan = float("nan")
    valid = np.isfinite(Y) & np.isfinite(F)
    if not np.any(valid):
        return 0.0, nan, nan, nan, False, "no_exposure"
    f_scale = float(np.max(np.abs(F[valid])))
    if f_scale <= 0.0:
        return 0.0, nan, nan, nan, False, "no_exposure"
    y_scale = max(float(np.max(np.abs(Y[valid]))), 1.0)
    F_n = F / f_scale
    Y_n = Y / y_scale

    time_fe = Y.shape[1] >= 2
    FP_n = F_n * post[:, None]
    y2, x1, x2 = (_two_way_demean(A, valid, time_fe=time_fe) for A in (Y_n, F_n, FP_n))
    n_valid = max(int(valid.sum()), 1)
    ss_x1, ss_x2 = float(np.sum(x1 * x1)), float(np.sum(x2 * x2))
    if ss_x2 <= 1e-16 * n_valid:
        return 0.0, nan, nan, nan, False, "no_post_variation"

    pre_cells = valid & (~post[:, None])
    pre_zero = not np.any(pre_cells) or float(np.max(np.abs(F_n[pre_cells]))) <= 1e-12

    if ss_x1 <= 1e-16 * n_valid:
        # Exposure is time-invariant per donor (e.g. F_jt == F_j): unit fixed effects
        # absorb theta * F_j completely, while delta * F_j * post_t is identified.
        x_res = x2
        theta_identified = False
        status = "unit_fe_absorbed_pre"
    else:
        c = float(np.sum(x1 * x2)) / ss_x1
        x_res = x2 - c * x1
        theta_identified = float(np.sum(x_res * x_res)) > 1e-10 * ss_x2
        if theta_identified:
            status = "identified"
        elif pre_zero:
            # Exposure is identically zero before the cutoff (F == F*post): regressing
            # on x2 estimates post-cutoff transport level kappa*(E0 + dE), which equals
            # spillover only when no pre-cutoff transport existed.
            x_res = x2
            status = "zero_pre_exposure"
        else:
            # Pre-cutoff exposure is nonzero and shifts proportionally at the cutoff
            # without within-period variation: theta and delta are collinear and
            # regressing on x2 confounds pre-existing transport with spillover.
            return 0.0, nan, nan, nan, False, "collinear_unidentified"

    ss_res = float(np.sum(x_res * x_res))
    if ss_res <= 1e-16 * n_valid:
        return 0.0, nan, nan, nan, False, "collinear_unidentified"

    delta_n = float(np.sum(x_res * y2) / ss_res)
    theta_n = float(np.sum(x1 * (y2 - delta_n * x2)) / ss_x1) if theta_identified else nan
    resid_n = y2 - delta_n * x2 - (theta_n * x1 if theta_identified else 0.0)

    obs_t = np.any(valid, axis=1)
    scores_n = np.sum(x_res * resid_n, axis=1)[obs_t]
    mean_hess_n = float(np.mean(np.sum(x_res * x_res, axis=1)[obs_t])) if np.any(obs_t) else 0.0

    scale_ratio = y_scale / f_scale
    delta = delta_n * scale_ratio
    theta = theta_n * scale_ratio if theta_identified else nan
    se = p = nan
    if int(obs_t.sum()) >= 3 and mean_hess_n > 1e-16:
        se_n = float(newey_west_se_mean(scores_n / mean_hess_n)[0])
        se = se_n * scale_ratio
        p = float(2.0 * (1.0 - norm.cdf(abs(delta_n) / se_n))) if se_n > 0.0 else 0.0
    return delta, se, p, theta, theta_identified, status


def transport_adjusted_scm(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    unit_col: str = "ID",
    outcome_col: str = "value",
    treated_unit: str,
    cutoff_date: str | pd.Timestamp,
    donors: Sequence[str] | None = None,
    spillover_exposure: pd.DataFrame | str,
    scm_backend: str = "ascm",
    scm_kwargs: Mapping[str, Any] | None = None,
) -> TransportSCMResult:
    """Synthetic control corrected for dynamic downwind transport spillover on donor sites.

    ``spillover_exposure`` is each donor's exposure to the treated site's air over
    the whole record, e.g. the footprint of a region around the treated site in the
    donor's back trajectories (:func:`~normet.analysis.transport.build_footprint_matrix`).
    Donor outcomes follow ``a_j + l_t + theta F_jt + gamma F_jt 1[t >= cutoff]``:
    ``theta`` is transport that predates the treatment, and ``gamma``, the change in
    that slope at the cutoff, is the spillover per unit exposure. The synthetic
    control is then corrected by ``gamma * sum_j w_j F_jt`` after the cutoff.

    Regressing post-cutoff outcomes on exposure alone would instead estimate the
    post-cutoff transport level, which is nonzero with no spillover at all whenever
    the treated site's air reached donors before the treatment too. When exposure is
    zero before the cutoff, ``theta`` cannot be estimated, and ``gamma`` is that level
    (a warning says so).
    """
    work, treated_key, cutoff_ts, cutoff_str = _prepare_work_panel(
        df, date_col, unit_col, treated_unit, cutoff_date
    )
    panel, resolved_donors = pivot_panel(
        work,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        treated_unit=treated_key,
        donors=list(donors) if donors is not None else None,
        parse_dates=False,
    )

    if isinstance(spillover_exposure, str):
        if spillover_exposure not in work.columns:
            raise DataError(f"spillover_exposure column {spillover_exposure!r} not found in `df`.")
        exp_wide = work.pivot_table(
            index=date_col, columns=unit_col, values=spillover_exposure, aggfunc="mean"
        ).sort_index()
    elif isinstance(spillover_exposure, pd.DataFrame):
        exp_wide = spillover_exposure.copy()
        if not isinstance(exp_wide.index, pd.DatetimeIndex):
            if date_col in exp_wide.columns:
                exp_wide = exp_wide.set_index(date_col)
            elif "date" in exp_wide.columns:
                exp_wide = exp_wide.set_index("date")
            exp_wide.index = pd.to_datetime(exp_wide.index)
        exp_wide = exp_wide.sort_index()
    else:
        raise ConfigError("`spillover_exposure` must be a DataFrame or column name string.")

    exp_aligned = pd.DataFrame(
        {
            d_u: pd.to_numeric(exp_wide[d_u], errors="coerce")
            .reindex(panel.index)
            .to_numpy(dtype=float)
            if d_u in exp_wide.columns
            else 0.0
            for d_u in resolved_donors
        },
        index=panel.index,
    )
    syn_naive, weights_s, _ = _fit_scm_with_weights(
        work,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        treated_unit=treated_key,
        cutoff_str=cutoff_str,
        donors=resolved_donors,
        scm_backend=scm_backend,
        scm_kwargs=dict(scm_kwargs or {}),
    )
    w_vec = (
        weights_s.reindex(resolved_donors).to_numpy(dtype=np.float64)
        if weights_s is not None
        else np.empty(0)
    )
    if w_vec.size == 0 or not np.all(np.isfinite(w_vec)) or float(w_vec.sum()) <= 0.0:
        w_vec = np.full(len(resolved_donors), 1.0 / len(resolved_donors), dtype=np.float64)
        weights_s = pd.Series(w_vec, index=resolved_donors, name="weight")
    assert weights_s is not None

    pre_mask, post_mask = panel.index < cutoff_ts, panel.index >= cutoff_ts
    if not np.any(pre_mask) or not np.any(post_mask):
        raise DataError("Panel must contain both pre- and post-cutoff timestamps.")

    gamma, gamma_se, gamma_p, theta, theta_identified, slope_status = _spillover_slope_change(
        panel[resolved_donors].to_numpy(dtype=np.float64),
        exp_aligned[resolved_donors].to_numpy(dtype=np.float64),
        post_mask,
    )
    if slope_status == "zero_pre_exposure" and gamma != 0.0:
        warnings.warn(
            "spillover_exposure does not vary before the cutoff beyond what unit and time effects "
            "absorb (it is zero there, say), so transport that predates the treatment cannot be "
            "separated from its change: gamma is the "
            "post-cutoff transport level, and the spillover only if the treated site's air "
            "did not reach the donors before the cutoff. Pass the exposure for the whole record.",
            UserWarning,
            stacklevel=2,
        )
    elif slope_status == "collinear_unidentified":
        warnings.warn(
            "spillover_exposure before and after the cutoff are collinear after unit and time "
            "fixed effects while pre-cutoff exposure is nonzero: pre-existing transport cannot "
            "be separated from policy spillover, so spillover adjustment is skipped (gamma=0).",
            UserWarning,
            stacklevel=2,
        )

    idx_syn = pd.DatetimeIndex(syn_naive.index)
    obs_arr, syn_naive_arr, eff_naive = (
        syn_naive[c].to_numpy(dtype=np.float64) for c in ("observed", "synthetic", "effect")
    )
    syn_debiased: np.ndarray
    if gamma != 0.0 and _fit_scm_with_weights is _DEFAULT_FIT_SCM_WITH_WEIGHTS:
        # Clean post-cutoff donor outcomes directly and refit the SCM backend so ridge-
        # augmented or non-simplex backends propagate their true effective weights.
        exp_lookup = exp_aligned[resolved_donors].fillna(0.0)
        work_clean = work.copy()
        d_mask = work_clean[unit_col].isin(resolved_donors) & (work_clean[date_col] >= cutoff_ts)
        if np.any(d_mask):
            d_dates = pd.DatetimeIndex(work_clean.loc[d_mask, date_col])
            d_units = work_clean.loc[d_mask, unit_col].to_numpy()
            r_idx = exp_lookup.index.get_indexer(d_dates)
            c_idx = exp_lookup.columns.get_indexer(d_units)
            exp_vals = np.where(
                (r_idx >= 0) & (c_idx >= 0),
                exp_lookup.to_numpy(dtype=np.float64)[np.maximum(r_idx, 0), np.maximum(c_idx, 0)],
                0.0,
            )
            work_clean.loc[d_mask, outcome_col] = (
                pd.to_numeric(work_clean.loc[d_mask, outcome_col], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                - gamma * exp_vals
            )
        syn_clean, weights_clean, _ = _fit_scm_with_weights(
            work_clean,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            treated_unit=treated_key,
            cutoff_str=cutoff_str,
            donors=resolved_donors,
            scm_backend=scm_backend,
            scm_kwargs=dict(scm_kwargs or {}),
        )
        if weights_clean is not None:
            wc = weights_clean.reindex(resolved_donors).to_numpy(dtype=np.float64)
            if wc.size > 0 and np.all(np.isfinite(wc)) and float(wc.sum()) > 0.0:
                weights_s = weights_clean
        syn_debiased = syn_clean["synthetic"].reindex(idx_syn).to_numpy(dtype=np.float64)
        spillover = (syn_naive_arr - syn_debiased) * (idx_syn >= cutoff_ts).astype(np.float64)
        syn_debiased = np.where(idx_syn >= cutoff_ts, syn_debiased, syn_naive_arr)
    else:
        spillover = (
            (
                exp_aligned[resolved_donors].reindex(idx_syn).fillna(0.0).to_numpy(dtype=np.float64)
                @ w_vec
            )
            * gamma
            * (idx_syn >= cutoff_ts).astype(np.float64)
        )
        syn_debiased = syn_naive_arr - spillover
    eff_debiased = obs_arr - syn_debiased
    out_df = pd.DataFrame(
        {
            "observed": obs_arr,
            "synthetic_naive": syn_naive_arr,
            "synthetic": syn_debiased,
            "effect_naive": eff_naive,
            "effect": eff_debiased,
            "spillover_adjustment": spillover,
        },
        index=idx_syn,
    )
    out_df.index.name = "date"
    post_syn = idx_syn >= cutoff_ts
    eff_valid = post_syn & np.isfinite(eff_naive) & np.isfinite(eff_debiased)
    att_naive = (
        float(np.mean(eff_naive[eff_valid]))
        if np.any(eff_valid)
        else float(np.nanmean(eff_naive[post_syn]))
    )
    att_debiased = (
        float(np.mean(eff_debiased[eff_valid]))
        if np.any(eff_valid)
        else float(np.nanmean(eff_debiased[post_syn]))
    )
    spill_bias = att_debiased - att_naive
    # Conditional on the SCM operator, spillover_bias scales linearly with gamma.
    bias_se = (
        float(abs(spill_bias / gamma) * gamma_se)
        if (gamma and np.isfinite(spill_bias) and np.isfinite(gamma_se))
        else float("nan")
    )
    return TransportSCMResult(
        synthetic=out_df,
        gamma=gamma,
        gamma_se=gamma_se,
        gamma_p_value=gamma_p,
        att_naive=att_naive,
        att_debiased=att_debiased,
        spillover_bias=att_debiased - att_naive,
        weights=weights_s,
        scm_backend=scm_backend,
        pre_transport_coef=theta,
        spillover_bias_se=bias_se,
    )
