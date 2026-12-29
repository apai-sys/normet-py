# src/normet/analysis/diagnostics.py
"""Quality diagnostics for meteorological normalisation: MRF, support, separability, mediation, and EIV."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, NormetError
from ..core.met_coords import (  # noqa: F401 - compatibility exports
    _DIRECTIONS,
    _is_time_feature,
    _support_coordinates,
    support_audit,
)
from ..core.separability import (  # noqa: F401 - compatibility exports
    _best_spread_pred,
    _block_bootstrap_rc_upper,
    _interaction_rho_lower_bound,
    _interaction_w2_lower_bound,
    _lag_autocorr,
    _oof_extratrees_predict,
    _oof_r2_linear,
    _oof_r2_nonlinear,
    _oof_r2_raw,
    _oof_residual_correction_details,
    _oof_residual_correction_score,
    _oof_ridge_predict,
    _power_transform,
    _rc_from_arrays,
    counterfactual_separability_audit,
)
from ..core.specs import CausalMetSchema
from ..core.time_align import (
    _align_by_date as _align_by_date,
)
from ..utils._config import DEFAULT_SEED

__all__ = [
    "NormalisationDiagnostics",
    "counterfactual_separability_audit",
    "support_audit",
    "diagnose_normalisation",
]


def _prepare_support_frame(
    frame: pd.DataFrame, *, name: str, met_cols: Sequence[str], require_all: bool = False
) -> pd.DataFrame:
    """Validate and optionally date-align an external support reference frame."""
    work = (
        _align_by_date(frame)
        if ("date" in frame.columns or isinstance(frame.index, pd.DatetimeIndex))
        else frame.copy()
    )
    if len(work) == 0:
        raise ValueError(f"`{name}` must contain at least one valid row.")
    if require_all:
        missing = [
            c
            for c in met_cols
            if c not in work.columns or not pd.api.types.is_numeric_dtype(work[c])
        ]
        if missing:
            raise ValueError(f"`{name}` is missing numeric meteorological column(s): {missing}.")
    avail = [c for c in met_cols if c in work.columns and pd.api.types.is_numeric_dtype(work[c])]
    if not avail:
        raise ValueError(
            f"`{name}` contains none of the numeric meteorological columns {list(met_cols)!r}."
        )
    return work


@dataclass
class NormalisationDiagnostics:
    """Comprehensive diagnostic report for a de-weathered time series."""

    mrf_linear: float
    mrf_nonlinear: float | None
    r2_met_observed_linear: float
    r2_met_normalised_linear: float
    r2_met_observed_nonlinear: float | None
    r2_met_normalised_nonlinear: float | None
    variable_correlations: pd.DataFrame
    overcorrection_flags: list[str]
    support_fraction: float | None
    support_per_col: dict[str, float]
    extrapolation_rate: float | None
    mc_se_summary: dict[str, float] | None = None
    residual_diagnostics: dict[str, float] | None = None
    counterfactual_diagnostics: dict[str, Any] | None = None
    thermal_mediation: dict[str, Any] | None = None
    diurnal_eiv: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)

    audit_status: dict[str, str] = field(default_factory=dict)
    pool_support_fraction: float | None = None
    pool_support_per_col: dict[str, float] | None = None
    pool_extrapolation_rate: float | None = None
    train_support: dict[str, Any] | None = None
    aerosol_feedback: dict[str, Any] | None = None

    def summary(self) -> pd.DataFrame:
        """Return a tidy two-column (``metric``, ``value``) summary table."""
        rows: list[tuple[str, Any]] = [
            ("mrf_linear", self.mrf_linear),
            ("mrf_nonlinear", self.mrf_nonlinear),
            ("r2_met_observed_linear", self.r2_met_observed_linear),
            ("r2_met_normalised_linear", self.r2_met_normalised_linear),
            ("r2_met_observed_nonlinear", self.r2_met_observed_nonlinear),
            ("r2_met_normalised_nonlinear", self.r2_met_normalised_nonlinear),
            ("support_fraction", self.support_fraction),
            ("extrapolation_rate", self.extrapolation_rate),
            ("n_overcorrection_flags", len(self.overcorrection_flags)),
        ]
        if self.pool_support_fraction is not None:
            rows.append(("pool_support_fraction", self.pool_support_fraction))
        if self.pool_extrapolation_rate is not None:
            rows.append(("pool_extrapolation_rate", self.pool_extrapolation_rate))
        rows.extend((f"{name}_status", status) for name, status in self.audit_status.items())
        blocks: list[tuple[dict[str, Any] | None, str, tuple[str, ...] | None]] = [
            (self.train_support, "train_", None),
            (self.mc_se_summary, "mc_", None),
            (self.residual_diagnostics, "residual_", None),
            (self.counterfactual_diagnostics, "cf_", None),
            (
                self.aerosol_feedback,
                "feedback_",
                (
                    "severity",
                    "collider_severity",
                    "first_stage_f",
                    "first_stage_r2_oof",
                    "weak_iv_warning",
                ),
            ),
            (
                self.thermal_mediation,
                "mediation_",
                (
                    "over_adjustment_risk",
                    "heating_base_c",
                    "heating_kink_slope",
                    "heating_kink_p_value",
                    "hdd_variance_share",
                ),
            ),
            (
                self.diurnal_eiv,
                "eiv_",
                (
                    "severity",
                    "trend_night_minus_day_per_year",
                    "trend_diff_p_value",
                    "day_proxy_leakage_r2",
                    "night_proxy_leakage_r2",
                    "stagnation_divergence_spearman",
                ),
            ),
        ]
        for mapping, prefix, allow in blocks:
            if not mapping:
                continue
            keys = [k for k in allow if k in mapping] if allow is not None else list(mapping)
            for k in keys:
                if not isinstance(mapping[k], dict):
                    rows.append((f"{prefix}{k}", mapping[k]))
        if self.aerosol_feedback and "feedback_share" in self.aerosol_feedback:
            rows.append(("feedback_share", self.aerosol_feedback["feedback_share"]))
        return pd.DataFrame(rows, columns=["metric", "value"])

    def __str__(self) -> str:
        def _pct(v: float | None) -> str:
            return f"{100 * v:.1f}%" if v is not None and np.isfinite(v) else "n/a"

        lines = [
            f"NormalisationDiagnostics: MRF(lin)={_pct(self.mrf_linear)}, MRF(nl)={_pct(self.mrf_nonlinear)}",
            f"  support={_pct(self.support_fraction)}, extrapolation_rate={_pct(self.extrapolation_rate)}"
            + (
                f", pool_support={_pct(self.pool_support_fraction)}, pool_extrapolation_rate={_pct(self.pool_extrapolation_rate)}"
                if self.pool_support_fraction is not None
                else ""
            )
            + f", overcorrection_flags={self.overcorrection_flags or 'none'}",
        ]
        parts = []
        if self.thermal_mediation:
            parts.append(
                f"Trap1_mediation={self.thermal_mediation.get('over_adjustment_risk', 'n/a')}"
            )
        if self.diurnal_eiv:
            parts.append(f"Trap3_eiv={self.diurnal_eiv.get('severity', 'n/a')}")
        if self.aerosol_feedback:
            parts.append(f"Trap3_feedback={self.aerosol_feedback['severity']}")
        if parts:
            lines.append("  causal_physics: " + ", ".join(parts))
        if self.warnings:
            lines.append("  warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def diagnose_normalisation(
    df_norm: pd.DataFrame,
    df_met: pd.DataFrame,
    *,
    met_cols: Sequence[str] | None = None,
    normalised_col: str = "normalised",
    observed_col: str = "observed",
    resample_df: pd.DataFrame | None = None,
    train_df: pd.DataFrame | None = None,
    model: object | None = None,
    log_transform: bool | str = "auto",
    back_transform: str = "arithmetic",
    smearing_factor: float | None = None,
    nonlinear_mrf: bool = True,
    audit_mediation: bool = True,
    audit_eiv: bool = True,
    temp_col: str | None = None,
    seed: int = DEFAULT_SEED,
    schema: CausalMetSchema | None = None,
    audit_feedback: bool | None = None,
) -> NormalisationDiagnostics:
    """Audit normalisation and screen for feedback when both weather roles are available.

    Pass an explicit schema for custom instruments. Set audit_feedback=True
    to request a recorded reason even if the required roles are absent.
    """
    from scipy.stats import spearmanr

    from ..utils.cv import blocked_time_cv
    from .feedback import audit_aerosol_feedback

    if schema is not None and (not isinstance(schema, CausalMetSchema) or audit_feedback is False):
        raise ConfigError("A feedback schema requires the feedback audit.")

    if not isinstance(log_transform, bool) and log_transform != "auto":
        raise ValueError(f"`log_transform` must be bool or 'auto', got {log_transform!r}.")
    if back_transform not in ("arithmetic", "smearing", "geometric"):
        raise ValueError(
            f"`back_transform` must be 'arithmetic', 'smearing', or 'geometric', got {back_transform!r}."
        )
    df_met_logged_cols = set(df_met.attrs.get("_normet_log1p_cols", ()))
    norm_idx, met_idx = _align_by_date(df_norm), _align_by_date(df_met)
    for req_col in (normalised_col, observed_col):
        if req_col not in norm_idx.columns:
            raise ValueError(f"Column {req_col!r} not found in `df_norm`.")

    if met_cols is None:
        excluded = {
            "date",
            "value",
            "set",
            observed_col,
            normalised_col,
            "normalised",
            "observed",
            "paired",
            "factual",
            "weather_effect",
            "mc_se",
            "fold",
        }
        inferred = [
            c
            for c in met_idx.columns
            if c not in excluded
            and not _is_time_feature(c)
            and pd.api.types.is_numeric_dtype(met_idx[c])
        ]
    else:
        inferred = [
            c
            for c in met_cols
            if c in met_idx.columns and pd.api.types.is_numeric_dtype(met_idx[c])
        ]
    if not inferred:
        raise ValueError("No numeric meteorological columns found for diagnostics.")

    if not norm_idx.index.is_unique:
        norm_idx = norm_idx.groupby(level=0).mean(numeric_only=True)
    if not met_idx.index.is_unique:
        agg_met = (
            met_idx[met_idx.select_dtypes(include=[np.number]).columns].groupby(level=0).mean()
        )
        if "set" in met_idx.columns:
            agg_met["set"] = met_idx["set"].groupby(level=0).first()
        met_idx = agg_met

    common = norm_idx.index.intersection(met_idx.index)
    if common.empty:
        raise ValueError("`df_norm` and `df_met` share no common timestamps.")

    norm_al, met_al = norm_idx.loc[common], met_idx.loc[common]
    y_obs = pd.to_numeric(norm_al[observed_col], errors="coerce").to_numpy(dtype=float)
    y_norm = pd.to_numeric(norm_al[normalised_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(y_obs) & np.isfinite(y_norm)
    if int(valid.sum()) < 5:
        raise ValueError("Need at least 5 finite paired observations for diagnostics.")

    norm_al, met_al, y_obs, y_norm = (
        norm_al.iloc[valid],
        met_al.iloc[valid],
        y_obs[valid],
        y_norm[valid],
    )
    X_df = met_al[inferred].apply(pd.to_numeric, errors="coerce")
    X_mat = X_df.to_numpy(dtype=np.float64, na_value=np.nan)

    n = len(y_obs)
    folds = list(
        blocked_time_cv(
            pd.DataFrame({"date": norm_al.index}), n_splits=max(2, min(3, n // 5)), embargo=0
        )
    )
    r2_obs_lin, r2_norm_lin = (
        _oof_r2_linear(X_mat, y_obs, folds),
        _oof_r2_linear(X_mat, y_norm, folds),
    )
    mrf_lin = float(1.0 - r2_norm_lin / r2_obs_lin) if r2_obs_lin > 1e-6 else float("nan")

    r2_obs_nl = r2_norm_nl = mrf_nl = None
    if nonlinear_mrf and n >= 30 and folds:
        r2_obs_nl = _oof_r2_nonlinear(X_mat, y_obs, folds, seed=seed)
        r2_norm_nl = _oof_r2_nonlinear(X_mat, y_norm, folds, seed=seed)
        if r2_obs_nl is not None and r2_norm_nl is not None:
            mrf_nl = float(1.0 - r2_norm_nl / r2_obs_nl) if r2_obs_nl > 1e-6 else float("nan")

    corr_rows: list[dict[str, Any]] = []
    over_flags: list[str] = []
    for c in inferred:
        xc = X_df[c].to_numpy(dtype=float)
        ok = np.isfinite(xc)
        if int(ok.sum()) < 5 or float(np.std(xc[ok])) <= 1e-12:
            r_o = p_o = r_n = p_n = float("nan")
        else:
            res_o, res_n = spearmanr(xc[ok], y_obs[ok]), spearmanr(xc[ok], y_norm[ok])
            r_o, p_o, r_n, p_n = (
                float(res_o.statistic),
                float(res_o.pvalue),
                float(res_n.statistic),
                float(res_n.pvalue),
            )
        sign_flip = bool(
            np.isfinite(r_o)
            and np.isfinite(r_n)
            and abs(r_o) >= 0.1
            and abs(r_n) >= 0.05
            and np.sign(r_o) != np.sign(r_n)
        )
        if sign_flip:
            over_flags.append(c)
        corr_rows.append(
            {
                "variable": c,
                "spearman_observed": r_o,
                "p_observed": p_o,
                "spearman_normalised": r_n,
                "p_normalised": p_n,
                "abs_reduction": abs(r_o) - abs(r_n)
                if (np.isfinite(r_o) and np.isfinite(r_n))
                else float("nan"),
                "sign_flip": sign_flip,
            }
        )
    corr_df = pd.DataFrame(corr_rows)
    pool_al = (
        _prepare_support_frame(resample_df, name="resample_df", met_cols=inferred)
        if resample_df is not None
        else met_al
    )
    requested_met = list(met_cols) if met_cols is not None else inferred
    sup = support_audit(met_al, pool_al, requested_met)
    sup_pool: dict[str, Any] | None = (
        support_audit(pool_al, met_al, requested_met) if resample_df is not None else None
    )

    train_ref: pd.DataFrame | None = None
    train_source: str | None = None
    if train_df is not None:
        train_ref = _prepare_support_frame(
            train_df, name="train_df", met_cols=inferred, require_all=True
        )
        train_source = "train_df"
    elif "set" in met_idx.columns:
        tr_mask_full = (met_idx["set"].astype(str).str.strip().str.lower() == "training").to_numpy()
        if int(tr_mask_full.sum()) >= 10 and (
            not bool(np.all(tr_mask_full)) or resample_df is not None
        ):
            train_ref = met_idx.iloc[tr_mask_full]
            train_source = "set_column"

    train_sup_diag: dict[str, Any] | None = None
    if train_ref is not None and train_source is not None:
        t_vs_tr = support_audit(met_al, train_ref, requested_met)
        p_vs_tr = (
            support_audit(pool_al, train_ref, requested_met) if resample_df is not None else t_vs_tr
        )
        train_sup_diag = {
            "source": train_source,
            "n_train": int(t_vs_tr["n_pool"]),
            "target_support_fraction": float(t_vs_tr["support_fraction"]),
            "target_per_col": dict(t_vs_tr["per_col"]),
            "target_extrapolation_rate": float(t_vs_tr["extrapolation_rate"]),
            "pool_support_fraction": float(p_vs_tr["support_fraction"]),
            "pool_per_col": dict(p_vs_tr["per_col"]),
            "pool_extrapolation_rate": float(p_vs_tr["extrapolation_rate"]),
        }

    mc_se_summary: dict[str, float] | None = None
    if "mc_se" in norm_al.columns:
        se = pd.to_numeric(norm_al["mc_se"], errors="coerce").to_numpy(dtype=float)
        if np.any(ok_se := np.isfinite(se)):
            rse = se[ok_se] / np.maximum(np.abs(y_norm[ok_se]), 1e-12)
            mc_se_summary = {
                "median_se": float(np.median(se[ok_se])),
                "p95_se": float(np.percentile(se[ok_se], 95.0)),
                "median_rse": float(np.median(rse)),
                "p95_rse": float(np.percentile(rse, 95.0)),
            }

    prediction_error: str | None = None
    y_fact: np.ndarray | None = None
    if "factual" in norm_al.columns:
        cand_f = pd.to_numeric(norm_al["factual"], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(cand_f).sum() >= 5:
            y_fact = cand_f
    elif model is not None:
        try:
            from ..model.predict import ml_predict
            from ..utils.prepare import compute_duan_smearing

            cand_f = np.asarray(ml_predict(model, met_al, num_threads=1), dtype=float)
            if cand_f.shape != y_obs.shape:
                prediction_error = "Expected one factual prediction per observed row."
            else:
                fin_cf = np.isfinite(cand_f) & np.isfinite(y_obs)
                need_expm1 = False
                if isinstance(log_transform, bool):
                    need_expm1 = log_transform
                elif int(fin_cf.sum()) >= 5 and bool(np.all(y_obs[fin_cf] >= -1e-9)):
                    yo_f, cf_f = np.maximum(y_obs[fin_cf], 0.0), cand_f[fin_cf]
                    if bool(np.all(cf_f < 25.0)):
                        mse_phys = float(np.mean((cf_f - yo_f) ** 2))
                        mse_log = float(np.mean((cf_f - np.log1p(yo_f)) ** 2))
                        if (
                            df_met_logged_cols
                            and float(np.median(yo_f)) > float(np.median(cf_f)) + 1.0
                        ):
                            need_expm1 = mse_log * 10.0 < mse_phys
                        elif float(np.median(yo_f)) > 10.0:
                            need_expm1 = mse_log * 25.0 < mse_phys
                if need_expm1:
                    if back_transform == "smearing":
                        if smearing_factor is not None:
                            phi = float(smearing_factor)
                        else:
                            ref_m = np.ones(len(y_obs), dtype=bool)
                            if "set" in met_al.columns:
                                tr_cand = (met_al["set"].to_numpy() == "training") & fin_cf
                                if not np.any(tr_cand):
                                    raise ValueError("No finite training residuals for smearing.")
                                ref_m = tr_cand
                            phi = compute_duan_smearing(
                                np.log1p(np.maximum(y_obs[ref_m], 0.0)), cand_f[ref_m]
                            )
                        cand_f = np.clip(phi * np.exp(cand_f) - 1.0, 0.0, None)
                    else:
                        cand_f = np.clip(np.expm1(cand_f), 0.0, None)
                y_fact = cand_f
        except Exception as exc:
            prediction_error = f"{type(exc).__name__}: {exc}"

    residual_diag: dict[str, float] | None = None
    cf_diag: dict[str, Any] | None = None
    if y_fact is not None:
        ok_f = np.isfinite(y_fact)
        n_cf = int(ok_f.sum())
        if n_cf >= 5:
            resid = y_obs[ok_f] - y_fact[ok_f]
            residual_diag = {
                "rmse": float(np.sqrt(np.mean(resid**2))),
                "mae": float(np.mean(np.abs(resid))),
                "lag1_acf": _lag_autocorr(resid, 1),
                "lag24_acf": _lag_autocorr(resid, 24),
            }
            if "set" in met_al.columns:
                set_arr = met_al.loc[met_al.index[ok_f], "set"].to_numpy()
                tr_m, te_m = set_arr == "training", set_arr == "testing"
                if np.any(tr_m) and np.any(te_m):
                    tr_r, te_r = (
                        float(np.sqrt(np.mean(resid[tr_m] ** 2))),
                        float(np.sqrt(np.mean(resid[te_m] ** 2))),
                    )
                    residual_diag.update(
                        {
                            "train_rmse": tr_r,
                            "test_rmse": te_r,
                            "overfit_ratio": te_r / max(tr_r, 1e-12),
                        }
                    )
        if n_cf >= 10:
            # Build internal folds on the actual pairs. A whole missing weather
            # block must not become an empty, implicitly in-sample holdout.
            paired = ok_f & np.isfinite(X_mat).all(axis=1)
            n_paired = int(paired.sum())
            sub_folds = None
            if paired.all():
                sub_folds = folds
            elif n_paired >= 10:
                sub_folds = list(
                    blocked_time_cv(
                        pd.DataFrame({"date": norm_al.index[paired]}),
                        n_splits=min(3, n_paired // 5),
                        embargo=0,
                    )
                )
            cf_diag = counterfactual_separability_audit(
                y_obs[paired],
                y_fact[paired],
                X_mat[paired],
                folds=sub_folds,
                nonlinear=nonlinear_mrf,
                met_names=inferred,
                seed=seed,
            )

    # Trap 1: zero-external-data RKD/HDD thermal mediation audit
    audit_status = {
        "mediation": "insufficient data" if audit_mediation else "disabled",
        "separability": "completed" if cf_diag is not None else "insufficient data",
        "eiv": "insufficient data" if audit_eiv else "disabled",
    }
    if cf_diag is not None and cf_diag.get("status") == "unavailable":
        prediction_error = cf_diag["reason"]
    if prediction_error is not None:
        audit_status["separability"] = "unavailable"
        audit_status["separability_reason"] = prediction_error
    med_diag: dict[str, Any] | None = None
    resolved_temp = (
        temp_col
        if (temp_col is not None and temp_col in met_al.columns)
        else next(
            (
                c
                for c in inferred
                if c.lower() in {"t2m", "temp", "temperature", "air_temp", "tas", "t_2m"}
            ),
            None,
        )
    )
    if audit_mediation and resolved_temp is not None and n >= 40:
        try:
            from .mediation import audit_thermal_mediation

            thermal_derived_lower = {
                "ssrd",
                "rh",
                "rh_derived",
                "d2m",
                "dewpoint",
                "dewpoint_depression",
                "vpd",
                "hdd",
                "cdd",
                "nocturnal_cooling_rate",
                "diurnal_temp_range",
                "shear_stability_proxy",
                "photochemical_dose",
                "radiative_cooling_flux",
                "dtheta_dz",
                "bulk_richardson",
            }
            disp_for_med = [
                c for c in inferred if c != resolved_temp and c.lower() not in thermal_derived_lower
            ]
            med_df = met_al[[resolved_temp, *disp_for_med]].reset_index(drop=True)
            med_df["__obs__"], med_df["date"] = y_obs, norm_al.index.to_numpy()
            # Non-negative concentrations are audited on the unit-free log scale with a
            # quadratic smooth term (log_transform="auto"): the raw scale mislocates the
            # kink under multiplicative dilution, so it is not consulted first.
            med_res = audit_thermal_mediation(
                med_df,
                target="__obs__",
                temp_col=resolved_temp,
                dispersion_vars=disp_for_med or None,
            )
            med_diag = med_res.to_dict()
        except Exception as exc:
            audit_status["mediation"] = f"failed: {exc}"
        else:
            audit_status["mediation"] = "completed"

    # Trap 3: zero-external-data diurnal CBL vs SBL EIV leakage audit
    eiv_diag: dict[str, Any] | None = None
    if audit_eiv and n >= 48:
        hrs = pd.DatetimeIndex(norm_al.index).hour.to_numpy()
        if (
            int(np.isin(hrs, [13, 14, 15, 16]).sum()) >= 15
            and int(np.isin(hrs, [22, 23, 0, 1, 2, 3, 4, 5]).sum()) >= 15
        ):
            try:
                from .eiv import audit_diurnal_eiv

                blh_c = next((c for c in inferred if c.lower() in {"blh", "pblh"}), "blh")
                ws_c = next((c for c in inferred if c.lower() in {"ws", "wind_speed"}), "ws")
                eiv_diag = audit_diurnal_eiv(
                    norm_al,
                    met_al,
                    normalised_col=normalised_col,
                    observed_col=observed_col,
                    blh_col=blh_c,
                    ws_col=ws_c,
                    temp_col=resolved_temp or "t2m",
                ).to_dict()
            except Exception as exc:
                audit_status["eiv"] = f"failed: {exc}"
            else:
                audit_status["eiv"] = "completed"

    support_warns: list[str] = []
    support_checks = {"support": sup}
    if sup_pool is not None:
        support_checks["pool_support"] = sup_pool
    if train_sup_diag is not None:
        support_checks.update(target_vs_train=t_vs_tr, pool_vs_train=p_vs_tr)
    for name, check in support_checks.items():
        if check["status"] != "completed":
            audit_status[name] = check["status"]
            support_warns.append(
                f"{name} audit {check['status']}: unavailable columns {check['missing_cols']}, "
                f"complete reference rows {check['n_pool_complete']}. "
                "Full joint support cannot be assessed."
            )
    if train_source == "train_df" and train_sup_diag is not None:
        if train_sup_diag["target_support_fraction"] < 0.9:
            support_warns.append(
                f"Low target marginal support fraction ({train_sup_diag['target_support_fraction']:.2f} < 0.90) vs training data."
            )
        if train_sup_diag["target_extrapolation_rate"] > 0.1:
            support_warns.append(
                f"High target multivariate kNN extrapolation rate ({train_sup_diag['target_extrapolation_rate']:.2f} > 0.10) vs training data."
            )
        if resample_df is not None:
            if train_sup_diag["pool_support_fraction"] < 0.9:
                support_warns.append(
                    f"Low resampling-pool marginal support fraction ({train_sup_diag['pool_support_fraction']:.2f} < 0.90) vs training data."
                )
            if train_sup_diag["pool_extrapolation_rate"] > 0.1:
                support_warns.append(
                    f"High resampling-pool multivariate kNN extrapolation rate ({train_sup_diag['pool_extrapolation_rate']:.2f} > 0.10) vs training data."
                )
    else:
        if sup["support_fraction"] < 0.9:
            support_warns.append(
                f"Low marginal support fraction ({sup['support_fraction']:.2f} < 0.90) vs pool."
            )
        if sup["extrapolation_rate"] > 0.1:
            support_warns.append(
                f"High multivariate kNN extrapolation rate ({sup['extrapolation_rate']:.2f} > 0.10) vs pool."
            )
        if train_source == "set_column" and train_sup_diag is not None:
            if train_sup_diag["target_support_fraction"] < 0.9:
                support_warns.append(
                    f"Low target marginal support fraction ({train_sup_diag['target_support_fraction']:.2f} < 0.90) vs training split."
                )
            if train_sup_diag["target_extrapolation_rate"] > 0.1:
                support_warns.append(
                    f"High target multivariate kNN extrapolation rate ({train_sup_diag['target_extrapolation_rate']:.2f} > 0.10) vs training split."
                )
            if resample_df is not None:
                if train_sup_diag["pool_support_fraction"] < 0.9:
                    support_warns.append(
                        f"Low resampling-pool marginal support fraction ({train_sup_diag['pool_support_fraction']:.2f} < 0.90) vs training split (pass train_df=... if the model was trained on a broader dataset)."
                    )
                if train_sup_diag["pool_extrapolation_rate"] > 0.1:
                    support_warns.append(
                        f"High resampling-pool multivariate kNN extrapolation rate ({train_sup_diag['pool_extrapolation_rate']:.2f} > 0.10) vs training split (pass train_df=... if the model was trained on a broader dataset)."
                    )
        elif sup_pool is not None and (
            sup_pool["support_fraction"] < 0.9 or sup_pool["extrapolation_rate"] > 0.1
        ):
            support_warns.append(
                f"Resampling pool extends outside target meteorology (pool support={sup_pool['support_fraction']:.2f}, pool kNN extrapolation={sup_pool['extrapolation_rate']:.2f}); counterfactual draws extrapolate unless the model was trained on the broader pool (pass train_df=... to verify)."
            )

    warn_list = [
        msg
        for cond, msg in (
            (
                np.isfinite(mrf_lin) and mrf_lin < 0.5,
                f"Low linear MRF ({mrf_lin:.2f} < 0.50): substantial meteorological signal remains.",
            ),
            (
                mrf_nl is not None and np.isfinite(mrf_nl) and mrf_nl < 0.5,
                f"Low nonlinear MRF ({mrf_nl:.2f} < 0.50): nonlinear meteorological signal remains."
                if mrf_nl is not None
                else "",
            ),
            (
                bool(over_flags),
                f"Potential meteorological over-correction (sign flip) on: {', '.join(over_flags)}.",
            ),
            *((True, w) for w in support_warns),
            (
                mc_se_summary is not None and mc_se_summary["p95_rse"] > 0.05,
                f"Monte Carlo P95 RSE is {mc_se_summary['p95_rse']:.3f} (> 0.05); increase n_samples or use sampling='balanced'."
                if mc_se_summary
                else "",
            ),
            (
                residual_diag is not None and residual_diag.get("overfit_ratio", 0.0) > 1.5,
                f"Train/test residual ratio {residual_diag.get('overfit_ratio', 0.0):.2f} > 1.50 suggests in-sample overfitting."
                if residual_diag
                else "",
            ),
        )
        if cond
    ]
    if cf_diag is not None:
        rc_lin_v, rc_nl_v = (
            float(cf_diag.get("rc_score_linear", float("nan"))),
            cf_diag.get("rc_score_nonlinear"),
        )
        if (np.isfinite(rc_lin_v) and rc_lin_v > 0.10) or (
            rc_nl_v is not None and np.isfinite(float(rc_nl_v)) and float(rc_nl_v) > 0.15
        ):
            warn_list.append(
                f"Factual residual retains meteorological predictability (RC-score={rc_lin_v:.2f}); action-contrast bias may affect counterfactuals (consider debias_icn_residuals or refit)."
            )
        rho_r, rho_l = (
            float(cf_diag.get("interaction_rho_lb_raw", float("nan"))),
            float(cf_diag.get("interaction_rho_lb_log", float("nan"))),
        )
        if np.isfinite(rho_r) and rho_r > 0.15:
            warn_list.append(
                f"Raw-coordinate residual spread varies strongly with meteorology (rho_lb_raw={rho_r:.2f} vs rho_lb_log={rho_l:.2f}); recommend log_transform=True / paired='log_ratio'."
                if (np.isfinite(rho_l) and rho_l < 0.6 * rho_r)
                else f"Non-separable meteorology-emission interaction detected in both raw and log coordinates (rho_lb_raw={rho_r:.2f}); recommend normalise_ox_invariant or paired_mode='rank'."
            )
        if (
            np.isfinite(fr := float(cf_diag.get("floor_saturation_rate", float("nan"))))
            and fr > 0.10
        ):
            warn_list.append(
                f"Lower-boundary saturation rate is {100 * fr:.1f}% (> 10%); disturbance separability weakens near the floor."
            )
        if (
            np.isfinite(cr := float(cf_diag.get("ceiling_saturation_rate", float("nan"))))
            and cr > 0.10
        ):
            warn_list.append(
                f"Upper-boundary saturation rate is {100 * cr:.1f}% (> 10%); ceiling clipping weakens disturbance separability."
            )
    if med_diag is not None and med_diag.get("over_adjustment_risk") in ("high", "moderate"):
        warn_list.append(
            f"Trap 1 thermal-mediation risk is {med_diag['over_adjustment_risk']} (heating kink p={float(med_diag['heating_kink_p_value']):.3g}, base={float(med_diag['heating_base_c']):.1f} C): full temperature resampling may over-adjust T -> E -> Y emissions; consider normalise_path_conditional()."
        )
    if eiv_diag is not None and eiv_diag.get("severity") in ("high", "moderate"):
        warn_list.append(
            f"Trap 3 night/day discrepancy severity is {eiv_diag['severity']} (night R²={100 * float(eiv_diag['night_proxy_leakage_r2']):.1f}% vs day R²={100 * float(eiv_diag['day_proxy_leakage_r2']):.1f}%): consider add_met_physics_features(include_stability=True), fuse_latent_blh(), calibrate_met_errors(), or simex_deweather()."
        )

    feedback_diag = None
    if audit_feedback is not False:
        # Retain the projection design when diagnosing an IV output. Metadata
        # alone cannot establish that the selected series was corrected.
        iv = df_norm.attrs.get("normet_exogenous_iv")
        if iv is not None and schema is None:
            schema = CausalMetSchema.from_dict(iv["schema"])
        roles = schema or CausalMetSchema.infer_from_columns(
            c
            for c in met_idx
            if isinstance(c, str)
            and c
            and c == c.strip()
            and c not in (observed_col, normalised_col)
        )
        if (
            audit_feedback
            or schema is not None
            or (roles.exogenous_synoptic and roles.feedback_prone)
        ):
            # Use the full aligned weather history independently of missing
            # concentrations and of the primary normalisation's warm-up.
            try:
                raw = met_idx.loc[common].copy()
                raw[observed_col] = norm_idx.loc[common, observed_col]
                design = {}
                if iv is not None and iv["schema"] == roles.to_dict():
                    design = {"n_splits": iv["n_splits"], "embargo": iv["embargo"]}
                audit = audit_aerosol_feedback(raw, observed_col, schema=roles, **design)
            except (NormetError, ValueError, TypeError, np.linalg.LinAlgError) as exc:
                audit_status.update(feedback="unavailable", feedback_reason=str(exc))
                warn_list.append(f"Trap 3 feedback audit unavailable. {exc}")
            else:
                feedback_diag = audit.to_dict()
                if (
                    design
                    and not audit.weak_iv_warning
                    and audit.exclusion_status != "rejected"
                    and normalised_col == "normalised"
                    and {"standard", "delta_feedback"} <= set(norm_al)
                    and np.array_equal(norm_al["delta_feedback"], y_norm - norm_al["standard"])
                ):
                    scale = np.abs(y_obs).sum()
                    feedback_diag.update(
                        point_identified=True,
                        feedback_share=float(norm_al["delta_feedback"].abs().sum() / scale)
                        if scale
                        else None,
                    )
                audit_status["feedback"] = "completed"
                if audit.weak_iv_warning:
                    warn_list.append(
                        "Trap 3 weak instruments. Report partial identification bounds."
                    )
                if audit.exclusion_status == "rejected":
                    warn_list.append(
                        "Trap 3 overidentification test rejected instrument exclusion restriction. "
                        "Synoptic instruments may directly affect concentration; report partial_identification_bounds()."
                    )
                if audit.collider_severity in ("moderate", "high"):
                    warn_list.append(
                        f"Trap 3 collider risk is {audit.collider_severity}. Check the feedback assumptions."
                    )

    return NormalisationDiagnostics(
        mrf_linear=float(mrf_lin),
        mrf_nonlinear=mrf_nl,
        r2_met_observed_linear=float(r2_obs_lin),
        r2_met_normalised_linear=float(r2_norm_lin),
        r2_met_observed_nonlinear=r2_obs_nl,
        r2_met_normalised_nonlinear=r2_norm_nl,
        variable_correlations=corr_df,
        overcorrection_flags=over_flags,
        support_fraction=float(sup["support_fraction"]),
        support_per_col=dict(sup["per_col"]),
        extrapolation_rate=float(sup["extrapolation_rate"]),
        pool_support_fraction=float(sup_pool["support_fraction"]) if sup_pool is not None else None,
        pool_support_per_col=dict(sup_pool["per_col"]) if sup_pool is not None else None,
        pool_extrapolation_rate=float(sup_pool["extrapolation_rate"])
        if sup_pool is not None
        else None,
        train_support=train_sup_diag,
        mc_se_summary=mc_se_summary,
        residual_diagnostics=residual_diag,
        counterfactual_diagnostics=cf_diag,
        thermal_mediation=med_diag,
        diurnal_eiv=eiv_diag,
        aerosol_feedback=feedback_diag,
        audit_status=audit_status,
        warnings=warn_list,
    )
