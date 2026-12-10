# src/normet/analysis/eiv.py
"""Errors-in-Variables (EIV) calibration, SIMEX debiasing, and nocturnal BLH audits.

Reanalysis boundary-layer height (e.g. ERA5 ``blh``) suffers severe,
state-dependent measurement error during nocturnal stable boundary layers (SBL)
and winter inversions (:math:`M_{\\text{obs}} = M_{\\text{true}} + \\eta`).
Plugging :math:`M_{\\text{obs}}` directly into meteorological normalisation
induces classical attenuation bias—underestimating the meteorological
contribution and leaking interannual stagnation variability into the
deweathered emission trend.

This module implements three complementary first-principles remedies:

- :func:`calibrate_met_errors`: external-validation **Regression Calibration**
  using sparse reference observations (radiosonde, ceilometer, lidar, or tower
  BLH) to estimate :math:`\\hat{M}^* = \\mathbb{E}[M^* \\mid M_{\\text{obs}}, \\mathbf{W}]`,
  converting classical error into zero-attenuation Berkson error while reporting
  daytime vs. nocturnal reliability ratios :math:`\\hat{\\lambda}`.
- :func:`simex_deweather`: model-agnostic **Simulation–Extrapolation (SIMEX)**
  (Cook & Stefanski, 1994) supporting additive or multiplicative (log-space)
  errors, diurnal state-dependent noise variance, and automatic error-variance
  estimation from multi-reanalysis ensemble spread (e.g. ERA5 vs. MERRA-2).
- :func:`audit_diurnal_eiv`: zero-external-data **Diurnal Well-Mixed Layer
  Consistency Audit** comparing afternoon convective-boundary-layer anchor
  trends (13:00–16:00 LT, where reanalysis BLH is most accurate) against
  nocturnal SBL trends and measuring daytime vs. nocturnal residual leakage
  onto independent stability proxies.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError
from ..core.hac import newey_west_se_slope
from ..utils._config import DEFAULT_SEED
from ..utils.featureeng import add_met_physics_features
from .mediation import _ensure_dated_frame, _oof_linear_r2, _safe_theil_sen_per_year
from .normalise import _is_time_feature, dml_normalise, normalise

__all__ = [
    "MetCalibrationResult",
    "SimexResult",
    "DiurnalEIVAudit",
    "LatentBLHResult",
    "calibrate_met_errors",
    "simex_deweather",
    "audit_diurnal_eiv",
    "fuse_latent_blh",
]


# ---------------------------------------------------------------------------
# 1. External-validation Regression Calibration (Classical -> Berkson error)
# ---------------------------------------------------------------------------


@dataclass
class MetCalibrationResult:
    """Output of :func:`calibrate_met_errors`.

    Holds the calibrated DataFrame (with ``output_col`` appended) and
    out-of-fold validation diagnostics stratified into daytime convective vs.
    nocturnal stable regimes.
    """

    df: pd.DataFrame
    met_col: str
    reference_col: str
    output_col: str
    conditioning_cols: list[str]
    model_type: str
    log_positive: bool
    n_validation: int
    reliability_overall: float
    reliability_day: float
    reliability_night: float
    bias_before: float
    bias_after: float
    rmse_before: float
    rmse_after: float
    corr_before: float
    corr_after: float
    day_rmse_before: float
    day_rmse_after: float
    night_rmse_before: float
    night_rmse_after: float
    night_bias_before: float
    night_bias_after: float
    smearing_factor: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable calibration summary."""
        return {
            "met_col": self.met_col,
            "reference_col": self.reference_col,
            "output_col": self.output_col,
            "conditioning_cols": list(self.conditioning_cols),
            "model_type": self.model_type,
            "log_positive": bool(self.log_positive),
            "n_validation": int(self.n_validation),
            "reliability_overall": float(self.reliability_overall),
            "reliability_day": float(self.reliability_day),
            "reliability_night": float(self.reliability_night),
            "bias_before": float(self.bias_before),
            "bias_after": float(self.bias_after),
            "rmse_before": float(self.rmse_before),
            "rmse_after": float(self.rmse_after),
            "corr_before": float(self.corr_before),
            "corr_after": float(self.corr_after),
            "day_rmse_before": float(self.day_rmse_before),
            "day_rmse_after": float(self.day_rmse_after),
            "night_rmse_before": float(self.night_rmse_before),
            "night_rmse_after": float(self.night_rmse_after),
            "night_bias_before": float(self.night_bias_before),
            "night_bias_after": float(self.night_bias_after),
            "smearing_factor": float(self.smearing_factor),
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        """Return a human-readable summary of regression calibration diagnostics."""
        lines = [
            f"Meteorological Regression Calibration ({self.met_col} -> {self.output_col}, "
            f"n_val={self.n_validation}, model={self.model_type})",
            f"  Reliability ratio lambda: overall={self.reliability_overall:.3f}, "
            f"day={self.reliability_day:.3f}, night={self.reliability_night:.3f}",
            f"  Overall OOF RMSE        : {self.rmse_before:.4g} -> {self.rmse_after:.4g} "
            f"(corr {self.corr_before:.3f} -> {self.corr_after:.3f})",
            f"  Overall bias (obs-ref)  : {self.bias_before:+.4g} -> {self.bias_after:+.4g}",
            f"  Daytime OOF RMSE        : {self.day_rmse_before:.4g} -> {self.day_rmse_after:.4g}",
            f"  Nocturnal OOF RMSE      : {self.night_rmse_before:.4g} -> {self.night_rmse_after:.4g} "
            f"(bias {self.night_bias_before:+.4g} -> {self.night_bias_after:+.4g})",
        ]
        if self.warnings:
            lines.append("  Warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def _reliability_ratio(obs: np.ndarray, ref: np.ndarray) -> float:
    """Estimate classical reliability ratio ``Cov(obs, ref) / Var(obs)``."""
    ok = np.isfinite(obs) & np.isfinite(ref)
    if int(ok.sum()) < 5:
        return float("nan")
    x = obs[ok]
    y = ref[ok]
    vx = float(np.var(x))
    if vx <= 1e-12:
        return float("nan")
    cov = float(np.mean((x - np.mean(x)) * (y - np.mean(y))))
    return float(cov / vx)


def _err_stats(pred: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    """Return ``(bias, rmse, pearson_r)`` on finite pairs."""
    ok = np.isfinite(pred) & np.isfinite(ref)
    if int(ok.sum()) < 3:
        return float("nan"), float("nan"), float("nan")
    p = pred[ok]
    r = ref[ok]
    diff = p - r
    bias = float(np.mean(diff))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    sp = float(np.std(p))
    sr = float(np.std(r))
    corr = (
        float(np.mean((p - np.mean(p)) * (r - np.mean(r))) / (sp * sr))
        if (sp > 1e-12 and sr > 1e-12)
        else float("nan")
    )
    return bias, rmse, corr


def _build_calibration_features(
    df: pd.DataFrame,
    met_col: str,
    conditioning_cols: Sequence[str],
    *,
    log_positive: bool,
    floor: float,
    include_diurnal_seasonal: bool,
) -> tuple[np.ndarray, list[str]]:
    """Construct calibration design matrix ``[m_trans, m_trans^2, W, diurnal/seasonal, m*cyc]``."""
    dates = pd.DatetimeIndex(df["date"])
    m_raw = pd.to_numeric(df[met_col], errors="coerce").to_numpy(dtype=np.float64)
    m_t = np.log(np.maximum(m_raw, floor)) if log_positive else m_raw.copy()

    cols: list[np.ndarray] = [m_t, m_t * m_t]
    names: list[str] = [met_col, f"{met_col}_sq"]

    for c in conditioning_cols:
        if c == met_col or c not in df.columns:
            continue
        vals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
        cols.append(vals)
        names.append(c)

    if include_diurnal_seasonal:
        hour = dates.hour.to_numpy(dtype=np.float64)
        doy = dates.dayofyear.to_numpy(dtype=np.float64)
        h_sin = np.sin(2.0 * np.pi * hour / 24.0)
        h_cos = np.cos(2.0 * np.pi * hour / 24.0)
        d_sin = np.sin(2.0 * np.pi * doy / 365.25)
        d_cos = np.cos(2.0 * np.pi * doy / 365.25)
        # Include interactions with m_t so daytime vs nocturnal calibration slopes can differ!
        cols.extend(
            [h_sin, h_cos, d_sin, d_cos, m_t * h_sin, m_t * h_cos, m_t * d_sin, m_t * d_cos]
        )
        names.extend(
            [
                "hour_sin",
                "hour_cos",
                "doy_sin",
                "doy_cos",
                "m_x_hour_sin",
                "m_x_hour_cos",
                "m_x_doy_sin",
                "m_x_doy_cos",
            ]
        )

    return np.column_stack(cols), names


def _fit_predict_ridge_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    alphas: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 100.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Fit standardised Ridge with internal 3-fold blocked CV and return ``(pred_tr, pred_te)``."""
    n = len(y_tr)
    p = X_tr.shape[1]
    mu = np.nanmean(X_tr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    X_tr_imp = np.where(np.isfinite(X_tr), X_tr, mu[None, :])
    X_te_imp = np.where(np.isfinite(X_te), X_te, mu[None, :])
    sd = np.std(X_tr_imp, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z_tr = (X_tr_imp - mu[None, :]) / sd[None, :]
    Z_te = (X_te_imp - mu[None, :]) / sd[None, :]

    def _solve(Z: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
        Xd = np.column_stack([np.ones(len(y), dtype=np.float64), Z])
        xtx = Xd.T @ Xd
        xtx[1:, 1:] += float(alpha) * np.eye(p)
        return np.linalg.pinv(xtx) @ (Xd.T @ y)

    best_alpha = float(alphas[0])
    if n >= 15:
        k_cv = min(3, n // 5)
        edges = np.linspace(0, n, k_cv + 1, dtype=int)
        all_idx = np.arange(n)
        best_mse = float("inf")
        for a in alphas:
            preds = np.full(n, np.nan, dtype=np.float64)
            for s_i, e_i in zip(edges[:-1], edges[1:], strict=True):
                te_i = np.arange(s_i, e_i)
                tr_i = np.concatenate([all_idx[:s_i], all_idx[e_i:]])
                if tr_i.size < 3 or te_i.size == 0:
                    continue
                coef_cv = _solve(Z_tr[tr_i], y_tr[tr_i], float(a))
                preds[te_i] = np.column_stack([np.ones(te_i.size), Z_tr[te_i]]) @ coef_cv
            ok_p = np.isfinite(preds)
            if np.any(ok_p):
                mse = float(np.mean((y_tr[ok_p] - preds[ok_p]) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_alpha = float(a)

    coef = _solve(Z_tr, y_tr, best_alpha)
    pred_tr = np.column_stack([np.ones(n, dtype=np.float64), Z_tr]) @ coef
    pred_te = np.column_stack([np.ones(len(Z_te), dtype=np.float64), Z_te]) @ coef
    return pred_tr, pred_te


def calibrate_met_errors(
    df: pd.DataFrame,
    met_col: str = "blh",
    *,
    reference_col: str | None = None,
    reference_df: pd.DataFrame | None = None,
    conditioning_cols: Sequence[str] | None = None,
    log_positive: bool = True,
    floor: float = 10.0,
    include_diurnal_seasonal: bool = True,
    model_type: str = "ridge",
    output_col: str | None = None,
    replace: bool = False,
    merge_tolerance_hours: float = 1.0,
    n_cv_splits: int = 5,
    day_hours: Sequence[int] = (11, 12, 13, 14, 15, 16),
    night_hours: Sequence[int] = (22, 23, 0, 1, 2, 3, 4, 5),
    seed: int = DEFAULT_SEED,
) -> MetCalibrationResult:
    """Calibrate noisy meteorological covariates via external-validation Regression Calibration.

    Estimates the conditional expectation
    :math:`\\hat{M}_t^* = \\mathbb{E}[M^* \\mid M_t^{\\text{obs}}, \\mathbf{W}_t]`
    using a sparse external validation dataset (e.g. 00Z/12Z radiosonde
    soundings, ceilometer/lidar BLH, or meteorological tower observations).
    Substituting :math:`\\hat{M}_t^*` into downstream deweathering converts
    classical attenuation-inducing measurement error into Berkson error, which
    has zero attenuation bias in separable linear coordinates and substantially
    reduced leakage in nonlinear models.

    Parameters
    ----------
    df : pandas.DataFrame
        Full working table containing ``date`` (or DatetimeIndex) and ``met_col``.
    met_col : str, default "blh"
        Noisy reanalysis covariate column to calibrate.
    reference_col : str, optional
        Column carrying ground-truth reference measurements (in ``reference_df``
        if supplied, otherwise in ``df`` where unmeasured timestamps are ``NaN``).
    reference_df : pandas.DataFrame, optional
        Separate external validation frame containing ``date`` and
        ``reference_col``. Joined onto ``df`` via ``merge_asof`` within
        ``merge_tolerance_hours``.
    conditioning_cols : sequence of str, optional
        Auxiliary predictors :math:`\\mathbf{W}` (e.g. surface wind speed,
        temperature, nocturnal cooling rate, diurnal temperature range) that
        sharpen the conditional expectation of :math:`M^*`.
    log_positive : bool, default True
        Calibrate in log space (recommended for strictly positive BLH or wind
        speed) and apply Duan smearing on back-transformation so calibrated
        values remain positive and unbiased on the physical scale.
    floor : float, default 10.0
        Positive lower bound used before ``log`` when ``log_positive=True``.
    include_diurnal_seasonal : bool, default True
        Include cyclical hour-of-day and day-of-year harmonics and their
        interactions with ``met_col`` so nocturnal SBL and daytime CBL error
        structures are calibrated separately.
    model_type : {"ridge", "lightgbm"}, default "ridge"
        Calibration estimator. ``"ridge"`` is fast, dependency-free, and robust
        on sparse sounding subsamples; ``"lightgbm"`` captures complex nonlinear
        regimes when hundreds of validation points are available.
    output_col : str, optional
        Name of the calibrated column added to the returned DataFrame. Defaults
        to ``f"{met_col}_calibrated"`` (or ``met_col`` when ``replace=True``,
        saving the uncalibrated input to ``f"{met_col}_raw"``).
    replace : bool, default False
        If ``True``, replace ``met_col`` in place (archiving the original in
        ``f"{met_col}_raw"``) so downstream pipelines pick it up directly.
    merge_tolerance_hours : float, default 1.0
        Maximum timestamp gap (hours) when aligning ``reference_df`` onto ``df``.
    n_cv_splits : int, default 5
        Number of blocked folds for honest out-of-fold validation diagnostics.
    day_hours, night_hours : sequence of int
        Hour-of-day definitions for daytime CBL vs. nocturnal SBL diagnostics.
    seed : int, default ``DEFAULT_SEED``
        Random seed (used when ``model_type="lightgbm"``).

    Returns
    -------
    MetCalibrationResult
    """
    if model_type not in ("ridge", "lightgbm"):
        raise ConfigError(f"`model_type` must be 'ridge' or 'lightgbm', got {model_type!r}.")
    if float(floor) <= 0.0:
        raise ConfigError(f"`floor` must be positive, got {floor!r}.")

    work = _ensure_dated_frame(df)
    if met_col not in work.columns:
        raise DataError(f"Column {met_col!r} not found in DataFrame.")

    ref_col = reference_col
    if reference_df is not None:
        ref_frame = _ensure_dated_frame(reference_df)
        if ref_col is None:
            cand = [c for c in ref_frame.columns if c != "date"]
            if len(cand) != 1:
                raise ConfigError(
                    "`reference_col` is required when `reference_df` has multiple non-date columns."
                )
            ref_col = str(cand[0])
        if ref_col not in ref_frame.columns:
            raise DataError(f"Reference column {ref_col!r} not found in `reference_df`.")
        ref_clean = ref_frame[["date", ref_col]].rename(columns={ref_col: "__ref_val__"})
        ref_clean["__ref_val__"] = pd.to_numeric(ref_clean["__ref_val__"], errors="coerce")
        ref_clean = ref_clean.dropna(subset=["__ref_val__"]).sort_values("date")
        merged = pd.merge_asof(
            work,
            ref_clean,
            on="date",
            direction="nearest",
            tolerance=pd.Timedelta(hours=float(merge_tolerance_hours)),
        )
        ref_series = merged["__ref_val__"].to_numpy(dtype=np.float64)
    else:
        if ref_col is None:
            raise ConfigError("Provide `reference_col` (and optionally `reference_df`).")
        if ref_col not in work.columns:
            raise DataError(f"Reference column {ref_col!r} not found in DataFrame.")
        ref_series = pd.to_numeric(work[ref_col], errors="coerce").to_numpy(dtype=np.float64)

    cond_list = [
        str(c)
        for c in (conditioning_cols or ())
        if c in work.columns and c != met_col and c != ref_col
    ]

    m_obs = pd.to_numeric(work[met_col], errors="coerce").to_numpy(dtype=np.float64)
    X_all, _ = _build_calibration_features(
        work,
        met_col,
        cond_list,
        log_positive=log_positive,
        floor=float(floor),
        include_diurnal_seasonal=include_diurnal_seasonal,
    )

    val_mask = np.isfinite(m_obs) & np.isfinite(ref_series)
    if log_positive:
        val_mask &= (m_obs > 0.0) & (ref_series > 0.0)
    n_val = int(val_mask.sum())
    if n_val < 15:
        raise DataError(
            f"Need at least 15 matched finite validation rows for calibration, got {n_val}."
        )

    X_val = X_all[val_mask]
    y_val_phys = ref_series[val_mask]
    m_val_phys = m_obs[val_mask]
    y_val_t = np.log(np.maximum(y_val_phys, float(floor))) if log_positive else y_val_phys.copy()

    def _fit_pred(
        Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if model_type == "ridge":
            return _fit_predict_ridge_cv(Xtr, ytr, Xte)
        from ..utils._lazy import require

        lgb = require("lightgbm", hint="pip install lightgbm")
        est = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=max(5, len(ytr) // 15),
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=int(seed),
            n_jobs=1,
            verbose=-1,
        )
        est.fit(Xtr, ytr)
        return np.asarray(est.predict(Xtr), dtype=np.float64), np.asarray(
            est.predict(Xte), dtype=np.float64
        )

    # Out-of-fold blocked CV predictions on the validation subsample for honest diagnostics.
    k_splits = min(max(2, int(n_cv_splits)), max(2, n_val // 5))
    edges = np.linspace(0, n_val, k_splits + 1, dtype=int)
    oof_t = np.full(n_val, np.nan, dtype=np.float64)
    oof_phys = np.full(n_val, np.nan, dtype=np.float64)
    all_val_idx = np.arange(n_val)
    for s_i, e_i in zip(edges[:-1], edges[1:], strict=True):
        te = np.arange(s_i, e_i)
        tr = np.concatenate([all_val_idx[:s_i], all_val_idx[e_i:]])
        if tr.size < 5 or te.size == 0:
            continue
        ptr_f, pte_f = _fit_pred(X_val[tr], y_val_t[tr], X_val[te])
        oof_t[te] = pte_f
        if log_positive:
            smear_f = float(np.mean(np.exp(np.clip(y_val_t[tr] - ptr_f, -5.0, 5.0))))
            oof_phys[te] = np.maximum(float(floor), smear_f * np.exp(pte_f))
        else:
            oof_phys[te] = pte_f

    # Final fit on all validation rows to calibrate the entire working DataFrame.
    pred_val_full_t, pred_all_t = _fit_pred(X_val, y_val_t, X_all)
    if log_positive:
        res_t = y_val_t - pred_val_full_t
        smearing = float(np.mean(np.exp(np.clip(res_t, -5.0, 5.0))))
        cal_all = np.where(
            np.isfinite(m_obs), np.maximum(float(floor), smearing * np.exp(pred_all_t)), np.nan
        )
    else:
        smearing = 1.0
        cal_all = np.where(np.isfinite(m_obs), pred_all_t, np.nan)

    # Diagnostics: overall, daytime CBL, nocturnal SBL.
    hours_val = pd.DatetimeIndex(work.loc[val_mask, "date"]).hour.to_numpy()
    day_set = {int(h) % 24 for h in day_hours}
    night_set = {int(h) % 24 for h in night_hours}
    is_day = np.isin(hours_val, list(day_set))
    is_night = np.isin(hours_val, list(night_set))

    m_rel = np.log(np.maximum(m_val_phys, float(floor))) if log_positive else m_val_phys
    r_rel = y_val_t
    rel_all = _reliability_ratio(m_rel, r_rel)
    rel_day = _reliability_ratio(m_rel[is_day], r_rel[is_day])
    rel_night = _reliability_ratio(m_rel[is_night], r_rel[is_night])

    bias_b, rmse_b, corr_b = _err_stats(m_val_phys, y_val_phys)
    bias_a, rmse_a, corr_a = _err_stats(oof_phys, y_val_phys)
    _, d_rmse_b, _ = _err_stats(m_val_phys[is_day], y_val_phys[is_day])
    _, d_rmse_a, _ = _err_stats(oof_phys[is_day], y_val_phys[is_day])
    n_bias_b, n_rmse_b, _ = _err_stats(m_val_phys[is_night], y_val_phys[is_night])
    n_bias_a, n_rmse_a, _ = _err_stats(oof_phys[is_night], y_val_phys[is_night])

    out_df = work.copy()
    if replace:
        raw_backup = f"{met_col}_raw"
        if raw_backup not in out_df.columns:
            out_df[raw_backup] = out_df[met_col]
        out_col = met_col
    else:
        out_col = output_col or f"{met_col}_calibrated"
    out_df[out_col] = cal_all

    warn_list: list[str] = []
    if np.isfinite(rel_night) and rel_night < 0.65:
        warn_list.append(
            f"Low nocturnal reliability ratio (lambda_night={rel_night:.2f} < 0.65): "
            "uncalibrated nocturnal observations suffer severe EIV attenuation."
        )
    if np.isfinite(rmse_a) and np.isfinite(rmse_b) and rmse_a > rmse_b * 1.05:
        warn_list.append(
            f"Out-of-fold RMSE did not improve after calibration ({rmse_b:.4g} -> {rmse_a:.4g}); "
            "check validation alignment or add stability conditioning covariates."
        )

    return MetCalibrationResult(
        df=out_df,
        met_col=met_col,
        reference_col=str(ref_col),
        output_col=out_col,
        conditioning_cols=cond_list,
        model_type=model_type,
        log_positive=bool(log_positive),
        n_validation=n_val,
        reliability_overall=rel_all,
        reliability_day=rel_day,
        reliability_night=rel_night,
        bias_before=bias_b,
        bias_after=bias_a,
        rmse_before=rmse_b,
        rmse_after=rmse_a,
        corr_before=corr_b,
        corr_after=corr_a,
        day_rmse_before=d_rmse_b,
        day_rmse_after=d_rmse_a,
        night_rmse_before=n_rmse_b,
        night_rmse_after=n_rmse_a,
        night_bias_before=n_bias_b,
        night_bias_after=n_bias_a,
        smearing_factor=smearing,
        warnings=warn_list,
    )


# ---------------------------------------------------------------------------
# 2. Model-agnostic SIMEX (Simulation-Extrapolation) EIV debiasing
# ---------------------------------------------------------------------------


@dataclass
class SimexResult:
    """Output of :func:`simex_deweather`.

    Provides the SIMEX extrapolation curve across added noise multipliers
    ``lambda``, naive vs. SIMEX-debiased annual emission trend, pointwise
    extrapolated deweathered trajectory, and implied attenuation ratio.
    """

    df: pd.DataFrame
    curve: pd.DataFrame
    noisy_vars: list[str]
    noise_sd: dict[str, float]
    noise_mode: str
    extrapolant: str
    trend_estimator: str
    trend_naive_per_year: float
    trend_simex_per_year: float
    trend_simex_linear_per_year: float
    trend_simex_se_per_year: float
    trend_correction_per_year: float
    attenuation_ratio: float
    wrf_naive: float
    wrf_simex: float
    warnings: list[str] = field(default_factory=list)
    error_autocorr: float = 0.0
    error_tau_hours: float | None = None

    def to_normet_frame(self) -> pd.DataFrame:
        """Return a standard ``observed/normalised`` frame with SIMEX-debiased trajectory."""
        return self.df[["observed", "normalised", "naive_normalised"]].copy()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable scalar summary."""
        return {
            "noisy_vars": list(self.noisy_vars),
            "noise_sd": {k: float(v) for k, v in self.noise_sd.items()},
            "noise_mode": self.noise_mode,
            "extrapolant": self.extrapolant,
            "trend_estimator": self.trend_estimator,
            "trend_naive_per_year": float(self.trend_naive_per_year),
            "trend_simex_per_year": float(self.trend_simex_per_year),
            "trend_simex_linear_per_year": float(self.trend_simex_linear_per_year),
            "trend_simex_se_per_year": float(self.trend_simex_se_per_year),
            "trend_correction_per_year": float(self.trend_correction_per_year),
            "attenuation_ratio": float(self.attenuation_ratio),
            "wrf_naive": float(self.wrf_naive),
            "wrf_simex": float(self.wrf_simex),
            "error_autocorr": float(self.error_autocorr),
            "error_tau_hours": None
            if self.error_tau_hours is None
            else float(self.error_tau_hours),
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        """Human-readable summary of SIMEX measurement-error debiasing."""
        noise_desc = ", ".join(f"{k}={v:.4g}" for k, v in self.noise_sd.items())
        lines = [
            f"SIMEX EIV Debiasing (mode={self.noise_mode}, extrapolant={self.extrapolant}, "
            f"trend={self.trend_estimator})",
            f"  Perturbed covariates    : {noise_desc}",
            f"  Naive trend             : {self.trend_naive_per_year:+.4g} /yr",
            f"  SIMEX-debiased trend    : {self.trend_simex_per_year:+.4g} ± "
            f"{self.trend_simex_se_per_year:.4g} /yr "
            f"(linear extrapolant: {self.trend_simex_linear_per_year:+.4g} /yr)",
            f"  EIV bias correction     : {self.trend_correction_per_year:+.4g} /yr "
            f"(attenuation ratio={self.attenuation_ratio:.3f})",
            f"  Weather removal (WRF)   : naive={100.0 * self.wrf_naive:.1f}% -> "
            f"SIMEX={100.0 * self.wrf_simex:.1f}%",
        ]
        if self.warnings:
            lines.append("  Warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def _trend_slope_per_year(series: pd.Series, estimator: str) -> float:
    """Compute annual slope via Theil-Sen or OLS on a DatetimeIndex series."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 10:
        return float("nan")
    if estimator == "theil_sen":
        return _safe_theil_sen_per_year(clean)
    if estimator == "ols":
        dates = pd.DatetimeIndex(clean.index)
        t_yr = (dates - dates[0]).total_seconds().to_numpy(dtype=np.float64) / (86400.0 * 365.25)
        y = clean.to_numpy(dtype=np.float64)
        t_c = t_yr - float(np.mean(t_yr))
        denom = float(np.dot(t_c, t_c))
        if denom <= 1e-12:
            return float("nan")
        return float(np.dot(t_c, y - float(np.mean(y))) / denom)
    raise ConfigError(f"`trend_estimator` must be 'theil_sen' or 'ols', got {estimator!r}.")


def _poly_extrapolate_weights(lambdas: np.ndarray, degree: int) -> np.ndarray:
    """Linear combination weights ``w`` such that ``w @ y`` evaluates poly fit at ``lambda = -1``."""
    X = np.vstack([lambdas**d for d in range(degree + 1)]).T  # (m, d+1)
    x_target = np.array([(-1.0) ** d for d in range(degree + 1)], dtype=np.float64)
    # w^T = x_target^T (X^T X)^-1 X^T
    return x_target @ np.linalg.pinv(X)


def _rational_extrapolate(
    lambdas: np.ndarray,
    values: np.ndarray,
    ses: np.ndarray,
) -> tuple[float, float, bool]:
    """Cook & Stefanski (1994) nonlinear rational extrapolant ``g(lam) = a + b / (c + lam)``.

    Exact for classical additive/log-EIV attenuation where the signal-to-noise
    ratio yields a hyperbolic curve in ``lambda``. Falls back to quadratic
    extrapolation when the curve is flat or non-monotone.

    Returns ``(theta_hat, se_hat, used_rational)``.
    """
    from scipy.optimize import least_squares

    w_q = _poly_extrapolate_weights(lambdas, min(2, len(lambdas) - 1))
    q_val = float(w_q @ values)
    q_se = float(np.sqrt(np.sum((w_q * ses) ** 2)))

    if len(lambdas) < 4 or not np.all(np.isfinite(values)):
        return q_val, q_se, False

    y0 = float(values[0])
    y_end = float(values[-1])
    span = y_end - y0
    if abs(span) <= 1e-12:
        return q_val, q_se, False

    # Parameterise g(lam) = a + b / (c + lam) with c > 1.05 so the pole stays safely below -1.
    # Starting guess from the exact asymptote heuristic: c0 = 2.0, a0 = y_end + span, b0 = -2*span.
    p0 = np.array([y_end + 0.5 * span, -1.5 * span, 2.0], dtype=np.float64)
    lo = np.array([-np.inf, -np.inf, 1.05], dtype=np.float64)
    hi = np.array([np.inf, np.inf, 50.0], dtype=np.float64)

    def _res(params: np.ndarray) -> np.ndarray:
        a, b, c = float(params[0]), float(params[1]), float(params[2])
        return (a + b / (c + lambdas)) - values

    try:
        opt = least_squares(_res, p0, bounds=(lo, hi), max_nfev=400)
    except Exception:
        return q_val, q_se, False

    if not opt.success:
        return q_val, q_se, False

    a_hat, b_hat, c_hat = float(opt.x[0]), float(opt.x[1]), float(opt.x[2])
    rss_rat = float(np.sum(opt.fun**2))
    # Compare against quadratic fit RSS; only adopt rational if it fits at least as well
    # and does not diverge wildly from the quadratic direction.
    X_q = np.vstack([lambdas**d for d in range(3)]).T
    coef_q = np.linalg.pinv(X_q) @ values
    rss_q = float(np.sum((X_q @ coef_q - values) ** 2))
    if rss_rat > max(rss_q * 1.5, 1e-12) and rss_q > 0.0:
        return q_val, q_se, False

    theta_rat = a_hat + b_hat / (c_hat - 1.0)
    # Guard against wild pole explosion when c_hat hugs the lower bound 1.05.
    if not np.isfinite(theta_rat) or abs(theta_rat - y0) > 6.0 * max(abs(q_val - y0), abs(span)):
        return q_val, q_se, False

    # First-order delta-method SE propagation from simulation SEs at each lambda.
    J = opt.jac  # (m, 3)
    grad_target = np.array(
        [1.0, 1.0 / (c_hat - 1.0), -b_hat / ((c_hat - 1.0) ** 2)], dtype=np.float64
    )
    jtj = J.T @ J
    cov_p = np.linalg.pinv(jtj) @ (J.T @ np.diag(ses**2) @ J) @ np.linalg.pinv(jtj)
    se_rat = float(np.sqrt(max(0.0, float(grad_target @ cov_p @ grad_target))))
    return float(theta_rat), se_rat, True


def _estimate_ensemble_noise_sd(
    df: pd.DataFrame,
    cols: Sequence[str],
    *,
    noise_mode: str,
    floor: float = 10.0,
) -> float:
    """Estimate single-product measurement error SD from multi-reanalysis ensemble spread."""
    use = [c for c in cols if c in df.columns]
    if len(use) < 2:
        raise ConfigError("`reanalysis_cols` needs at least 2 replicate columns to estimate noise.")
    mat = df[use].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    ok = np.all(np.isfinite(mat), axis=1)
    if noise_mode == "multiplicative":
        ok &= np.all(mat > 0.0, axis=1)
        mat_use = np.log(np.maximum(mat[ok], floor))
    else:
        mat_use = mat[ok]
    if len(mat_use) < 10:
        raise DataError(
            "Need at least 10 complete rows across `reanalysis_cols` to estimate noise."
        )
    # Under M_k = M* + eta_k with iid eta_k, Var_across_k(M_k) has expectation sigma_eta^2.
    per_row_var = np.var(mat_use, axis=1, ddof=1)
    return float(np.sqrt(max(0.0, float(np.mean(per_row_var)))))


def _generate_unit_ar1_noise(
    rng: np.random.Generator,
    n: int,
    dt_hours: np.ndarray | None,
    *,
    error_autocorr: float = 0.0,
    error_tau_hours: float | None = None,
) -> np.ndarray:
    """Draw unit-variance stationary Gaussian noise with optional AR(1)/OU persistence.

    When ``error_tau_hours is None`` and ``error_autocorr == 0.0``, returns
    standard i.i.d. ``N(0, 1)`` draws (bit-identical to white-noise SIMEX).
    Otherwise enforces ``u_i = phi_i * u_{i-1} + sqrt(1 - phi_i^2) * z_i``,
    preserving exact unit marginal variance ``Var(u_i) = 1`` at every step
    while replicating multi-hour synoptic measurement-error persistence.
    """
    z = rng.standard_normal(n)
    if n <= 1 or (error_tau_hours is None and error_autocorr <= 0.0):
        return z

    if error_tau_hours is not None:
        tau = float(error_tau_hours)
        if dt_hours is not None and len(dt_hours) == n:
            dt_pos = np.where(np.isfinite(dt_hours) & (dt_hours > 0.0), dt_hours, np.inf)
            phi = np.where(dt_pos <= 10.0 * tau, np.exp(-dt_pos / tau), 0.0)
        else:
            phi = np.full(n, float(np.exp(-1.0 / tau)), dtype=np.float64)
        phi = np.clip(phi, 0.0, 0.995)
    else:
        rho = float(np.clip(error_autocorr, 0.0, 0.995))
        if dt_hours is not None and len(dt_hours) == n:
            fin_dt = dt_hours[np.isfinite(dt_hours) & (dt_hours > 0.0)]
            med_dt = float(np.median(fin_dt)) if fin_dt.size > 0 else 1.0
            ratio = np.where(
                np.isfinite(dt_hours) & (dt_hours > 0.0), dt_hours / max(med_dt, 1e-6), np.inf
            )
            phi = np.where(np.isfinite(ratio), np.power(rho, ratio), 0.0)
            phi = np.clip(phi, 0.0, 0.995)
        else:
            phi = np.full(n, rho, dtype=np.float64)

    scale = np.sqrt(np.maximum(0.0, 1.0 - phi * phi))
    u = np.empty(n, dtype=np.float64)
    u[0] = z[0]
    for i in range(1, n):
        u[i] = phi[i] * u[i - 1] + scale[i] * z[i]
    return u


def simex_deweather(
    df: pd.DataFrame,
    target: str = "value",
    *,
    covariates: Sequence[str],
    noise_sd: Mapping[str, float] | None = None,
    reanalysis_cols: Mapping[str, Sequence[str]] | None = None,
    noise_mode: str = "multiplicative",
    diurnal_night_multiplier: float = 1.0,
    night_hours: Sequence[int] = (22, 23, 0, 1, 2, 3, 4, 5),
    error_autocorr: float = 0.0,
    error_tau_hours: float | None = None,
    lambdas: Sequence[float] = (0.0, 0.5, 1.0, 1.5, 2.0),
    n_sim: int = 8,
    extrapolant: str = "quadratic",
    trend_estimator: str = "theil_sen",
    method: str = "world_model",
    backend: str = "lightgbm",
    model_config: dict[str, Any] | None = None,
    n_samples: int = 100,
    log_transform: bool = False,
    paired: bool | str = False,
    deweather_fn: Callable[[pd.DataFrame], pd.Series | pd.DataFrame] | None = None,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
) -> SimexResult:
    """Model-agnostic SIMEX (Simulation–Extrapolation) EIV debiasing for deweathering.

    Measurement error in reanalysis covariates (especially nocturnal ERA5 BLH)
    attenuates meteorological adjustments and leaks meteorological variability
    into the deweathered emission trend. SIMEX adds calibrated extra noise of
    variance :math:`\\zeta \\sigma_\\eta^2` for :math:`\\zeta \\in \\text{lambdas}`,
    re-runs the exact deweathering estimator across antithetic Monte Carlo
    replicates, and extrapolates back to the zero-error limit
    :math:`\\zeta = -1`.

    Parameters
    ----------
    df : pandas.DataFrame
        Input frame containing ``date`` (or DatetimeIndex), ``target``, and
        ``covariates``.
    target : str, default "value"
        Pollutant concentration column.
    covariates : sequence of str
        Meteorological (and optional time) covariates fed to the deweatherer.
    noise_sd : mapping of {str: float}, optional
        Known measurement-error standard deviation per noisy covariate. When
        ``noise_mode="multiplicative"``, these are log-scale SDs (e.g.
        ``{"blh": 0.35}`` for ~35 % relative BLH error); when
        ``noise_mode="additive"``, they are in the covariate's native units.
    reanalysis_cols : mapping of {str: sequence of str}, optional
        Optional multi-reanalysis replicate columns per noisy covariate (e.g.
        ``{"blh": ["blh_era5", "blh_merra2"]}``) used to estimate ``noise_sd``
        empirically when ``noise_sd`` is omitted for that variable.
    noise_mode : {"multiplicative", "additive"}, default "multiplicative"
        Error model: ``"multiplicative"`` perturbs strictly positive covariates
        as :math:`M \\exp(\\sqrt{\\zeta}\\sigma \\varepsilon)` (preserving
        positivity for BLH/wind); ``"additive"`` perturbs as
        :math:`M + \\sqrt{\\zeta}\\sigma \\varepsilon`.
    diurnal_night_multiplier : float, default 1.0
        Optional ratio of nocturnal SBL error SD to daytime CBL error SD (e.g.
        ``2.0`` applies larger perturbations during ``night_hours`` while
        keeping the RMS error SD across the record equal to ``noise_sd``).
    night_hours : sequence of int, default (22, 23, 0, 1, 2, 3, 4, 5)
        Hours treated as nocturnal when ``diurnal_night_multiplier != 1.0``.
    lambdas : sequence of float, default (0.0, 0.5, 1.0, 1.5, 2.0)
        SIMEX variance-inflation grid. Must include ``0.0`` and at least two
        positive values.
    n_sim : int, default 8
        Antithetic simulation replicates per positive ``lambda`` (rounded up to
        an even number for variance reduction).
    extrapolant : {"quadratic", "rational", "linear"}, default "quadratic"
        Curve used to extrapolate back to :math:`\\zeta = -1`. ``"quadratic"`` is
        the conservative default; ``"rational"`` fits Cook & Stefanski's (1994)
        exact hyperbolic classical-EIV curve :math:`a + b / (c + \\zeta)` with
        automatic fallback to quadratic when curvature is weak.
    trend_estimator : {"theil_sen", "ols"}, default "theil_sen"
        Annual trend slope estimator tracked along the SIMEX curve.
    method : {"world_model", "standard", "dml"}, default "world_model"
        Built-in deweathering engine used when ``deweather_fn is None``.
        ``"world_model"`` uses :class:`~normet.world_model.SeparableWorldModel`
        on its fast deterministic track (millisecond-scale per replicate).
    backend : str, default "lightgbm"
        ML backend when ``method`` is ``"standard"`` or ``"dml"``.
    model_config : dict, optional
        Optional configuration dictionary forwarded to the chosen engine.
    n_samples : int, default 100
        Resampling draws per replicate when ``method`` is ``"standard"`` or
        ``"dml"``.
    log_transform : bool, default False
        Passed to ``"standard"`` / ``"dml"``.
    paired : bool or str, default False
        Paired residual reuse mode.
    deweather_fn : callable, optional
        Custom deweathering function ``fn(df_perturbed) -> pd.Series`` indexed
        by ``date`` (or aligned to ``df_perturbed``). Overrides ``method``.
    seed : int, default ``DEFAULT_SEED``
        Random seed.
    n_cores : int, optional
        Worker count for ``"standard"`` / ``"dml"``.

    Returns
    -------
    SimexResult
    """
    if noise_mode not in ("multiplicative", "additive"):
        raise ConfigError(
            f"`noise_mode` must be 'multiplicative' or 'additive', got {noise_mode!r}."
        )
    if extrapolant not in ("quadratic", "rational", "linear"):
        raise ConfigError(
            f"`extrapolant` must be 'quadratic', 'rational', or 'linear', got {extrapolant!r}."
        )
    if trend_estimator not in ("theil_sen", "ols"):
        raise ConfigError(
            f"`trend_estimator` must be 'theil_sen' or 'ols', got {trend_estimator!r}."
        )
    if method not in ("world_model", "standard", "dml"):
        raise ConfigError(f"`method` must be 'world_model', 'standard', or 'dml', got {method!r}.")
    if float(diurnal_night_multiplier) <= 0.0:
        raise ConfigError("`diurnal_night_multiplier` must be positive.")
    if not (0.0 <= float(error_autocorr) < 1.0):
        raise ConfigError(f"`error_autocorr` must lie in [0.0, 1.0), got {error_autocorr!r}.")
    if error_tau_hours is not None and float(error_tau_hours) <= 0.0:
        raise ConfigError(f"`error_tau_hours` must be positive, got {error_tau_hours!r}.")

    work = _ensure_dated_frame(df)
    if target not in work.columns:
        raise DataError(f"Target column {target!r} not found.")
    cov_list = list(dict.fromkeys(str(c) for c in covariates))
    missing_cov = [c for c in cov_list if c not in work.columns and not _is_time_feature(c)]
    if missing_cov:
        raise DataError(f"Missing covariate columns: {missing_cov}.")

    resolved_sd: dict[str, float] = {}
    if noise_sd:
        for k, v in noise_sd.items():
            if k not in work.columns:
                raise DataError(f"Noisy covariate {k!r} not found in DataFrame.")
            if float(v) < 0.0:
                raise ConfigError(f"`noise_sd[{k!r}]` must be non-negative, got {v!r}.")
            if float(v) > 0.0:
                resolved_sd[str(k)] = float(v)

    if reanalysis_cols:
        for var, rep_cols in reanalysis_cols.items():
            if var not in work.columns:
                raise DataError(f"Target noisy column {var!r} not found in DataFrame.")
            if var not in resolved_sd:
                est_sd = _estimate_ensemble_noise_sd(work, rep_cols, noise_mode=noise_mode)
                if est_sd > 0.0:
                    resolved_sd[str(var)] = est_sd

    if not resolved_sd:
        raise ConfigError(
            "Provide positive `noise_sd` or `reanalysis_cols` for at least one covariate."
        )

    lam_arr = np.array(sorted({float(x) for x in lambdas}), dtype=np.float64)
    if lam_arr.size < 3 or lam_arr[0] != 0.0 or np.any(lam_arr < 0.0):
        raise ConfigError(
            "`lambdas` must include 0.0 and at least two positive values (e.g. (0.0, 0.5, 1.0, 1.5, 2.0))."
        )
    deg = 2 if (extrapolant == "quadratic" and lam_arr.size >= 4) else 1
    n_pairs = max(1, (int(n_sim) + 1) // 2)
    n_sim_eff = 2 * n_pairs

    dates = pd.DatetimeIndex(work["date"], name="date")
    y_obs = pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=np.float64)
    met_only = [c for c in cov_list if not _is_time_feature(c) and c in work.columns]
    X_met_obs = (
        work[met_only].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if met_only
        else np.empty((len(work), 0), dtype=np.float64)
    )
    ok_met = (
        np.all(np.isfinite(X_met_obs), axis=1) & np.isfinite(y_obs)
        if met_only
        else np.zeros(len(work), dtype=bool)
    )
    r2_obs = (
        _oof_linear_r2(X_met_obs[ok_met], y_obs[ok_met])
        if int(ok_met.sum()) >= 20
        else float("nan")
    )

    # Diurnal state-dependent multiplier normalised so mean(mult^2) == 1.0.
    hours = dates.hour.to_numpy()
    night_set = {int(h) % 24 for h in night_hours}
    is_night = np.isin(hours, list(night_set))
    raw_mult = np.where(is_night, float(diurnal_night_multiplier), 1.0)
    rms_mult = float(np.sqrt(np.mean(raw_mult * raw_mult)))
    diurnal_scale = raw_mult / max(rms_mult, 1e-12)

    def _run_one(df_in: pd.DataFrame, rep_seed: int) -> np.ndarray:
        if deweather_fn is not None:
            s = deweather_fn(df_in)
            if isinstance(s, pd.DataFrame):
                col = "normalised" if "normalised" in s.columns else str(s.columns[0])
                s = s[col]
            if isinstance(s.index, pd.DatetimeIndex):
                aligned = pd.to_numeric(s, errors="coerce").reindex(dates)
                return aligned.to_numpy(dtype=np.float64)
            return pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)

        if method == "world_model":
            from ..world_model.latent_wm import WorldModelConfig, fit_world_model

            wm_kw = dict(model_config or {})
            wm_kw.setdefault("seed", int(rep_seed))
            wm_kw.setdefault("ar_persistence", False)
            wm = fit_world_model(df_in, [target], met_only, config=WorldModelConfig(**wm_kw))
            wm_res = wm.normalise(df_in, paired=bool(paired), method="auto")
            frame = wm_res.to_normet_frame(target).reindex(dates)
            return pd.to_numeric(frame["normalised"], errors="coerce").to_numpy(dtype=np.float64)

        if method == "dml":
            dml_res = dml_normalise(
                df_in,
                target=target,
                covariates=cov_list,
                variables_resample=met_only,
                backend=backend,
                model_config=model_config,
                paired=paired if paired else False,
                n_samples=n_samples,
                log_transform=log_transform,
                method="auto",
                seed=rep_seed,
                n_cores=n_cores,
            ).normalised.reindex(dates)
            col = "paired" if (paired and "paired" in dml_res.columns) else "normalised"
            return pd.to_numeric(dml_res[col], errors="coerce").to_numpy(dtype=np.float64)

        # method == "standard"
        from ..model.train import build_model
        from ..utils.prepare import add_date_variables, process_date

        work_std = df_in.copy()
        need_t = [
            c for c in ("date_unix", "day_julian", "weekday", "hour") if c not in work_std.columns
        ]
        if need_t:
            work_std = add_date_variables(work_std)
        full_covs = list(
            dict.fromkeys(
                [c for c in ("date_unix", "day_julian", "weekday", "hour") if c in work_std.columns]
                + cov_list
            )
        )
        _, mod = build_model(
            work_std,
            target=target,
            backend=backend,
            covariates=full_covs,
            model_config=model_config,
            seed=rep_seed,
            n_cores=n_cores,
            log_transform=log_transform,
        )
        proc = process_date(work_std)
        raw_y_std = pd.to_numeric(proc[target], errors="coerce")
        proc["value"] = np.log1p(np.maximum(raw_y_std, 0.0)) if log_transform else raw_y_std
        res = normalise(
            proc,
            model=mod,
            covariates=full_covs,
            variables_resample=met_only,
            n_samples=n_samples,
            log_transform=log_transform,
            paired=paired,
            method="auto",
            seed=rep_seed,
            n_cores=n_cores,
        ).reindex(dates)
        col = "paired" if (paired and "paired" in res.columns) else "normalised"
        return pd.to_numeric(res[col], errors="coerce").to_numpy(dtype=np.float64)

    def _wrf_of(y_norm: np.ndarray) -> float:
        if not np.isfinite(r2_obs) or r2_obs <= 1e-6 or not met_only:
            return float("nan")
        ok_n = ok_met & np.isfinite(y_norm)
        if int(ok_n.sum()) < 20:
            return float("nan")
        r2_n = _oof_linear_r2(X_met_obs[ok_n], y_norm[ok_n])
        return float(1.0 - r2_n / r2_obs) if np.isfinite(r2_n) else float("nan")

    rng = np.random.default_rng(int(seed))
    noisy_vars = list(resolved_sd.keys())
    base_vals = {
        v: pd.to_numeric(work[v], errors="coerce").to_numpy(dtype=np.float64) for v in noisy_vars
    }
    dt_hours = pd.Series(dates).diff().dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0
    use_ar1 = error_tau_hours is not None or float(error_autocorr) > 0.0

    mean_series_by_lam: list[np.ndarray] = []
    curve_rows: list[dict[str, float | int]] = []
    slopes_mean = np.empty(lam_arr.size, dtype=np.float64)
    slopes_se = np.zeros(lam_arr.size, dtype=np.float64)
    wrf_mean = np.empty(lam_arr.size, dtype=np.float64)

    for idx_l, lam in enumerate(lam_arr):
        if lam == 0.0:
            y_base = _run_one(work, int(seed))
            s0 = _trend_slope_per_year(pd.Series(y_base, index=dates), trend_estimator)
            w0 = _wrf_of(y_base)
            mean_series_by_lam.append(y_base)
            slopes_mean[idx_l] = s0
            slopes_se[idx_l] = 0.0
            wrf_mean[idx_l] = w0
            curve_rows.append(
                {
                    "lambda": 0.0,
                    "n_sim": 1,
                    "trend_per_year": s0,
                    "trend_se": 0.0,
                    "wrf": w0,
                }
            )
            continue

        sqrt_lam = float(np.sqrt(lam))
        rep_slopes: list[float] = []
        rep_wrfs: list[float] = []
        acc_series = np.zeros(len(work), dtype=np.float64)
        acc_count = np.zeros(len(work), dtype=np.float64)

        for p_i in range(n_pairs):
            z_draws: dict[str, np.ndarray] = {
                nv: (
                    _generate_unit_ar1_noise(
                        rng,
                        len(work),
                        dt_hours,
                        error_autocorr=float(error_autocorr),
                        error_tau_hours=error_tau_hours,
                    )
                    if use_ar1
                    else rng.standard_normal(len(work))
                )
                for nv in noisy_vars
            }
            for sign_i, sign in enumerate((1.0, -1.0)):
                df_pert = work.copy()
                for nv in noisy_vars:
                    sd_v = resolved_sd[nv] * diurnal_scale
                    step = sign * sqrt_lam * sd_v * z_draws[nv]
                    if noise_mode == "multiplicative":
                        df_pert[nv] = np.maximum(base_vals[nv], 1e-6) * np.exp(
                            np.clip(step, -4.0, 4.0)
                        )
                    else:
                        df_pert[nv] = base_vals[nv] + step
                rep_s = int(seed) + 1000 * idx_l + 2 * p_i + sign_i + 1
                y_rep = _run_one(df_pert, rep_s)
                fin_r = np.isfinite(y_rep)
                acc_series[fin_r] += y_rep[fin_r]
                acc_count[fin_r] += 1.0
                rep_slopes.append(
                    _trend_slope_per_year(pd.Series(y_rep, index=dates), trend_estimator)
                )
                rep_wrfs.append(_wrf_of(y_rep))

        y_bar = np.where(acc_count > 0, acc_series / np.maximum(acc_count, 1.0), np.nan)
        mean_series_by_lam.append(y_bar)
        sl_arr = np.asarray(rep_slopes, dtype=np.float64)
        sl_fin = sl_arr[np.isfinite(sl_arr)]
        mu_s = float(np.mean(sl_fin)) if sl_fin.size else float("nan")
        se_s = float(np.std(sl_fin, ddof=1) / np.sqrt(sl_fin.size)) if sl_fin.size >= 2 else 0.0
        wrf_arr = np.asarray(rep_wrfs, dtype=np.float64)
        wrf_fin = wrf_arr[np.isfinite(wrf_arr)]
        mu_w = float(np.mean(wrf_fin)) if wrf_fin.size else float("nan")

        slopes_mean[idx_l] = mu_s
        slopes_se[idx_l] = se_s
        wrf_mean[idx_l] = mu_w
        curve_rows.append(
            {
                "lambda": float(lam),
                "n_sim": int(n_sim_eff),
                "trend_per_year": mu_s,
                "trend_se": se_s,
                "wrf": mu_w,
            }
        )

    # Extrapolate trend, WRF, and pointwise series to lambda = -1.
    deg = 2 if (extrapolant in ("quadratic", "rational") and lam_arr.size >= 4) else 1
    w_quad = _poly_extrapolate_weights(lam_arr, deg)
    w_lin = _poly_extrapolate_weights(lam_arr, 1)

    trend_naive = float(slopes_mean[0])
    trend_lin = float(w_lin @ slopes_mean)
    used_extrap = "quadratic" if deg == 2 else "linear"
    if extrapolant == "rational":
        trend_simex, trend_se, used_rat = _rational_extrapolate(lam_arr, slopes_mean, slopes_se)
        used_extrap = "rational" if used_rat else ("quadratic" if deg == 2 else "linear")
    else:
        trend_simex = float(w_quad @ slopes_mean)
        trend_se = float(np.sqrt(np.sum((w_quad * slopes_se) ** 2)))
    trend_corr = float(trend_simex - trend_naive)

    att_ratio = (
        float(trend_naive / trend_simex)
        if (np.isfinite(trend_simex) and abs(trend_simex) > 1e-12)
        else float("nan")
    )

    wrf_naive = float(wrf_mean[0])
    wrf_ok = np.all(np.isfinite(wrf_mean))
    wrf_simex = float(np.clip(float(w_quad @ wrf_mean), -1.0, 1.0)) if wrf_ok else float("nan")

    # Pointwise extrapolation of the deweathered trajectory.
    Y_mat = np.vstack(mean_series_by_lam)  # (m_lam, n)
    y_simex = w_quad @ Y_mat
    if bool(np.all(y_obs[np.isfinite(y_obs)] >= 0.0)):
        y_simex = np.where(np.isfinite(y_simex), np.maximum(0.0, y_simex), np.nan)

    out_df = pd.DataFrame(
        {
            "observed": y_obs,
            "naive_normalised": mean_series_by_lam[0],
            "normalised": y_simex,
            "simex_correction": y_simex - mean_series_by_lam[0],
        },
        index=dates,
    )

    warn_list: list[str] = []
    if (
        np.isfinite(trend_corr)
        and np.isfinite(trend_naive)
        and abs(trend_corr) > 0.25 * max(abs(trend_naive), 1e-6)
    ):
        warn_list.append(
            f"Substantial EIV trend correction ({trend_corr:+.4g}/yr vs naive "
            f"{trend_naive:+.4g}/yr): measurement error noticeably biases the naive trend."
        )
    if (
        deg == 2
        and np.isfinite(trend_simex)
        and np.isfinite(trend_lin)
        and abs(trend_simex - trend_lin) > max(0.5 * abs(trend_corr), 2.0 * max(trend_se, 1e-6))
    ):
        warn_list.append(
            "Quadratic and linear SIMEX extrapolants diverge noticeably; verify `noise_sd` "
            "or increase `n_sim`."
        )

    return SimexResult(
        df=out_df,
        curve=pd.DataFrame(curve_rows),
        noisy_vars=noisy_vars,
        noise_sd=resolved_sd,
        noise_mode=noise_mode,
        extrapolant=used_extrap,
        trend_estimator=trend_estimator,
        trend_naive_per_year=trend_naive,
        trend_simex_per_year=trend_simex,
        trend_simex_linear_per_year=trend_lin,
        trend_simex_se_per_year=trend_se,
        trend_correction_per_year=trend_corr,
        attenuation_ratio=att_ratio,
        wrf_naive=wrf_naive,
        wrf_simex=wrf_simex,
        warnings=warn_list,
        error_autocorr=float(error_autocorr),
        error_tau_hours=None if error_tau_hours is None else float(error_tau_hours),
    )


# ---------------------------------------------------------------------------
# 3. Zero-external-data Diurnal Well-Mixed Layer EIV Leakage Audit
# ---------------------------------------------------------------------------


@dataclass
class DiurnalEIVAudit:
    """Output of :func:`audit_diurnal_eiv`.

    Diagnoses nocturnal boundary-layer EIV leakage by contrasting well-mixed
    afternoon convective-boundary-layer hours against nocturnal stable-boundary-layer
    hours, requiring no external radiosonde or lidar observations.
    """

    n_obs: int
    n_day: int
    n_night: int
    day_hours: tuple[int, ...]
    night_hours: tuple[int, ...]
    trend_full_per_year: float
    trend_day_anchor_per_year: float
    trend_night_per_year: float
    trend_night_minus_day_per_year: float
    trend_diff_se_per_year: float
    trend_diff_p_value: float
    day_proxy_leakage_r2: float
    night_proxy_leakage_r2: float
    leakage_ratio_night_over_day: float
    stagnation_divergence_spearman: float
    stagnation_divergence_p_value: float
    proxy_correlations: pd.DataFrame
    daily_divergence: pd.DataFrame
    severity: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable scalar summary."""
        return {
            "n_obs": int(self.n_obs),
            "n_day": int(self.n_day),
            "n_night": int(self.n_night),
            "day_hours": list(self.day_hours),
            "night_hours": list(self.night_hours),
            "trend_full_per_year": float(self.trend_full_per_year),
            "trend_day_anchor_per_year": float(self.trend_day_anchor_per_year),
            "trend_night_per_year": float(self.trend_night_per_year),
            "trend_night_minus_day_per_year": float(self.trend_night_minus_day_per_year),
            "trend_diff_se_per_year": float(self.trend_diff_se_per_year),
            "trend_diff_p_value": float(self.trend_diff_p_value),
            "day_proxy_leakage_r2": float(self.day_proxy_leakage_r2),
            "night_proxy_leakage_r2": float(self.night_proxy_leakage_r2),
            "leakage_ratio_night_over_day": float(self.leakage_ratio_night_over_day),
            "stagnation_divergence_spearman": float(self.stagnation_divergence_spearman),
            "stagnation_divergence_p_value": float(self.stagnation_divergence_p_value),
            "severity": self.severity,
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        """Human-readable report of the diurnal well-mixed layer EIV audit."""
        lines = [
            f"Diurnal Well-Mixed Layer EIV Audit (n={self.n_obs}, day={self.n_day}, night={self.n_night})",
            f"  Trends (Theil-Sen)      : full={self.trend_full_per_year:+.4g}/yr, "
            f"afternoon anchor={self.trend_day_anchor_per_year:+.4g}/yr, "
            f"night={self.trend_night_per_year:+.4g}/yr",
            f"  Paired night−day drift  : {self.trend_night_minus_day_per_year:+.4g} ± "
            f"{self.trend_diff_se_per_year:.4g} /yr (p={self.trend_diff_p_value:.4g})",
            f"  Stability-proxy R² leak : day={100.0 * self.day_proxy_leakage_r2:.1f}% vs. "
            f"night={100.0 * self.night_proxy_leakage_r2:.1f}% "
            f"(ratio={self.leakage_ratio_night_over_day:.2f}x)",
            f"  Stagnation–divergence r : {self.stagnation_divergence_spearman:+.3f} "
            f"(p={self.stagnation_divergence_p_value:.4g})",
            f"  EIV leakage severity    : {self.severity.upper()}",
        ]
        if self.warnings:
            lines.append("  Warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def audit_diurnal_eiv(
    df_norm: pd.DataFrame,
    df_met: pd.DataFrame | None = None,
    *,
    normalised_col: str = "normalised",
    observed_col: str = "observed",
    stability_proxy_cols: Sequence[str] | None = None,
    blh_col: str = "blh",
    ws_col: str = "ws",
    temp_col: str = "t2m",
    day_hours: Sequence[int] = (13, 14, 15, 16),
    night_hours: Sequence[int] = (22, 23, 0, 1, 2, 3, 4, 5),
) -> DiurnalEIVAudit:
    """Audit nocturnal boundary-layer EIV leakage without external soundings.

    Exploits the physical asymmetry between afternoon convective boundary layers
    (CBL, 13:00–16:00 LT—deep, well-mixed, and accurately diagnosed by ERA5) and
    nocturnal stable boundary layers (SBL—shallow inversions where ERA5 BLH
    suffers severe classical and bias errors). Tests three signatures of
    nocturnal EIV leakage:

    1. **Paired night−day trend drift**: computes daily paired differences
       :math:`\\delta_d = \\bar{Y}_{\\text{norm, night}}(d) - \\bar{Y}_{\\text{norm, day}}(d)`
       (cancelling shared emission trends) and tests whether :math:`\\delta_d`
       drifts over time using Andrews HAC standard errors.
    2. **Day vs. night residual leakage onto independent stability proxies**:
       compares out-of-fold predictability of ``normalised`` (or factual
       residuals when present) by stability proxies (wind speed, BLH, nocturnal
       cooling rate, diurnal temperature range, potential temperature gradient)
       separately in daytime vs. nighttime.
    3. **Stagnation–divergence coupling**: tests whether :math:`\\delta_d`
       correlates with daily nocturnal stagnation intensity (calm nocturnal wind
       / high diurnal temperature amplitude / low BLH).

    Parameters
    ----------
    df_norm : pandas.DataFrame
        Deweathered result containing ``normalised_col`` (and optionally
        ``observed_col`` and meteorological columns if ``df_met is None``).
    df_met : pandas.DataFrame, optional
        Meteorological table aligned by timestamp; defaults to ``df_norm``.
    normalised_col : str, default "normalised"
        Deweathered column to audit.
    observed_col : str, default "observed"
        Observed column (used for context if present).
    stability_proxy_cols : sequence of str, optional
        Explicit stability proxy columns to test for residual leakage. When
        ``None``, automatically uses available physical stability columns plus
        derived ``nocturnal_cooling_rate``, ``diurnal_temp_range``, and
        ``shear_stability_proxy``.
    blh_col, ws_col, temp_col : str
        Column names for BLH, wind speed, and temperature when deriving
        stability proxies automatically.
    day_hours : sequence of int, default (13, 14, 15, 16)
        Well-mixed afternoon convective anchor hours.
    night_hours : sequence of int, default (22, 23, 0, 1, 2, 3, 4, 5)
        Nocturnal stable boundary layer hours.

    Returns
    -------
    DiurnalEIVAudit
    """
    norm_f = _ensure_dated_frame(df_norm).set_index("date")
    if normalised_col not in norm_f.columns:
        raise DataError(f"Column {normalised_col!r} not found in `df_norm`.")

    met_f = _ensure_dated_frame(df_met if df_met is not None else df_norm).set_index("date")
    if not norm_f.index.is_unique:
        norm_f = norm_f.groupby(level=0).mean(numeric_only=True)
    if not met_f.index.is_unique:
        met_f = met_f.groupby(level=0).mean(numeric_only=True)

    common = norm_f.index.intersection(met_f.index)
    if len(common) < 48:
        raise DataError(
            f"Need at least 48 aligned hourly timestamps for diurnal EIV audit, got {len(common)}."
        )

    norm_al = norm_f.loc[common]
    met_al = met_f.loc[common].copy()

    # Auto-derive surface stability proxies if temperature is available and proxies not yet built.
    if temp_col in met_al.columns and (
        "nocturnal_cooling_rate" not in met_al.columns or "diurnal_temp_range" not in met_al.columns
    ):
        met_enriched = add_met_physics_features(
            met_al.reset_index(),
            ws_col=ws_col if ws_col in met_al.columns else None,
            wd_col=None,
            blh_col=blh_col if blh_col in met_al.columns else None,
            temp_col=temp_col,
            rh_col=None,
            dewpoint_col=None,
            ssrd_col=None,
            precip_col=None,
            include_stability=True,
        ).set_index("date")
        for c_new in ("nocturnal_cooling_rate", "diurnal_temp_range", "shear_stability_proxy"):
            if c_new in met_enriched.columns and c_new not in met_al.columns:
                met_al[c_new] = met_enriched[c_new]

    y_norm = pd.to_numeric(norm_al[normalised_col], errors="coerce").to_numpy(dtype=np.float64)
    # Use factual residual if available for sharper leakage detection, else detrended y_norm.
    if "factual" in norm_al.columns and observed_col in norm_al.columns:
        y_obs = pd.to_numeric(norm_al[observed_col], errors="coerce").to_numpy(dtype=np.float64)
        y_fact = pd.to_numeric(norm_al["factual"], errors="coerce").to_numpy(dtype=np.float64)
        leak_target = np.where(np.isfinite(y_obs) & np.isfinite(y_fact), y_obs - y_fact, y_norm)
    else:
        leak_target = y_norm.copy()

    ok_y = np.isfinite(y_norm)
    dates = pd.DatetimeIndex(common[ok_y])
    y_norm = y_norm[ok_y]
    leak_target = leak_target[ok_y]
    met_al = met_al.iloc[ok_y]

    hours = dates.hour.to_numpy()
    day_tup = tuple(sorted({int(h) % 24 for h in day_hours}))
    night_tup = tuple(sorted({int(h) % 24 for h in night_hours}))
    is_day = np.isin(hours, list(day_tup))
    is_night = np.isin(hours, list(night_tup))
    n_day = int(is_day.sum())
    n_night = int(is_night.sum())
    if n_day < 15 or n_night < 15:
        raise DataError(
            f"Need at least 15 daytime ({n_day}) and 15 nocturnal ({n_night}) observations; "
            "ensure the record has sub-daily (hourly) timestamps."
        )

    s_full = pd.Series(y_norm, index=dates)
    s_day = s_full.loc[is_day]
    s_night = s_full.loc[is_night]

    trend_full = _safe_theil_sen_per_year(s_full)
    trend_day = _safe_theil_sen_per_year(s_day)
    trend_night = _safe_theil_sen_per_year(s_night)

    # Daily paired night-day difference series (cancels common emission trend).
    day_daily = s_day.resample("D").mean()
    night_daily = s_night.resample("D").mean()
    daily_df = pd.DataFrame({"day_mean": day_daily, "night_mean": night_daily}).dropna()
    daily_df["night_minus_day"] = daily_df["night_mean"] - daily_df["day_mean"]

    from scipy import stats as sp_stats

    if len(daily_df) >= 15:
        diff_arr = daily_df["night_minus_day"].to_numpy(dtype=np.float64)
        slope_day_step, se_day_step, _ = newey_west_se_slope(diff_arr, bandwidth="andrews")
        # Convert per-step slope using actual median calendar day spacing.
        idx_ns = pd.DatetimeIndex(daily_df.index).to_numpy(dtype="datetime64[ns]").astype(np.int64)
        step_days = float(np.median(np.diff(idx_ns).astype(np.float64) / 86400e9))
        scale_yr = 365.25 / max(step_days, 1e-6)
        diff_trend_yr = float(slope_day_step * scale_yr)
        diff_se_yr = float(se_day_step * scale_yr)
        diff_p = (
            float(2.0 * sp_stats.norm.sf(abs(diff_trend_yr / diff_se_yr)))
            if (np.isfinite(diff_se_yr) and diff_se_yr > 1e-12)
            else float("nan")
        )
    else:
        diff_trend_yr = (
            float(trend_night - trend_day)
            if (np.isfinite(trend_night) and np.isfinite(trend_day))
            else float("nan")
        )
        diff_se_yr = float("nan")
        diff_p = float("nan")

    # Select stability proxy columns.
    if stability_proxy_cols is not None:
        proxy_cols = [
            str(c)
            for c in stability_proxy_cols
            if c in met_al.columns and pd.api.types.is_numeric_dtype(met_al[c])
        ]
    else:
        preferred = [
            "dtheta_dz",
            "bulk_richardson",
            "radiative_cooling_flux",
            "shear_stability_proxy",
            "nocturnal_cooling_rate",
            "diurnal_temp_range",
            ws_col,
            blh_col,
        ]
        proxy_cols = [
            c for c in preferred if c in met_al.columns and pd.api.types.is_numeric_dtype(met_al[c])
        ]

    # Day vs night out-of-fold R^2 leakage onto stability proxies.
    day_r2 = float("nan")
    night_r2 = float("nan")
    corr_rows: list[dict[str, Any]] = []
    if proxy_cols:
        Xp = met_al[proxy_cols].apply(pd.to_numeric, errors="coerce")
        Xp_mat = Xp.fillna(Xp.mean(axis=0).fillna(0.0)).to_numpy(dtype=np.float64)
        day_r2 = _oof_linear_r2(Xp_mat[is_day], leak_target[is_day])
        night_r2 = _oof_linear_r2(Xp_mat[is_night], leak_target[is_night])
        for c in proxy_cols:
            xv = Xp[c].to_numpy(dtype=np.float64)
            ok_d = is_day & np.isfinite(xv) & np.isfinite(leak_target)
            ok_n = is_night & np.isfinite(xv) & np.isfinite(leak_target)
            r_d = (
                float(sp_stats.spearmanr(xv[ok_d], leak_target[ok_d]).statistic)
                if (int(ok_d.sum()) >= 10 and float(np.std(xv[ok_d])) > 1e-12)
                else float("nan")
            )
            r_n = (
                float(sp_stats.spearmanr(xv[ok_n], leak_target[ok_n]).statistic)
                if (int(ok_n.sum()) >= 10 and float(np.std(xv[ok_n])) > 1e-12)
                else float("nan")
            )
            corr_rows.append(
                {
                    "proxy": c,
                    "spearman_day": r_d,
                    "spearman_night": r_n,
                    "abs_excess_night": (
                        abs(r_n) - abs(r_d)
                        if (np.isfinite(r_d) and np.isfinite(r_n))
                        else float("nan")
                    ),
                }
            )

    leak_ratio = (
        float(night_r2 / max(day_r2, 1e-4))
        if (np.isfinite(day_r2) and np.isfinite(night_r2))
        else float("nan")
    )

    # Daily stagnation-divergence coupling: build a composite daily nocturnal stagnation index.
    stag_components: list[pd.Series] = []
    if ws_col in met_al.columns:
        ws_n = pd.to_numeric(met_al.loc[is_night, ws_col], errors="coerce").resample("D").mean()
        sd_w = float(ws_n.std())
        if np.isfinite(sd_w) and sd_w > 1e-12:
            stag_components.append(-(ws_n - float(ws_n.mean())) / sd_w)
    if "diurnal_temp_range" in met_al.columns:
        dtr_d = pd.to_numeric(met_al["diurnal_temp_range"], errors="coerce").resample("D").max()
        sd_t = float(dtr_d.std())
        if np.isfinite(sd_t) and sd_t > 1e-12:
            stag_components.append((dtr_d - float(dtr_d.mean())) / sd_t)
    if "dtheta_dz" in met_al.columns:
        dtz_n = (
            pd.to_numeric(met_al.loc[is_night, "dtheta_dz"], errors="coerce").resample("D").mean()
        )
        sd_z = float(dtz_n.std())
        if np.isfinite(sd_z) and sd_z > 1e-12:
            stag_components.append((dtz_n - float(dtz_n.mean())) / sd_z)
    elif blh_col in met_al.columns:
        blh_n = pd.to_numeric(met_al.loc[is_night, blh_col], errors="coerce").resample("D").mean()
        sd_b = float(blh_n.std())
        if np.isfinite(sd_b) and sd_b > 1e-12:
            stag_components.append(-(blh_n - float(blh_n.mean())) / sd_b)

    stag_r = float("nan")
    stag_p = float("nan")
    if stag_components and not daily_df.empty:
        stag_idx = pd.concat(stag_components, axis=1).mean(axis=1)
        daily_df["nocturnal_stagnation_index"] = stag_idx.reindex(daily_df.index)
        pair_ok = daily_df[["night_minus_day", "nocturnal_stagnation_index"]].dropna()
        if len(pair_ok) >= 12 and float(pair_ok["nocturnal_stagnation_index"].std()) > 1e-12:
            sp_res = sp_stats.spearmanr(
                pair_ok["nocturnal_stagnation_index"].to_numpy(dtype=float),
                pair_ok["night_minus_day"].to_numpy(dtype=float),
            )
            stag_r = float(sp_res.statistic)
            stag_p = float(sp_res.pvalue)

    # Classify EIV leakage severity.
    sig_drift = bool(np.isfinite(diff_p) and diff_p < 0.05)
    sig_stag = bool(np.isfinite(stag_p) and stag_p < 0.05 and abs(stag_r) >= 0.20)
    high_night_leak = bool(
        np.isfinite(night_r2)
        and night_r2 >= 0.12
        and (not np.isfinite(day_r2) or night_r2 >= day_r2 + 0.06)
    )
    mod_night_leak = bool(
        np.isfinite(night_r2)
        and night_r2 >= 0.06
        and (not np.isfinite(day_r2) or night_r2 >= day_r2 + 0.03)
    )

    n_flags = int(sig_drift) + int(sig_stag) + int(high_night_leak)
    if n_flags >= 2 or (high_night_leak and abs(stag_r) >= 0.30 if np.isfinite(stag_r) else False):
        severity = "high"
    elif n_flags == 1 or mod_night_leak:
        severity = "moderate"
    else:
        severity = "low"

    warn_list: list[str] = []
    if sig_drift:
        warn_list.append(
            f"Significant night−day deweathered trend divergence ({diff_trend_yr:+.4g}/yr, "
            f"p={diff_p:.4g}): cross-check headline trend against afternoon well-mixed anchor "
            f"({trend_day:+.4g}/yr)."
        )
    if high_night_leak or mod_night_leak:
        warn_list.append(
            f"Elevated nocturnal stability-proxy leakage (night R²={100.0 * night_r2:.1f}% vs "
            f"day R²={100.0 * day_r2:.1f}%): reanalysis nocturnal BLH likely suffers EIV attenuation."
        )
    if sig_stag:
        warn_list.append(
            f"Daily night−day deweathered anomaly correlates with nocturnal stagnation "
            f"(Spearman r={stag_r:+.2f}, p={stag_p:.4g}): add independent stability proxies "
            "(include_stability=True), run calibrate_met_errors(), or debias with simex_deweather()."
        )

    return DiurnalEIVAudit(
        n_obs=len(y_norm),
        n_day=n_day,
        n_night=n_night,
        day_hours=day_tup,
        night_hours=night_tup,
        trend_full_per_year=trend_full,
        trend_day_anchor_per_year=trend_day,
        trend_night_per_year=trend_night,
        trend_night_minus_day_per_year=diff_trend_yr,
        trend_diff_se_per_year=diff_se_yr,
        trend_diff_p_value=diff_p,
        day_proxy_leakage_r2=day_r2,
        night_proxy_leakage_r2=night_r2,
        leakage_ratio_night_over_day=leak_ratio,
        stagnation_divergence_spearman=stag_r,
        stagnation_divergence_p_value=stag_p,
        proxy_correlations=pd.DataFrame(corr_rows),
        daily_divergence=daily_df,
        severity=severity,
        warnings=warn_list,
    )


# ---------------------------------------------------------------------------
# 4. Zero-external-sonde Latent Multi-Proxy BLH State-Space Fusion (RTS Kalman)
# ---------------------------------------------------------------------------


@dataclass
class LatentBLHResult:
    """Output of :func:`fuse_latent_blh`.

    Fuses a noisy reanalysis boundary-layer height column (e.g. ERA5 ``blh``)
    with independent physical stability proxies via cross-fitted Berkson/IV
    projection and a diurnal-precision Rauch–Tung–Striebel (RTS) Kalman
    smoother, requiring no external radiosonde or lidar observations.
    """

    df: pd.DataFrame
    blh_col: str
    output_col: str
    proxy_iv_col: str
    latent_sd_col: str
    proxy_cols: list[str]
    model_type: str
    proxy_r2_oof: float
    estimated_day_noise_sd: float
    estimated_night_noise_sd: float
    estimated_signal_sd: float
    kalman_weight_day: float
    kalman_weight_night: float
    kalman_tau_hours: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable scalar summary of latent BLH fusion."""
        return {
            "blh_col": self.blh_col,
            "output_col": self.output_col,
            "proxy_iv_col": self.proxy_iv_col,
            "latent_sd_col": self.latent_sd_col,
            "proxy_cols": list(self.proxy_cols),
            "model_type": self.model_type,
            "proxy_r2_oof": float(self.proxy_r2_oof),
            "estimated_day_noise_sd": float(self.estimated_day_noise_sd),
            "estimated_night_noise_sd": float(self.estimated_night_noise_sd),
            "estimated_signal_sd": float(self.estimated_signal_sd),
            "kalman_weight_day": float(self.kalman_weight_day),
            "kalman_weight_night": float(self.kalman_weight_night),
            "kalman_tau_hours": float(self.kalman_tau_hours),
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        """Human-readable summary of zero-sonde latent BLH EIV fusion."""
        lines = [
            f"Latent Multi-Proxy BLH Fusion ({self.blh_col} -> {self.output_col}, "
            f"model={self.model_type}, tau={self.kalman_tau_hours:.1f}h)",
            f"  Independent proxies ({len(self.proxy_cols)}): {', '.join(self.proxy_cols)}",
            f"  Proxy IV OOF R² (log)   : {100.0 * self.proxy_r2_oof:.1f}%",
            f"  Est. log-BLH noise SD   : day={self.estimated_day_noise_sd:.3f}, "
            f"night={self.estimated_night_noise_sd:.3f} (signal={self.estimated_signal_sd:.3f})",
            f"  Mean Kalman gain (re)   : day={self.kalman_weight_day:.2f} vs. "
            f"night={self.kalman_weight_night:.2f}",
        ]
        if self.warnings:
            lines.append("  Warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def _rts_kalman_smooth_1d(
    r_obs: np.ndarray,
    dt_hours: np.ndarray,
    obs_var: np.ndarray,
    *,
    signal_var: float,
    tau_hours: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1D Rauch–Tung–Striebel Kalman smoother for AR(1) BLH anomaly.

    State:  ``a_t = phi_t * a_{t-1} + xi_t``, ``Var(xi_t) = (1 - phi_t^2) * signal_var``.
    Obs:    ``r_t = a_t + eta_t``, ``Var(eta_t) = obs_var[t]``.

    Returns ``(a_smooth, p_smooth, kalman_gain)``.
    """
    n = len(r_obs)
    a_pred = np.zeros(n, dtype=np.float64)
    p_pred = np.full(n, max(signal_var, 1e-8), dtype=np.float64)
    a_filt = np.zeros(n, dtype=np.float64)
    p_filt = np.full(n, max(signal_var, 1e-8), dtype=np.float64)
    gains = np.zeros(n, dtype=np.float64)
    phis = np.zeros(n, dtype=np.float64)

    sig_v = max(float(signal_var), 1e-8)
    from ..core.rust_accel import load_rust

    rs = load_rust()
    if rs is not None and n > 0:
        if tau_hours > 0.0:
            valid_dt = np.isfinite(dt_hours) & (dt_hours > 0.0) & (dt_hours <= 24.0)
            phis = np.where(
                valid_dt, np.exp(-np.where(valid_dt, dt_hours, 0.0) / float(tau_hours)), 0.0
            )
            phis[0] = 0.0
        else:
            phis = np.zeros(n, dtype=np.float64)
        q_vars = np.maximum(0.0, (1.0 - phis * phis) * sig_v)
        q_vars[0] = sig_v
        a_sm, p_sm = rs.rts_kalman_1d(
            np.ascontiguousarray(r_obs, dtype=np.float64),
            np.ascontiguousarray(obs_var, dtype=np.float64),
            np.ascontiguousarray(phis, dtype=np.float64),
            np.ascontiguousarray(q_vars, dtype=np.float64),
            0.0,
            sig_v,
        )
        # Forward Kalman gains K_t = P_{t|t-1} / (P_{t|t-1} + R_t) for diagnostic reporting.
        a_sm_arr = np.asarray(a_sm, dtype=np.float64)
        p_sm_arr = np.asarray(p_sm, dtype=np.float64)
        gains = np.zeros(n, dtype=np.float64)
        p_prev = sig_v
        for t in range(n):
            p_p = sig_v if t == 0 else max(phis[t] * phis[t] * p_prev + q_vars[t], 1e-12)
            r_t = float(obs_var[t])
            if np.isfinite(r_obs[t]) and np.isfinite(r_t) and r_t > 0.0:
                k_t = p_p / (p_p + r_t)
                gains[t] = k_t
                p_prev = max((1.0 - k_t) * p_p, 1e-12)
            else:
                p_prev = p_p
        return a_sm_arr, p_sm_arr, gains

    for t in range(n):
        if t == 0 or tau_hours <= 0.0:
            phi_t = 0.0
            a_p = 0.0
            p_p = sig_v
        else:
            dt = float(dt_hours[t])
            if np.isfinite(dt) and 0.0 < dt <= 24.0:
                phi_t = float(np.exp(-dt / float(tau_hours)))
            else:
                phi_t = 0.0
            q_t = max(0.0, (1.0 - phi_t * phi_t) * sig_v)
            a_p = phi_t * a_filt[t - 1]
            p_p = (phi_t * phi_t) * p_filt[t - 1] + q_t

        phis[t] = phi_t
        a_pred[t] = a_p
        p_pred[t] = p_p

        if np.isfinite(r_obs[t]) and np.isfinite(obs_var[t]):
            r_v = max(float(obs_var[t]), 1e-8)
            k_t = p_p / (p_p + r_v)
            gains[t] = k_t
            a_filt[t] = a_p + k_t * (float(r_obs[t]) - a_p)
            p_filt[t] = max(1e-10, (1.0 - k_t) * p_p)
        else:
            gains[t] = 0.0
            a_filt[t] = a_p
            p_filt[t] = p_p

    # Backward RTS smoothing pass.
    a_smooth = a_filt.copy()
    p_smooth = p_filt.copy()
    for t in range(n - 2, -1, -1):
        phi_next = phis[t + 1]
        if phi_next > 0.0 and p_pred[t + 1] > 1e-12:
            j_t = (phi_next * p_filt[t]) / p_pred[t + 1]
            a_smooth[t] = a_filt[t] + j_t * (a_smooth[t + 1] - a_pred[t + 1])
            p_smooth[t] = max(1e-10, p_filt[t] + (j_t * j_t) * (p_smooth[t + 1] - p_pred[t + 1]))

    return a_smooth, p_smooth, gains


def fuse_latent_blh(
    df: pd.DataFrame,
    blh_col: str = "blh",
    *,
    proxy_cols: Sequence[str] | None = None,
    ws_col: str = "ws",
    temp_col: str = "t2m",
    floor: float = 10.0,
    model_type: str = "ridge",
    n_cv_splits: int = 5,
    kalman_tau_hours: float = 4.0,
    day_noise_fraction: float = 0.15,
    night_noise_ratio: float | None = None,
    day_hours: Sequence[int] = (13, 14, 15, 16),
    night_hours: Sequence[int] = (22, 23, 0, 1, 2, 3, 4, 5),
    output_col: str | None = None,
    replace: bool = False,
    seed: int = DEFAULT_SEED,
) -> LatentBLHResult:
    """Fuse noisy reanalysis BLH with independent stability proxies via latent RTS Kalman EIV.

    Requires **no external radiosonde or lidar observations**. Combines two
    statistically orthogonal channels for latent log-BLH :math:`x_t = \\ln H_t^*`:

    1. **Cross-fitted Instrumental-Variable / Berkson structural projection**:
       regresses :math:`y_t = \\ln H_t^{\\text{obs}} = x_t + \\eta_t` onto
       independent surface/thermodynamic stability proxies :math:`\\mathbf{P}_t`
       (never including ``blh_col`` or BLH-derived products) across blocked
       time folds so that reanalysis BLH error :math:`\\eta_t` is projected out:
       :math:`\\hat{x}_t^{\\text{phys}} = \\hat{\\mathbb{E}}[x_t \\mid \\mathbf{P}_t]`.
    2. **Diurnal-precision Rauch–Tung–Striebel (RTS) Kalman smoother**:
       decomposes the innovation :math:`r_t = y_t - \\hat{x}_t^{\\text{phys}} = a_t + \\eta_t`
       by comparing afternoon CBL variance against nocturnal SBL variance to
       infer state-dependent observation noise :math:`\\hat{R}_t`, then fuses
       the reanalysis anomaly with physical persistence (:math:`\\tau_{\\text{blh}}`).
       During accurate afternoon CBL hours the Kalman gain stays high (preserving
       ERA5 synoptic detail); during noisy nocturnal SBL hours the gain drops
       sharply, suppressing nocturnal EIV attenuation in favour of the noise-free
       Berkson stability-proxy structural state.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame containing ``date`` (or DatetimeIndex), ``blh_col``,
        and meteorological stability proxy columns.
    blh_col : str, default "blh"
        Noisy reanalysis boundary-layer height column.
    proxy_cols : sequence of str, optional
        Explicit independent stability/meteorological proxy columns (must not
        include ``blh_col`` or BLH-derived features). When ``None``, derives
        surface stability proxies automatically if ``temp_col`` is present and
        selects all available BLH-independent proxies.
    ws_col, temp_col : str
        Wind speed and surface temperature column names used for automatic
        stability-proxy derivation.
    floor : float, default 10.0
        Positive lower bound (m) applied before log transform and on decode.
    model_type : {"ridge", "lightgbm"}, default "ridge"
        Cross-fitted proxy structural model.
    n_cv_splits : int, default 5
        Number of blocked-time cross-fitting folds.
    kalman_tau_hours : float, default 4.0
        Physical AR(1) persistence timescale (hours) for the unresolved BLH
        anomaly in the RTS smoother. Set ``0.0`` for pointwise precision-weighted
        fusion without temporal smoothing.
    day_noise_fraction : float, default 0.15
        Fraction of afternoon CBL innovation variance attributed to daytime
        reanalysis observation noise (``0 < day_noise_fraction < 1``).
    night_noise_ratio : float, optional
        Optional explicit ratio ``R_night / R_day``; when ``None``, inferred
        directly from excess nocturnal innovation variance over daytime signal.
    day_hours : sequence of int, default (13, 14, 15, 16)
        Well-mixed afternoon convective anchor hours.
    night_hours : sequence of int, default (22, 23, 0, 1, 2, 3, 4, 5)
        Nocturnal stable boundary-layer hours.
    output_col : str, optional
        Name of fused BLH column (defaults to ``f"{blh_col}_latent"`` or
        ``blh_col`` when ``replace=True``).
    replace : bool, default False
        If ``True``, replaces ``blh_col`` in place (archiving raw input in
        ``f"{blh_col}_raw"``).
    seed : int, default ``DEFAULT_SEED``
        Random seed (used when ``model_type="lightgbm"``).

    Returns
    -------
    LatentBLHResult
    """
    if model_type not in ("ridge", "lightgbm"):
        raise ConfigError(f"`model_type` must be 'ridge' or 'lightgbm', got {model_type!r}.")
    if float(floor) <= 0.0:
        raise ConfigError(f"`floor` must be positive, got {floor!r}.")
    if not (0.0 < float(day_noise_fraction) < 1.0):
        raise ConfigError(
            f"`day_noise_fraction` must lie strictly in (0, 1), got {day_noise_fraction!r}."
        )
    if float(kalman_tau_hours) < 0.0:
        raise ConfigError(f"`kalman_tau_hours` must be non-negative, got {kalman_tau_hours!r}.")
    if night_noise_ratio is not None and float(night_noise_ratio) < 1.0:
        raise ConfigError(
            f"`night_noise_ratio` must be >= 1.0 when provided, got {night_noise_ratio!r}."
        )

    work = _ensure_dated_frame(df)
    if blh_col not in work.columns:
        raise DataError(f"BLH column {blh_col!r} not found in DataFrame.")

    # Auto-derive BLH-independent surface stability proxies when needed.
    blh_dependent = {blh_col, "ventilation_coef", "mechanical_mixing_scale"}
    work_feat = work.copy()
    if (
        proxy_cols is None
        and temp_col in work_feat.columns
        and (
            "nocturnal_cooling_rate" not in work_feat.columns
            or "diurnal_temp_range" not in work_feat.columns
        )
    ):
        enriched = add_met_physics_features(
            work_feat,
            ws_col=ws_col if ws_col in work_feat.columns else None,
            wd_col=None,
            blh_col=None,
            temp_col=temp_col,
            rh_col=None,
            dewpoint_col=None,
            ssrd_col=None,
            precip_col=None,
            include_stability=True,
        )
        for c_new in ("nocturnal_cooling_rate", "diurnal_temp_range", "shear_stability_proxy"):
            if c_new in enriched.columns and c_new not in work_feat.columns:
                work_feat[c_new] = enriched[c_new]

    if proxy_cols is not None:
        bad = [c for c in proxy_cols if c in blh_dependent]
        if bad:
            raise ConfigError(
                f"`proxy_cols` must be independent of `{blh_col}` to avoid EIV leakage; got {bad}."
            )
        use_proxies = [
            str(c)
            for c in proxy_cols
            if c in work_feat.columns and pd.api.types.is_numeric_dtype(work_feat[c])
        ]
    else:
        preferred = [
            "dtheta_dz",
            "bulk_richardson",
            "radiative_cooling_flux",
            "shear_stability_proxy",
            "nocturnal_cooling_rate",
            "diurnal_temp_range",
            ws_col,
            temp_col,
            "temp",
            "rh",
            "RH",
            "ssrd",
            "u_star",
        ]
        use_proxies = list(
            dict.fromkeys(
                c
                for c in preferred
                if c in work_feat.columns
                and c not in blh_dependent
                and pd.api.types.is_numeric_dtype(work_feat[c])
            )
        )

    if not use_proxies:
        raise DataError(
            "No BLH-independent numeric proxy columns found; supply `proxy_cols` or include "
            "surface meteorology (ws, t2m, dtheta_dz, etc.)."
        )

    dates = pd.DatetimeIndex(work_feat["date"])
    blh_raw = pd.to_numeric(work_feat[blh_col], errors="coerce").to_numpy(dtype=np.float64)
    ok_y = np.isfinite(blh_raw) & (blh_raw > 0.0)
    if int(ok_y.sum()) < 30:
        raise DataError(
            f"Need at least 30 positive finite `{blh_col}` observations, got {int(ok_y.sum())}."
        )
    y_log = np.where(ok_y, np.log(np.maximum(blh_raw, float(floor))), np.nan)

    # Build proxy design matrix with quadratic terms + diurnal/seasonal harmonics & interactions.
    hours = dates.hour.to_numpy(dtype=np.float64)
    doy = dates.dayofyear.to_numpy(dtype=np.float64)
    h_sin = np.sin(2.0 * np.pi * hours / 24.0)
    h_cos = np.cos(2.0 * np.pi * hours / 24.0)
    h_sin2 = np.sin(4.0 * np.pi * hours / 24.0)
    h_cos2 = np.cos(4.0 * np.pi * hours / 24.0)
    d_sin = np.sin(2.0 * np.pi * doy / 365.25)
    d_cos = np.cos(2.0 * np.pi * doy / 365.25)

    p_cols_list: list[np.ndarray] = [h_sin, h_cos, h_sin2, h_cos2, d_sin, d_cos]
    for c in use_proxies:
        v = pd.to_numeric(work_feat[c], errors="coerce").to_numpy(dtype=np.float64)
        fin = np.isfinite(v)
        mu = float(np.nanmean(v)) if np.any(fin) else 0.0
        sd = float(np.nanstd(v)) if np.any(fin) else 1.0
        sd = sd if (np.isfinite(sd) and sd > 1e-12) else 1.0
        z = np.where(fin, (v - mu) / sd, 0.0)
        p_cols_list.extend([z, z * z, z * h_sin, z * h_cos])
    X_proxy = np.column_stack(p_cols_list)

    def _fit_pred_proxy(
        Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if model_type == "ridge":
            return _fit_predict_ridge_cv(Xtr, ytr, Xte)
        from ..utils._lazy import require

        lgb = require("lightgbm", hint="pip install lightgbm")
        est = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=max(10, len(ytr) // 30),
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=int(seed),
            n_jobs=1,
            verbose=-1,
        )
        est.fit(Xtr, ytr)
        return np.asarray(est.predict(Xtr), dtype=np.float64), np.asarray(
            est.predict(Xte), dtype=np.float64
        )

    # Blocked cross-fitting on valid rows so eta_t never leaks into x_phys[t].
    valid_idx = np.flatnonzero(ok_y)
    n_valid = len(valid_idx)
    k_splits = min(max(2, int(n_cv_splits)), max(2, n_valid // 10))
    edges = np.linspace(0, n_valid, k_splits + 1, dtype=int)
    x_phys = np.full(len(work_feat), np.nan, dtype=np.float64)
    all_v = np.arange(n_valid)
    for s_i, e_i in zip(edges[:-1], edges[1:], strict=True):
        te_v = np.arange(s_i, e_i)
        tr_v = np.concatenate([all_v[:s_i], all_v[e_i:]])
        if tr_v.size < 10 or te_v.size == 0:
            continue
        _, p_te = _fit_pred_proxy(
            X_proxy[valid_idx[tr_v]], y_log[valid_idx[tr_v]], X_proxy[valid_idx[te_v]]
        )
        x_phys[valid_idx[te_v]] = p_te

    # Fill any rows where blh_col was missing using full proxy fit.
    if np.any(~np.isfinite(x_phys)):
        _, p_all = _fit_pred_proxy(X_proxy[valid_idx], y_log[valid_idx], X_proxy)
        x_phys = np.where(np.isfinite(x_phys), x_phys, p_all)

    # Proxy IV OOF R^2 in log-BLH space.
    ok_oof = ok_y & np.isfinite(x_phys)
    ss_res = float(np.sum((y_log[ok_oof] - x_phys[ok_oof]) ** 2))
    ss_tot = float(np.sum((y_log[ok_oof] - float(np.mean(y_log[ok_oof]))) ** 2))
    proxy_r2 = float(max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12)))

    # Stage 2: Diurnal variance decomposition of innovation r_t = y_log - x_phys.
    resid = y_log - x_phys
    h_int = dates.hour.to_numpy()
    day_set = {int(h) % 24 for h in day_hours}
    night_set = {int(h) % 24 for h in night_hours}
    is_day = np.isin(h_int, list(day_set))
    is_night = np.isin(h_int, list(night_set))

    r_day = resid[ok_oof & is_day]
    r_night = resid[ok_oof & is_night]
    v_all = float(np.var(resid[ok_oof]))
    v_day = float(np.var(r_day)) if r_day.size >= 10 else v_all
    v_night = float(np.var(r_night)) if r_night.size >= 10 else v_all

    f_day = float(day_noise_fraction)
    sig_var = max((1.0 - f_day) * v_day, 1e-6)
    r_var_day = max(f_day * v_day, 1e-6)
    if night_noise_ratio is not None:
        r_var_night = max(r_var_day, float(night_noise_ratio) * r_var_day)
    else:
        r_var_night = max(r_var_day, v_night - sig_var)
    r_var_trans = float(np.sqrt(r_var_day * r_var_night))

    obs_var = np.where(is_day, r_var_day, np.where(is_night, r_var_night, r_var_trans))
    dt_hours = pd.Series(dates).diff().dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0

    # Stage 3: Exact RTS Kalman smoother on the anomaly a_t = x_t - x_phys[t].
    a_smooth, p_smooth, gains = _rts_kalman_smooth_1d(
        resid, dt_hours, obs_var, signal_var=sig_var, tau_hours=float(kalman_tau_hours)
    )
    x_fused = x_phys + a_smooth
    sd_post = np.sqrt(np.maximum(p_smooth, 0.0))

    # Physical-scale MMSE reconstruction E[exp(x) | data] = exp(mu + 0.5 * var).
    blh_fused = np.maximum(float(floor), np.exp(np.clip(x_fused + 0.5 * p_smooth, -2.0, 10.0)))
    blh_proxy_iv = np.maximum(float(floor), np.exp(np.clip(x_phys, -2.0, 10.0)))

    out_df = work.copy()
    if replace:
        raw_backup = f"{blh_col}_raw"
        if raw_backup not in out_df.columns:
            out_df[raw_backup] = out_df[blh_col]
        out_col = blh_col
    else:
        out_col = output_col or f"{blh_col}_latent"
    iv_col = f"{blh_col}_proxy_iv"
    sd_col = f"{blh_col}_latent_sd"
    out_df[out_col] = blh_fused
    out_df[iv_col] = blh_proxy_iv
    out_df[sd_col] = sd_post

    k_day = (
        float(np.mean(gains[ok_oof & is_day])) if np.any(ok_oof & is_day) else float(np.mean(gains))
    )
    k_night = (
        float(np.mean(gains[ok_oof & is_night]))
        if np.any(ok_oof & is_night)
        else float(np.mean(gains))
    )

    warn_list: list[str] = []
    if proxy_r2 < 0.25:
        warn_list.append(
            f"Weak stability-proxy R² ({100.0 * proxy_r2:.1f}%): add upper-air dtheta_dz, "
            "bulk_richardson, or radiative_cooling_flux to sharpen latent BLH estimation."
        )
    if r_var_night <= r_var_day * 1.15 and night_noise_ratio is None:
        warn_list.append(
            "Nocturnal innovation variance did not markedly exceed daytime variance; "
            "pass explicit `night_noise_ratio` if nocturnal BLH EIV is known to be elevated."
        )

    return LatentBLHResult(
        df=out_df,
        blh_col=blh_col,
        output_col=out_col,
        proxy_iv_col=iv_col,
        latent_sd_col=sd_col,
        proxy_cols=use_proxies,
        model_type=model_type,
        proxy_r2_oof=proxy_r2,
        estimated_day_noise_sd=float(np.sqrt(r_var_day)),
        estimated_night_noise_sd=float(np.sqrt(r_var_night)),
        estimated_signal_sd=float(np.sqrt(sig_var)),
        kalman_weight_day=k_day,
        kalman_weight_night=k_night,
        kalman_tau_hours=float(kalman_tau_hours),
        warnings=warn_list,
    )
