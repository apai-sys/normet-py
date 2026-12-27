"""Core Errors-in-Variables (EIV) external regression calibration and diurnal leakage audits.

Second-tier simulation-extrapolation (:func:`simex_deweather`) and heuristic
state-space latent BLH fusion (:func:`fuse_latent_blh`) live in dedicated
submodules (:mod:`normet.analysis._eiv_simex` and
:mod:`normet.analysis._eiv_latent_blh`) and are re-exported here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError
from ..core.hac import ewc_lrv, low_frequency_slope, newey_west_se_slope
from ..utils._config import DEFAULT_SEED
from ._eiv_latent_blh import (  # noqa: F401
    LatentBLHResult,
    _build_proxy_design_pair,
    _rts_kalman_smooth_1d,
    fuse_latent_blh,
)
from ._eiv_shared import (  # noqa: F401
    _TEMP_FALLBACK_NAMES,
    _WS_FALLBACK_NAMES,
    _blocked_folds,
    _day_night_masks,
    _enrich_stability_proxies,
    _fit_pred_tabular,
    _fit_predict_ridge_cv,
    _resolve_col_case_insensitive,
    _write_calibrated_col,
)
from ._eiv_simex import (  # noqa: F401
    SimexResult,
    _generate_unit_ar1_noise,
    _plan_physics_refresh,
    simex_deweather,
)
from .mediation import _ensure_dated_frame, _safe_theil_sen_per_year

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
# 1. External-validation Regression Calibration
# ---------------------------------------------------------------------------


@dataclass
class MetCalibrationResult:
    """Output of :func:`calibrate_met_errors`."""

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
    validated_hours: list[int] = field(default_factory=list)
    unvalidated_hour_fraction: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        f_keys = (
            "reliability_overall",
            "reliability_day",
            "reliability_night",
            "bias_before",
            "bias_after",
            "rmse_before",
            "rmse_after",
            "corr_before",
            "corr_after",
            "day_rmse_before",
            "day_rmse_after",
            "night_rmse_before",
            "night_rmse_after",
            "night_bias_before",
            "night_bias_after",
            "smearing_factor",
            "unvalidated_hour_fraction",
        )
        return {
            "met_col": self.met_col,
            "reference_col": self.reference_col,
            "output_col": self.output_col,
            "conditioning_cols": list(self.conditioning_cols),
            "model_type": self.model_type,
            "log_positive": bool(self.log_positive),
            "n_validation": int(self.n_validation),
            "validated_hours": [int(h) for h in self.validated_hours],
            **{k: float(getattr(self, k)) for k in f_keys},
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        lines = [
            f"Meteorological Regression Calibration ({self.met_col} -> {self.output_col}, n_val={self.n_validation}, model={self.model_type})",
            f"  Reliability ratio lambda: overall={self.reliability_overall:.3f}, day={self.reliability_day:.3f}, night={self.reliability_night:.3f}",
            f"  Overall OOF RMSE        : {self.rmse_before:.4g} -> {self.rmse_after:.4g} (corr {self.corr_before:.3f} -> {self.corr_after:.3f})",
            f"  Overall bias (obs-ref)  : {self.bias_before:+.4g} -> {self.bias_after:+.4g}",
            f"  Daytime OOF RMSE        : {self.day_rmse_before:.4g} -> {self.day_rmse_after:.4g}",
            f"  Nocturnal OOF RMSE      : {self.night_rmse_before:.4g} -> {self.night_rmse_after:.4g} (bias {self.night_bias_before:+.4g} -> {self.night_bias_after:+.4g})",
        ]
        if self.unvalidated_hour_fraction > 0.0:
            lines.append(
                f"  Validated hours         : {', '.join(str(h) for h in self.validated_hours)} "
                f"({100.0 * self.unvalidated_hour_fraction:.0f}% of rows at other hours; OOF errors cover validated hours only)"
            )
        if self.warnings:
            lines.append("  Warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def _reliability_ratio(obs: np.ndarray, ref: np.ndarray, t_vec: np.ndarray | None = None) -> float:
    ok = np.isfinite(obs) & np.isfinite(ref)
    if t_vec is not None:
        ok &= np.isfinite(t_vec)
    if int(ok.sum()) < 5:
        return float("nan")
    x, y = obs[ok].astype(np.float64), ref[ok].astype(np.float64)
    if t_vec is not None:
        tv = t_vec[ok].astype(np.float64)
        tc = tv - float(np.mean(tv))
        vt = float(np.dot(tc, tc))
        if vt > 1e-12:
            x = x - tc * (float(np.dot(tc, x - float(np.mean(x)))) / vt)
            y = y - tc * (float(np.dot(tc, y - float(np.mean(y)))) / vt)
    if (vx := float(np.var(x))) <= 1e-12:
        return float("nan")
    return float(np.mean((x - np.mean(x)) * (y - np.mean(y))) / vx)


def _err_stats(pred: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    ok = np.isfinite(pred) & np.isfinite(ref)
    if int(ok.sum()) < 3:
        return float("nan"), float("nan"), float("nan")
    p, r = pred[ok], ref[ok]
    diff = p - r
    sp, sr = float(np.std(p)), float(np.std(r))
    corr = (
        float(np.mean((p - np.mean(p)) * (r - np.mean(r))) / (sp * sr))
        if (sp > 1e-12 and sr > 1e-12)
        else float("nan")
    )
    return float(np.mean(diff)), float(np.sqrt(np.mean(diff * diff))), corr


def _build_calibration_features(
    df: pd.DataFrame,
    met_col: str,
    conditioning_cols: Sequence[str],
    *,
    log_positive: bool,
    floor: float,
    include_diurnal_seasonal: bool,
    diurnal_harmonics: int = 1,
    hours: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    dates = pd.DatetimeIndex(df["date"])
    m_raw = pd.to_numeric(df[met_col], errors="coerce").to_numpy(dtype=np.float64)
    m_t = np.log(np.maximum(m_raw, floor)) if log_positive else m_raw.copy()
    elapsed_years = (dates - dates[0]).total_seconds().to_numpy() / (86400.0 * 365.25)
    cols: list[np.ndarray] = [m_t, m_t * m_t, elapsed_years]
    names: list[str] = [met_col, f"{met_col}_sq", "elapsed_years"]
    for c in conditioning_cols:
        if c != met_col and c in df.columns:
            cols.append(pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64))
            names.append(c)
    if include_diurnal_seasonal:
        hour = (
            dates.hour.to_numpy(dtype=np.float64)
            if hours is None
            else np.asarray(hours, dtype=np.float64)
        )
        doy = dates.dayofyear.to_numpy(dtype=np.float64)
        d_s, d_c = np.sin(2.0 * np.pi * doy / 365.25), np.cos(2.0 * np.pi * doy / 365.25)
        cols.extend([d_s, d_c, m_t * d_s, m_t * d_c])
        names.extend(["doy_sin", "doy_cos", "m_x_doy_sin", "m_x_doy_cos"])
        for k_h in range(1, max(0, int(diurnal_harmonics)) + 1):
            h_s = np.sin(2.0 * np.pi * float(k_h) * hour / 24.0)
            h_c = np.cos(2.0 * np.pi * float(k_h) * hour / 24.0)
            suf = "" if k_h == 1 else f"_{k_h}"
            cols.extend([h_s, h_c, m_t * h_s, m_t * h_c])
            names.extend(
                [f"hour_sin{suf}", f"hour_cos{suf}", f"m_x_hour_sin{suf}", f"m_x_hour_cos{suf}"]
            )
    return np.column_stack(cols), names


def _hour_support_plan(
    hours: np.ndarray, validated: np.ndarray, night_hours: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hours to evaluate the calibration at: ``(hour_a, hour_b, weight on hour_a)``.

    The hour dependence of the calibration is identified only at validated hours.
    A validated hour is used as it is. Any other hour is interpolated linearly
    (on the circle) between the validated hours either side of it when both lie
    in its group, takes the one that does when only one does, and otherwise the
    nearest validated hour of its group. The groups are the nocturnal hours and
    all the others: the nocturnal calibration moves values the furthest, so it is
    never lent to a daytime or transition hour, nor a daytime one to the night.
    A group with no validated hour falls back to the nearest validated hour.
    """
    h_int = np.asarray(hours, dtype=np.int64) % 24
    val = np.unique(np.asarray(validated, dtype=np.int64) % 24)
    if val.size == 0 or val.size == 24:
        h_f = h_int.astype(np.float64)
        return h_f, h_f.copy(), np.ones(len(h_int))
    is_night = np.zeros(24, dtype=bool)
    is_night[[int(h) % 24 for h in night_hours]] = True
    tab_a, tab_b, tab_w = np.arange(24.0), np.arange(24.0), np.ones(24)
    for h in sorted(set(range(24)) - set(val.tolist())):
        back, fwd = (h - val) % 24, (val - h) % 24
        prev, nxt = int(val[np.argmin(back)]), int(val[np.argmin(fwd)])
        d_p, d_n = float(back.min()), float(fwd.min())
        same_p, same_n = is_night[prev] == is_night[h], is_night[nxt] == is_night[h]
        if same_p and same_n:
            tab_a[h], tab_b[h], tab_w[h] = prev, nxt, d_n / (d_p + d_n)
            continue
        if same_p or same_n:
            pick = prev if same_p else nxt
        else:
            group = val[is_night[val] == is_night[h]]
            cand = group if group.size else val
            dist = np.minimum((h - cand) % 24, (cand - h) % 24)
            pick = int(cand[np.lexsort(((h - cand) % 24, dist))[0]])
        tab_a[h] = tab_b[h] = float(pick)
    return tab_a[h_int], tab_b[h_int], tab_w[h_int]


def _conditional_duan_smearing(
    y_tr_log: np.ndarray,
    pred_tr_log: np.ndarray,
    hours_tr: np.ndarray,
    pred_te_log: np.ndarray,
    hours_te: np.ndarray,
    *,
    diurnal_harmonics: int,
) -> tuple[np.ndarray, float]:
    """Heteroscedasticity-aware Duan smearing E[exp(u) | m_hat, hour] via k-NN Gaussian kernel."""
    from scipy.spatial import cKDTree

    s_tr = np.exp(np.clip(y_tr_log - pred_tr_log, -5.0, 5.0))
    s_mean = float(np.mean(s_tr))
    if len(s_tr) < 12 or float(np.std(s_tr)) <= 1e-6:
        return np.full(len(pred_te_log), s_mean, dtype=np.float64), s_mean

    def _basis(p_log: np.ndarray, hrs: np.ndarray) -> np.ndarray:
        p_fin = np.where(np.isfinite(p_log), p_log, float(np.nanmean(pred_tr_log)))
        parts = [p_fin]
        if diurnal_harmonics >= 1:
            parts.append(np.sin(2.0 * np.pi * hrs / 24.0))
            parts.append(np.cos(2.0 * np.pi * hrs / 24.0))
        return np.column_stack(parts)

    B_tr, B_te = _basis(pred_tr_log, hours_tr), _basis(pred_te_log, hours_te)
    mu_b = np.mean(B_tr, axis=0)
    sd_b = np.where((sb := np.std(B_tr, axis=0)) > 1e-12, sb, 1.0)
    Z_tr = (B_tr - mu_b[None, :]) / sd_b[None, :]
    Z_te = (B_te - mu_b[None, :]) / sd_b[None, :]
    k_nn = min(len(s_tr), max(16, min(256, len(s_tr) // 6)))
    dists, idxs = cKDTree(Z_tr).query(Z_te, k=k_nn)
    if k_nn == 1:
        dists, idxs = dists[:, None], idxs[:, None]
    bw = 0.45
    w = np.exp(-0.5 * (np.asarray(dists, dtype=np.float64) / bw) ** 2) + 1e-12
    w /= np.sum(w, axis=1, keepdims=True)
    s_hat = np.sum(w * s_tr[np.asarray(idxs, dtype=np.int64)], axis=1)
    return s_hat, s_mean


def calibrate_met_errors(
    df: pd.DataFrame,
    met_col: str = "blh",
    *,
    reference_col: str | None = None,
    reference_df: pd.DataFrame | None = None,
    conditioning_cols: Sequence[str] | None = None,
    log_positive: bool = True,
    floor: float | None = None,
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

    The calibration is ``E[X* | X_obs, t, W]``, fitted on the rows that have a
    reference value. With ``include_diurnal_seasonal`` its dependence on the hour
    of day is a set of diurnal harmonics, used only when the reference samples
    both ``day_hours`` and ``night_hours``. A harmonic fitted on a few launch hours
    is not identified at the hours between them, so it is evaluated only at
    validated hours (at least three reference rows). Every other hour is
    interpolated between the validated hours either side of it in the same group,
    nocturnal (``night_hours``) or not, or takes the nearest validated hour of its
    group; the nocturnal calibration is never applied outside the night.
    ``validated_hours`` and ``unvalidated_hour_fraction`` report the support, and
    the out-of-fold errors describe validated hours only.
    """
    if model_type not in ("ridge", "lightgbm"):
        raise ConfigError(f"`model_type` must be 'ridge' or 'lightgbm', got {model_type!r}.")
    if floor is None:
        floor = 10.0 if met_col.lower() in {"blh", "pblh"} else 1e-6
    if float(floor) <= 0.0:
        raise ConfigError(f"`floor` must be positive, got {floor!r}.")
    if not np.isfinite(float(merge_tolerance_hours)) or float(merge_tolerance_hours) < 0.0:
        raise ConfigError(
            f"`merge_tolerance_hours` must be finite and non-negative, got {merge_tolerance_hours!r}."
        )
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
        # Each validation event contributes one label. Match against ALL timestamps
        # in `work` first (preferring usable rows on duplicate timestamps) before
        # dropping missing `met_col` rows so a launch whose exact timestamp has
        # NaN meteorology cannot silently hop onto an adjacent hour (e.g. 00Z -> 23Z).
        met_values = pd.to_numeric(work[met_col], errors="coerce")
        usable = np.isfinite(met_values) & ((met_values > 0) if log_positive else True)
        cand_all = pd.DataFrame(
            {"__met_date": work["date"], "__usable": usable, "__row": work.index}
        )
        candidates = (
            cand_all.sort_values(["__met_date", "__usable"], ascending=[True, False], kind="stable")
            .drop_duplicates("__met_date")
            .sort_values("__met_date", kind="stable")
        )
        valid_ref = np.isfinite(ref_clean["__ref_val__"])
        if log_positive:
            valid_ref &= ref_clean["__ref_val__"] > 0
        ref_clean = ref_clean.loc[valid_ref]
        matched = pd.merge_asof(
            ref_clean,
            candidates,
            left_on="date",
            right_on="__met_date",
            direction="nearest",
            tolerance=pd.Timedelta(hours=float(merge_tolerance_hours)),
        ).dropna(subset=["__met_date"])
        matched = matched.loc[matched["__usable"].astype(bool)]
        matched["__distance"] = (matched["date"] - matched["__met_date"]).abs()
        events = matched.sort_values("__distance", kind="stable").drop_duplicates("__met_date")
        ref_series = np.full(len(work), np.nan)
        ref_series[events["__row"].to_numpy(dtype=int)] = events["__ref_val__"].to_numpy(
            dtype=float
        )
    else:
        if ref_col is None:
            raise ConfigError("Provide `reference_col` (and optionally `reference_df`).")
        if ref_col not in work.columns:
            raise DataError(f"Reference column {ref_col!r} not found in DataFrame.")
        ref_series = pd.to_numeric(work[ref_col], errors="coerce").to_numpy(dtype=np.float64)

    cond_list = [
        str(c)
        for c in (conditioning_cols or ())
        if c in work.columns and c not in (met_col, ref_col)
    ]
    m_obs = pd.to_numeric(work[met_col], errors="coerce").to_numpy(dtype=np.float64)
    val_mask = (
        np.isfinite(m_obs)
        & np.isfinite(ref_series)
        & (((m_obs > 0.0) & (ref_series > 0.0)) if log_positive else True)
    )
    n_val = int(val_mask.sum())
    if n_val < 15:
        raise DataError(
            f"Need at least 15 matched finite validation rows for calibration, got {n_val}."
        )

    all_hours = pd.DatetimeIndex(work["date"]).hour.to_numpy(dtype=np.float64)
    val_hours = all_hours[val_mask]
    is_day, is_night, _, _ = _day_night_masks(val_hours.astype(int), day_hours, night_hours)
    hour_counts = np.bincount(val_hours.astype(np.int64) % 24, minlength=24)
    validated_hours = np.flatnonzero(hour_counts >= 3)
    if validated_hours.size == 0:
        validated_hours = np.flatnonzero(hour_counts > 0)
    n_unique_val_hours = int(validated_hours.size)
    has_diurnal_contrast = bool(int(is_day.sum()) >= 3 and int(is_night.sum()) >= 3)
    diurnal_harmonics = (
        0
        if (not include_diurnal_seasonal or (n_unique_val_hours > 1 and not has_diurnal_contrast))
        else (2 if n_unique_val_hours >= 6 else (1 if n_unique_val_hours >= 2 else 0))
    )
    # The hour dependence is identified only at validated hours. Every other hour takes
    # the calibration of validated hours next to it (see _hour_support_plan) instead of
    # extrapolating the diurnal harmonics there.
    if diurnal_harmonics > 0:
        hour_a, hour_b, w_a = _hour_support_plan(all_hours, validated_hours, night_hours)
    else:
        hour_a, hour_b, w_a = all_hours, all_hours, np.ones(len(all_hours))
    blend = bool(np.any(w_a < 1.0))
    unvalidated = ~np.isin(all_hours.astype(np.int64) % 24, validated_hours)
    fin_m = np.isfinite(m_obs)
    unvalidated_frac = float(np.mean(unvalidated[fin_m])) if np.any(fin_m) else 0.0

    def _features(hrs: np.ndarray) -> tuple[np.ndarray, list[str]]:
        return _build_calibration_features(
            work,
            met_col,
            cond_list,
            log_positive=log_positive,
            floor=float(floor),
            include_diurnal_seasonal=include_diurnal_seasonal,
            diurnal_harmonics=diurnal_harmonics,
            hours=hrs,
        )

    X_all, feature_names = _features(hour_a)
    X_all_b = _features(hour_b)[0] if blend else X_all
    # Regression calibration needs E[X | W, t]: time is in the trend model, so it is in
    # the calibration design. Outside the validation launches' time span that
    # expectation is not identified, so the time term is held at its boundary values
    # there instead of being extrapolated linearly from the validation window.
    t_col = feature_names.index("elapsed_years")
    t_lo, t_hi = float(X_all[val_mask, t_col].min()), float(X_all[val_mask, t_col].max())
    outside_window = float(
        np.mean(
            (X_all[np.isfinite(m_obs), t_col] < t_lo) | (X_all[np.isfinite(m_obs), t_col] > t_hi)
        )
    )
    X_all[:, t_col] = np.clip(X_all[:, t_col], t_lo, t_hi)
    if blend:
        X_all_b[:, t_col] = np.clip(X_all_b[:, t_col], t_lo, t_hi)

    # Validation rows at an hour below the support threshold are fitted at their nearer
    # mapped hour, so the model never sees an hour it is not used at.
    use_a = w_a >= 0.5
    X_fit = np.where(use_a[:, None], X_all, X_all_b) if blend else X_all
    hours_fit = np.where(use_a, hour_a, hour_b)
    X_val, y_val_phys, m_val_phys = X_fit[val_mask], ref_series[val_mask], m_obs[val_mask]
    val_hours_fit = hours_fit[val_mask]
    y_val_t = np.log(np.maximum(y_val_phys, float(floor))) if log_positive else y_val_phys.copy()

    oof_phys = np.full(n_val, np.nan, dtype=np.float64)
    for tr, te in _blocked_folds(n_val, n_cv_splits, 5):
        if tr.size >= 5:
            ptr_f, pte_f = _fit_pred_tabular(
                X_val[tr],
                y_val_t[tr],
                X_val[te],
                model_type=model_type,
                seed=seed,
                leaf_floor=5,
                leaf_div=15,
            )
            if log_positive:
                smear_te, _ = _conditional_duan_smearing(
                    y_val_t[tr],
                    ptr_f,
                    val_hours_fit[tr],
                    pte_f,
                    val_hours_fit[te],
                    diurnal_harmonics=diurnal_harmonics,
                )
                oof_phys[te] = np.maximum(float(floor), smear_te * np.exp(pte_f))
            else:
                oof_phys[te] = pte_f

    n_all = len(work)
    pred_val_full_t, pred_ab_t = _fit_pred_tabular(
        X_val,
        y_val_t,
        np.vstack([X_all, X_all_b]) if blend else X_all,
        model_type=model_type,
        seed=seed,
        leaf_floor=5,
        leaf_div=15,
    )
    pred_a_t = pred_ab_t[:n_all]
    pred_b_t = pred_ab_t[n_all:] if blend else pred_a_t
    if log_positive:
        smear_a, smearing = _conditional_duan_smearing(
            y_val_t,
            pred_val_full_t,
            val_hours_fit,
            pred_a_t,
            hour_a,
            diurnal_harmonics=diurnal_harmonics,
        )
        smear_b = (
            _conditional_duan_smearing(
                y_val_t,
                pred_val_full_t,
                val_hours_fit,
                pred_b_t,
                hour_b,
                diurnal_harmonics=diurnal_harmonics,
            )[0]
            if blend
            else smear_a
        )
        # Interpolate the conditional mean on the physical scale.
        cal_phys = w_a * smear_a * np.exp(pred_a_t) + (1.0 - w_a) * smear_b * np.exp(pred_b_t)
        cal_all = np.where(np.isfinite(m_obs), np.maximum(float(floor), cal_phys), np.nan)
    else:
        smearing = 1.0
        cal_all = np.where(np.isfinite(m_obs), w_a * pred_a_t + (1.0 - w_a) * pred_b_t, np.nan)

    t_val_vec = X_val[:, t_col]
    m_rel = np.log(np.maximum(m_val_phys, float(floor))) if log_positive else m_val_phys
    rel_all, rel_day, rel_night = (
        _reliability_ratio(m_rel, y_val_t, t_val_vec),
        _reliability_ratio(m_rel[is_day], y_val_t[is_day], t_val_vec[is_day]),
        _reliability_ratio(m_rel[is_night], y_val_t[is_night], t_val_vec[is_night]),
    )
    bias_b, rmse_b, corr_b = _err_stats(m_val_phys, y_val_phys)
    bias_a, rmse_a, corr_a = _err_stats(oof_phys, y_val_phys)
    _, d_rmse_b, _ = _err_stats(m_val_phys[is_day], y_val_phys[is_day])
    _, d_rmse_a, _ = _err_stats(oof_phys[is_day], y_val_phys[is_day])
    n_bias_b, n_rmse_b, _ = _err_stats(m_val_phys[is_night], y_val_phys[is_night])
    n_bias_a, n_rmse_a, _ = _err_stats(oof_phys[is_night], y_val_phys[is_night])

    out_df, out_col = _write_calibrated_col(
        work, met_col, cal_all, replace=replace, output_col=output_col, suffix="calibrated"
    )
    warn_list: list[str] = []
    if include_diurnal_seasonal and n_unique_val_hours > 1 and not has_diurnal_contrast:
        warn_list.append(
            "Validation launches do not sample both `day_hours` and `night_hours` (e.g. transition-hour 00Z/12Z soundings): "
            "diurnal CBL-vs-SBL calibration harmonics were suppressed to prevent out-of-phase extrapolation."
        )
    if diurnal_harmonics > 0 and unvalidated_frac > 0.0:
        warn_list.append(
            f"Validation covers hours {', '.join(str(int(h)) for h in validated_hours)} only: "
            f"{100.0 * unvalidated_frac:.0f}% of rows lie at other hours and take the calibration of "
            "the validated hours beside them (nocturnal and other hours kept apart); the "
            "out-of-fold errors describe validated hours only."
        )
    if outside_window > 0.10:
        warn_list.append(
            f"{100.0 * outside_window:.0f}% of rows lie outside the validation launches' time span: "
            "the calibration holds its time term at the window's edge there, so errors that drift "
            "over time are corrected only within the validation window."
        )
    if np.isfinite(rel_night) and rel_night < 0.65:
        warn_list.append(
            f"Low nocturnal reliability ratio (lambda_night={rel_night:.2f} < 0.65): uncalibrated nocturnal observations suffer severe EIV attenuation."
        )
    if np.isfinite(rmse_a) and np.isfinite(rmse_b) and rmse_a > rmse_b * 1.05:
        warn_list.append(
            f"Out-of-fold RMSE did not improve after calibration ({rmse_b:.4g} -> {rmse_a:.4g}); check validation alignment or add stability conditioning covariates."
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
        validated_hours=[int(h) for h in validated_hours],
        unvalidated_hour_fraction=unvalidated_frac,
    )


# ---------------------------------------------------------------------------
# 3. Zero-external-data Diurnal Well-Mixed Layer EIV Leakage Audit
# ---------------------------------------------------------------------------


@dataclass
class DiurnalEIVAudit:
    """Output of :func:`audit_diurnal_eiv`."""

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
    log_ratio_trend_per_year: float = float("nan")
    log_ratio_se_per_year: float = float("nan")
    log_ratio_p_value: float = float("nan")
    scale_artifact_suspected: bool = False
    scale_used: str = "additive"

    def to_dict(self) -> dict[str, Any]:
        f_keys = (
            "trend_full_per_year",
            "trend_day_anchor_per_year",
            "trend_night_per_year",
            "trend_night_minus_day_per_year",
            "trend_diff_se_per_year",
            "trend_diff_p_value",
            "log_ratio_trend_per_year",
            "log_ratio_se_per_year",
            "log_ratio_p_value",
            "day_proxy_leakage_r2",
            "night_proxy_leakage_r2",
            "leakage_ratio_night_over_day",
            "stagnation_divergence_spearman",
            "stagnation_divergence_p_value",
        )
        return {
            "n_obs": int(self.n_obs),
            "n_day": int(self.n_day),
            "n_night": int(self.n_night),
            "day_hours": list(self.day_hours),
            "night_hours": list(self.night_hours),
            **{k: float(getattr(self, k)) for k in f_keys},
            "scale_artifact_suspected": bool(self.scale_artifact_suspected),
            "scale_used": str(self.scale_used),
            "severity": self.severity,
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        lines = [
            f"Diurnal Well-Mixed Layer EIV Audit (n={self.n_obs}, day={self.n_day}, night={self.n_night})",
            f"  Trends (Theil-Sen)      : full={self.trend_full_per_year:+.4g}/yr, afternoon anchor={self.trend_day_anchor_per_year:+.4g}/yr, night={self.trend_night_per_year:+.4g}/yr",
            f"  Paired night−day drift  : {self.trend_night_minus_day_per_year:+.4g} ± {self.trend_diff_se_per_year:.4g} /yr (p={self.trend_diff_p_value:.4g})",
            f"  Log-ratio night−day     : {self.log_ratio_trend_per_year:+.4g} ± {self.log_ratio_se_per_year:.4g} /yr (p={self.log_ratio_p_value:.4g}, scale={self.scale_used})",
            f"  Stability-proxy R² leak : day={100.0 * self.day_proxy_leakage_r2:.1f}% vs. night={100.0 * self.night_proxy_leakage_r2:.1f}% (ratio={self.leakage_ratio_night_over_day:.2f}x)",
            f"  Stagnation–divergence r : {self.stagnation_divergence_spearman:+.3f} (p={self.stagnation_divergence_p_value:.4g})",
            f"  EIV leakage severity    : {self.severity.upper()}",
        ]
        if self.warnings:
            lines.append("  Warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def _daily_trend_test(vals: np.ndarray, days: np.ndarray) -> tuple[float, float, float]:
    """Low-frequency (contiguous) or Newey-West (gapped) annual trend test on daily series."""
    from scipy import stats as sp_stats

    if len(days) < 15:
        return float("nan"), float("nan"), float("nan")
    if len(days) == int(days[-1] - days[0]) + 1:
        slope_day, se_day, df_t = low_frequency_slope(vals)
        trend_yr, se_yr = slope_day * 365.25, se_day * 365.25
        p_val = (
            float(2.0 * sp_stats.t.sf(abs(trend_yr / se_yr), df=max(1, df_t)))
            if (np.isfinite(se_yr) and se_yr > 1e-12 and df_t >= 1)
            else float("nan")
        )
        return float(trend_yr), float(se_yr), p_val
    slope_day, se_day, lags_nw = newey_west_se_slope(vals, days=days, bandwidth="andrews")
    trend_yr, se_yr = slope_day * 365.25, se_day * 365.25
    df_eff = max(2, int(len(days) // max(1, lags_nw + 1)))
    p_val = (
        float(2.0 * sp_stats.t.sf(abs(trend_yr / se_yr), df=df_eff))
        if (np.isfinite(se_yr) and se_yr > 1e-12)
        else float("nan")
    )
    return float(trend_yr), float(se_yr), p_val


def _detrend_deseasonalize(vals: np.ndarray, dates_idx: pd.DatetimeIndex) -> np.ndarray:
    """Remove linear trend (and annual Fourier harmonics if span >= 180 d) from a daily series."""
    n = len(vals)
    if n < 6:
        return vals - float(np.mean(vals))
    civil = dates_idx.tz_localize(None)
    days = (civil - civil[0]).days.to_numpy(dtype=float)
    span_days = float(days[-1] - days[0]) if n > 1 else 0.0
    t_centered = (days - float(np.mean(days))) / max(span_days, 1.0)
    cols = [np.ones(n, dtype=float), t_centered]
    if span_days >= 180.0:
        doy = civil.dayofyear.to_numpy(dtype=float)
        ang = 2.0 * np.pi * doy / 365.25
        cols.extend([np.cos(ang), np.sin(ang)])
    X = np.column_stack(cols)
    coef = np.linalg.lstsq(X, vals, rcond=None)[0]
    return vals - X @ coef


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
    scale: str = "auto",
) -> DiurnalEIVAudit:
    """Audit nocturnal boundary-layer EIV leakage without external soundings.

    Parameters
    ----------
    scale : {"auto", "relative", "additive"}, default="auto"
        Scale for drift significance and stagnation-divergence coupling.
        ``"auto"`` uses ``log1p(night) - log1p(day)`` on non-negative series to prevent
        proportional concentration declines across unequal daytime/nighttime means from
        creating false-positive EIV drift alerts, while still reporting physical
        ``night_mean - day_mean`` slopes.
    """
    if scale not in ("auto", "relative", "additive"):
        raise ConfigError(f"`scale` must be 'auto', 'relative', or 'additive', got {scale!r}.")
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
    resolved_ws = (
        _resolve_col_case_insensitive(list(met_f.columns), ws_col, _WS_FALLBACK_NAMES) or ws_col
    )
    resolved_temp = (
        _resolve_col_case_insensitive(list(met_f.columns), temp_col, _TEMP_FALLBACK_NAMES)
        or temp_col
    )
    met_al = _enrich_stability_proxies(
        met_f.loc[common],
        ws_col=resolved_ws,
        blh_col=blh_col,
        temp_col=resolved_temp,
        reset_date=True,
    )
    y_norm = pd.to_numeric(norm_al[normalised_col], errors="coerce").to_numpy(dtype=np.float64)
    if "factual" in norm_al.columns and observed_col in norm_al.columns:
        y_obs = pd.to_numeric(norm_al[observed_col], errors="coerce").to_numpy(dtype=np.float64)
        y_fact = pd.to_numeric(norm_al["factual"], errors="coerce").to_numpy(dtype=np.float64)
        leak_target = np.where(np.isfinite(y_obs) & np.isfinite(y_fact), y_obs - y_fact, y_norm)
    else:
        leak_target = y_norm.copy()

    ok_y = np.isfinite(y_norm)
    dates, y_norm, leak_target, met_al = (
        pd.DatetimeIndex(common[ok_y]),
        y_norm[ok_y],
        leak_target[ok_y],
        met_al.iloc[ok_y],
    )
    is_day, is_night, day_tup, night_tup = _day_night_masks(
        dates.hour.to_numpy(), day_hours, night_hours
    )
    n_day, n_night = int(is_day.sum()), int(is_night.sum())
    if n_day < 15 or n_night < 15:
        raise DataError(
            f"Need at least 15 daytime ({n_day}) and 15 nocturnal ({n_night}) observations."
        )

    s_full = pd.Series(y_norm, index=dates)
    s_day, s_night = s_full.loc[is_day], s_full.loc[is_night]
    trend_full, trend_day, trend_night = (
        _safe_theil_sen_per_year(s_full),
        _safe_theil_sen_per_year(s_day),
        _safe_theil_sen_per_year(s_night),
    )

    # Group contiguous physical nights across midnight: when night_hours spans both
    # evening hours (> max(day_hours)) and early-morning hours (< min(day_hours)),
    # evening hours of day d-1 and morning hours of day d form one nocturnal SBL episode
    # anchored to calendar day d.
    day_hi, day_lo = max(day_tup), min(day_tup)
    crosses_midnight = any(h > day_hi for h in night_tup) and any(h < day_lo for h in night_tup)

    def _night_bucket_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
        if not crosses_midnight:
            return idx.floor("D")
        shift_days = pd.to_timedelta((idx.hour > day_hi).astype(int), unit="D")
        return (idx + shift_days).floor("D")

    s_night_dt = pd.DatetimeIndex(s_night.index)
    night_buckets = _night_bucket_index(s_night_dt)
    night_daily = s_night.groupby(night_buckets).mean()
    if crosses_midnight:
        n_hrs = s_night_dt.hour.to_numpy()
        has_eve_global = bool(np.any(n_hrs > day_hi))
        has_morn_global = bool(np.any(n_hrs < day_lo))
        if has_eve_global and has_morn_global:
            eve_cnt = (
                pd.Series((n_hrs > day_hi).astype(int), index=s_night.index)
                .groupby(night_buckets)
                .sum()
            )
            morn_cnt = (
                pd.Series((n_hrs < day_lo).astype(int), index=s_night.index)
                .groupby(night_buckets)
                .sum()
            )
            complete_nights = (eve_cnt > 0) & (morn_cnt > 0)
            cand_daily = pd.DataFrame(
                {
                    "day_mean": s_day.resample("D").mean(),
                    "night_mean": night_daily.loc[complete_nights],
                }
            ).dropna()
            if len(cand_daily) >= 15:
                night_daily = night_daily.loc[complete_nights]

    daily_df = pd.DataFrame(
        {"day_mean": s_day.resample("D").mean(), "night_mean": night_daily}
    ).dropna()
    daily_df["night_minus_day"] = daily_df["night_mean"] - daily_df["day_mean"]
    can_log_ratio = bool(
        not daily_df.empty
        and bool((daily_df["day_mean"] >= 0.0).all())
        and bool((daily_df["night_mean"] >= 0.0).all())
        and (
            float(daily_df["day_mean"].median()) > 0.0
            or float(daily_df["night_mean"].median()) > 0.0
        )
    )
    if scale == "relative" and not can_log_ratio:
        raise DataError("`scale='relative'` requires non-negative daytime and nocturnal series.")
    use_relative = bool(scale == "relative" or (scale == "auto" and can_log_ratio))
    if can_log_ratio:
        med_scale = max(
            float(daily_df["day_mean"].median()),
            float(daily_df["night_mean"].median()),
            1.0,
        )
        eps_lr = 1e-6 * med_scale
        daily_df["log_ratio_night_minus_day"] = np.log(
            np.maximum(daily_df["night_mean"].to_numpy(dtype=float), eps_lr)
        ) - np.log(np.maximum(daily_df["day_mean"].to_numpy(dtype=float), eps_lr))
    else:
        daily_df["log_ratio_night_minus_day"] = np.nan

    from scipy import stats as sp_stats

    log_ratio_trend_yr = log_ratio_se_yr = log_ratio_p = float("nan")
    if len(daily_df) >= 15:
        civil_dates = pd.DatetimeIndex(daily_df.index).tz_localize(None)
        days = (civil_dates - civil_dates[0]).days.to_numpy()
        diff_vals = daily_df["night_minus_day"].to_numpy(dtype=float)
        diff_trend_yr, diff_se_yr, diff_p = _daily_trend_test(diff_vals, days)
        if can_log_ratio:
            lr_vals = daily_df["log_ratio_night_minus_day"].to_numpy(dtype=float)
            log_ratio_trend_yr, log_ratio_se_yr, log_ratio_p = _daily_trend_test(lr_vals, days)
    else:
        diff_trend_yr = (
            float(trend_night - trend_day)
            if (np.isfinite(trend_night) and np.isfinite(trend_day))
            else float("nan")
        )
        diff_se_yr = diff_p = float("nan")

    preferred = [
        "dtheta_dz",
        "bulk_richardson",
        "radiative_cooling_flux",
        "shear_stability_proxy",
        "nocturnal_cooling_rate",
        "diurnal_temp_range",
        resolved_ws,
        blh_col,
    ]
    if stability_proxy_cols is not None:
        cand_cols = list(stability_proxy_cols)
    else:
        cand_cols = [
            c for c in preferred if c in met_al.columns and pd.api.types.is_numeric_dtype(met_al[c])
        ] or [blh_col]
    proxy_cols = list(
        dict.fromkeys(
            str(c)
            for c in cand_cols
            if c in met_al.columns and pd.api.types.is_numeric_dtype(met_al[c])
        )
    )

    def _oof_linear_r2_impute_in_fold(
        X_raw: np.ndarray, y_vec: np.ndarray, n_splits: int = 3
    ) -> float:
        n_sub = len(y_vec)
        if n_sub < 15 or X_raw.shape[1] == 0:
            return float("nan")
        edges = np.linspace(0, n_sub, min(n_splits, max(2, n_sub // 5)) + 1, dtype=int)
        preds, all_idx = np.full(n_sub, np.nan, dtype=np.float64), np.arange(n_sub)
        for s_i, e_i in zip(edges[:-1], edges[1:], strict=True):
            te, tr = np.arange(s_i, e_i), np.concatenate([all_idx[:s_i], all_idx[e_i:]])
            if tr.size < X_raw.shape[1] + 2 or te.size == 0:
                continue
            mu = np.where(np.isfinite(m := np.nanmean(X_raw[tr], axis=0)), m, 0.0)
            xtr_i = np.where(np.isfinite(X_raw[tr]), X_raw[tr], mu[None, :])
            xte_i = np.where(np.isfinite(X_raw[te]), X_raw[te], mu[None, :])
            sd = np.where((s := np.std(xtr_i, axis=0)) > 1e-12, s, 1.0)
            X_tr = np.column_stack([np.ones(tr.size), (xtr_i - mu) / sd])
            X_te = np.column_stack([np.ones(te.size), (xte_i - mu) / sd])
            xtx = X_tr.T @ X_tr
            xtx[1:, 1:] += np.eye(X_raw.shape[1])
            preds[te] = X_te @ (np.linalg.pinv(xtx) @ (X_tr.T @ y_vec[tr]))
        ok_p = np.isfinite(preds) & np.isfinite(y_vec)
        if (
            int(ok_p.sum()) < 5
            or (ss_tot := float(np.sum((y_vec[ok_p] - float(np.mean(y_vec[ok_p]))) ** 2))) <= 1e-12
        ):
            return float("nan")
        return float(max(0.0, 1.0 - float(np.sum((y_vec[ok_p] - preds[ok_p]) ** 2)) / ss_tot))

    day_r2 = night_r2 = float("nan")
    corr_rows: list[dict[str, Any]] = []
    if proxy_cols:
        Xp = met_al[proxy_cols].apply(pd.to_numeric, errors="coerce")
        Xp_raw = Xp.to_numpy(dtype=np.float64)
        day_r2, night_r2 = (
            _oof_linear_r2_impute_in_fold(Xp_raw[is_day], leak_target[is_day]),
            _oof_linear_r2_impute_in_fold(Xp_raw[is_night], leak_target[is_night]),
        )
        for c in proxy_cols:
            xv = Xp[c].to_numpy(dtype=np.float64)
            ok_d, ok_n = (
                is_day & np.isfinite(xv) & np.isfinite(leak_target),
                is_night & np.isfinite(xv) & np.isfinite(leak_target),
            )
            r_d = (
                float(sp_stats.spearmanr(xv[ok_d], leak_target[ok_d]).statistic)
                if (
                    int(ok_d.sum()) >= 10
                    and float(np.std(xv[ok_d])) > 1e-12
                    and float(np.std(leak_target[ok_d])) > 1e-12
                )
                else float("nan")
            )
            r_n = (
                float(sp_stats.spearmanr(xv[ok_n], leak_target[ok_n]).statistic)
                if (
                    int(ok_n.sum()) >= 10
                    and float(np.std(xv[ok_n])) > 1e-12
                    and float(np.std(leak_target[ok_n])) > 1e-12
                )
                else float("nan")
            )
            corr_rows.append(
                {
                    "proxy": c,
                    "spearman_day": r_d,
                    "spearman_night": r_n,
                    "abs_excess_night": abs(r_n) - abs(r_d)
                    if (np.isfinite(r_d) and np.isfinite(r_n))
                    else float("nan"),
                }
            )

    leak_ratio = (
        float(night_r2 / max(day_r2, 1e-4))
        if (np.isfinite(day_r2) and np.isfinite(night_r2))
        else float("nan")
    )

    stag_specs: list[tuple[str, bool, str, float]] = [
        (resolved_ws, True, "mean", -1.0),
        ("diurnal_temp_range", False, "max", 1.0),
        (
            ("dtheta_dz", True, "mean", 1.0)
            if "dtheta_dz" in met_al.columns
            else (blh_col, True, "mean", -1.0)
        ),
    ]
    stag_components: list[pd.Series] = []
    night_met_buckets = _night_bucket_index(pd.DatetimeIndex(met_al.index[is_night]))
    for col_s, use_night_bucket, agg_m, sign_s in stag_specs:
        if col_s in met_al.columns:
            if use_night_bucket:
                raw_s = pd.to_numeric(met_al.loc[is_night, col_s], errors="coerce")
                ser = getattr(raw_s.groupby(night_met_buckets), agg_m)()
            else:
                raw_s = pd.to_numeric(met_al[col_s], errors="coerce")
                ser = getattr(raw_s.resample("D"), agg_m)()
            if np.isfinite(sd_s := float(ser.std())) and sd_s > 1e-12:
                stag_components.append(sign_s * (ser - float(ser.mean())) / sd_s)

    stag_r = stag_p = float("nan")
    div_col = "log_ratio_night_minus_day" if use_relative else "night_minus_day"
    if stag_components and not daily_df.empty:
        daily_df["nocturnal_stagnation_index"] = (
            pd.concat(stag_components, axis=1).mean(axis=1).reindex(daily_df.index)
        )
        pair_ok = daily_df[[div_col, "nocturnal_stagnation_index"]].dropna()
        if len(pair_ok) >= 12 and float(pair_ok["nocturnal_stagnation_index"].std()) > 1e-12:
            pair_idx = pd.DatetimeIndex(pair_ok.index)
            raw_stag = pair_ok["nocturnal_stagnation_index"].to_numpy(dtype=float)
            raw_div = pair_ok[div_col].to_numpy(dtype=float)
            # Detrend and deseasonalize both daily series before correlating so shared
            # seasonal cycles (e.g. summer-peaking diurnal temperature range) or secular
            # concentration declines cannot create spurious stagnation coupling.
            stag_res = _detrend_deseasonalize(raw_stag, pair_idx)
            div_res = _detrend_deseasonalize(raw_div, pair_idx)
            div_scale = max(1e-6, float(np.std(raw_div)), float(np.mean(np.abs(raw_div))))
            stag_scale = max(1e-6, float(np.std(raw_stag)), float(np.mean(np.abs(raw_stag))))
            if (
                float(np.std(div_res)) > 1e-8 * div_scale
                and float(np.std(stag_res)) > 1e-8 * stag_scale
            ):
                rank_x = sp_stats.rankdata(stag_res)
                rank_y = sp_stats.rankdata(div_res)
                if np.std(rank_y) > 0 and np.std(rank_x) > 0:
                    rank_x = (rank_x - rank_x.mean()) / rank_x.std()
                    rank_y = (rank_y - rank_y.mean()) / rank_y.std()
                    pair_civil = pair_idx.tz_localize(None)
                    pair_days = (pair_civil - pair_civil[0]).days.to_numpy()
                    stag_r = float(np.clip(float(np.mean(rank_x * rank_y)), -1.0, 1.0))
                    score_u = rank_x * (rank_y - stag_r * rank_x)
                    lrv, nu_stag = ewc_lrv(score_u, days=pair_days)
                    se_r = (
                        float(np.sqrt(lrv / len(rank_x)))
                        if (np.isfinite(lrv) and lrv >= 0.0)
                        else float("nan")
                    )
                    if np.isfinite(se_r) and se_r > 1e-12 and nu_stag >= 1:
                        stag_p = float(2.0 * sp_stats.t.sf(abs(stag_r) / se_r, df=max(1, nu_stag)))

    sig_phys_drift = bool(np.isfinite(diff_p) and diff_p < 0.05)
    sig_rel_drift = bool(np.isfinite(log_ratio_p) and log_ratio_p < 0.05)
    if scale == "relative":
        sig_drift = sig_rel_drift
        scale_artifact = False
    elif scale == "additive":
        sig_drift = sig_phys_drift
        scale_artifact = False
    elif can_log_ratio:
        same_sign = bool(
            np.isfinite(diff_trend_yr)
            and np.isfinite(log_ratio_trend_yr)
            and (diff_trend_yr * log_ratio_trend_yr > 0.0)
        )
        sig_drift = bool(sig_phys_drift and sig_rel_drift and same_sign)
        scale_artifact = bool(sig_phys_drift and not sig_drift)
    else:
        sig_drift = sig_phys_drift
        scale_artifact = False

    sig_stag = bool(np.isfinite(stag_p) and stag_p < 0.05 and stag_r >= 0.20)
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
    severity = (
        "high"
        if (n_flags >= 2 or (high_night_leak and np.isfinite(stag_r) and stag_r >= 0.30))
        else ("moderate" if (n_flags == 1 or mod_night_leak) else "low")
    )

    warn_list: list[str] = []
    if scale_artifact:
        warn_list.append(
            f"Physical night−day trend ({diff_trend_yr:+.4g}/yr, p={diff_p:.4g}) is not corroborated on the log-ratio scale ({log_ratio_trend_yr:+.4g}/yr, p={log_ratio_p:.4g}): apparent absolute divergence reflects unequal daytime/nighttime baseline levels under a proportional trend rather than nocturnal BLH EIV."
        )
    if sig_drift:
        warn_list.append(
            f"Significant night−day deweathered trend divergence ({diff_trend_yr:+.4g}/yr, p={diff_p:.4g}; log-ratio {log_ratio_trend_yr:+.4g}/yr, p={log_ratio_p:.4g}): cross-check headline trend against afternoon well-mixed anchor ({trend_day:+.4g}/yr)."
        )
    if high_night_leak or mod_night_leak:
        warn_list.append(
            f"Elevated nocturnal stability-proxy leakage (night R²={100.0 * night_r2:.1f}% vs day R²={100.0 * day_r2:.1f}%): compare nocturnal emissions, chemistry and BLH measurement error."
        )
    if sig_stag:
        warn_list.append(
            f"Detrended daily night−day deweathered anomaly correlates with nocturnal stagnation (Spearman r={stag_r:+.2f}, p={stag_p:.4g}): add independent stability proxies (include_stability=True), run calibrate_met_errors(), or debias with simex_deweather()."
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
        log_ratio_trend_per_year=log_ratio_trend_yr,
        log_ratio_se_per_year=log_ratio_se_yr,
        log_ratio_p_value=log_ratio_p,
        scale_artifact_suspected=scale_artifact,
        scale_used="relative" if use_relative else "additive",
    )
