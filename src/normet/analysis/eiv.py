# src/normet/analysis/eiv.py
"""Errors-in-Variables (EIV) calibration, SIMEX debiasing, diurnal EIV audits, and latent RTS-Kalman BLH fusion."""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError
from ..core.hac import ewc_lrv, low_frequency_slope, newey_west_se_slope
from ..utils._config import DEFAULT_SEED, available_cores
from ..utils.featureeng import add_met_physics_features, wind_to_uv
from .mediation import (
    _ensure_dated_frame,
    _oof_linear_r2,
    _safe_theil_sen_per_year,
)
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


def _day_night_masks(
    hours: np.ndarray, day_hours: Sequence[int], night_hours: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], tuple[int, ...]]:
    day_tup = tuple(sorted({int(h) % 24 for h in day_hours}))
    night_tup = tuple(sorted({int(h) % 24 for h in night_hours}))
    return np.isin(hours, list(day_tup)), np.isin(hours, list(night_tup)), day_tup, night_tup


_TEMP_FALLBACK_NAMES: tuple[str, ...] = ("t2m", "temp", "temperature", "air_temp", "tas", "t_2m")
_WS_FALLBACK_NAMES: tuple[str, ...] = ("ws", "wind_speed")


def _resolve_col_case_insensitive(
    columns: Sequence[str], requested: str | None, fallbacks: Sequence[str]
) -> str | None:
    col_set = set(columns)
    if requested and requested in col_set:
        return requested
    lower_map = {str(c).lower(): str(c) for c in columns}
    if requested and requested.lower() in lower_map:
        return lower_map[requested.lower()]
    for fb in fallbacks:
        if fb in col_set:
            return fb
        if fb.lower() in lower_map:
            return lower_map[fb.lower()]
    return requested


def _enrich_stability_proxies(
    df: pd.DataFrame,
    *,
    ws_col: str | None,
    blh_col: str | None,
    temp_col: str,
    reset_date: bool = False,
    group_col: str | None = None,
) -> pd.DataFrame:
    res_temp = _resolve_col_case_insensitive(list(df.columns), temp_col, _TEMP_FALLBACK_NAMES)
    res_ws = _resolve_col_case_insensitive(list(df.columns), ws_col, _WS_FALLBACK_NAMES)
    if (
        res_temp is None
        or res_temp not in df.columns
        or ("nocturnal_cooling_rate" in df.columns and "diurnal_temp_range" in df.columns)
    ):
        return df
    inp = df.reset_index() if reset_date else df
    enriched = add_met_physics_features(
        inp,
        ws_col=res_ws if (res_ws and res_ws in df.columns) else None,
        wd_col=None,
        blh_col=blh_col if (blh_col and blh_col in df.columns) else None,
        temp_col=res_temp,
        rh_col=None,
        dewpoint_col=None,
        ssrd_col=None,
        precip_col=None,
        include_stability=True,
        group_col=group_col if (group_col and group_col in inp.columns) else None,
    )
    if reset_date:
        enriched = enriched.set_index("date")
    out = df.copy()
    for c_new in ("nocturnal_cooling_rate", "diurnal_temp_range", "shear_stability_proxy"):
        if c_new in enriched.columns and c_new not in out.columns:
            out[c_new] = enriched[c_new]
    return out


def _write_calibrated_col(
    work: pd.DataFrame,
    src_col: str,
    values: np.ndarray,
    *,
    replace: bool,
    output_col: str | None,
    suffix: str,
) -> tuple[pd.DataFrame, str]:
    out_df = work.copy()
    if replace:
        raw_backup = f"{src_col}_raw"
        if raw_backup not in out_df.columns:
            out_df[raw_backup] = out_df[src_col]
        out_col = src_col
    else:
        out_col = output_col or f"{src_col}_{suffix}"
    out_df[out_col] = values
    return out_df, out_col


def _blocked_folds(n: int, n_splits: int, min_block: int) -> list[tuple[np.ndarray, np.ndarray]]:
    edges = np.linspace(0, n, min(max(2, int(n_splits)), max(2, n // min_block)) + 1, dtype=int)
    all_idx = np.arange(n)
    return [
        (np.concatenate([all_idx[:s], all_idx[e:]]), np.arange(s, e))
        for s, e in zip(edges[:-1], edges[1:], strict=True)
        if e > s
    ]


def _fit_predict_ridge_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    alphas: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 100.0),
) -> tuple[np.ndarray, np.ndarray]:
    n, p = len(y_tr), X_tr.shape[1]
    mu = np.where(np.isfinite(m := np.nanmean(X_tr, axis=0)), m, 0.0)
    X_tr_imp, X_te_imp = (
        np.where(np.isfinite(X_tr), X_tr, mu[None, :]),
        np.where(np.isfinite(X_te), X_te, mu[None, :]),
    )
    sd = np.where((s := np.std(X_tr_imp, axis=0)) > 1e-12, s, 1.0)
    Z_tr, Z_te = (X_tr_imp - mu[None, :]) / sd[None, :], (X_te_imp - mu[None, :]) / sd[None, :]

    def _solve(Z: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
        Xd = np.column_stack([np.ones(len(y), dtype=np.float64), Z])
        xtx = Xd.T @ Xd
        xtx[1:, 1:] += float(alpha) * np.eye(p)
        return np.linalg.pinv(xtx) @ (Xd.T @ y)

    best_alpha = float(alphas[0])
    if n >= 15:
        folds, best_mse = _blocked_folds(n, 3, 5), float("inf")
        for a in alphas:
            preds = np.full(n, np.nan, dtype=np.float64)
            for tr_i, te_i in folds:
                if tr_i.size >= 3:
                    preds[te_i] = np.column_stack([np.ones(te_i.size), Z_tr[te_i]]) @ _solve(
                        Z_tr[tr_i], y_tr[tr_i], float(a)
                    )
            if (
                np.any(ok_p := np.isfinite(preds))
                and (mse := float(np.mean((y_tr[ok_p] - preds[ok_p]) ** 2))) < best_mse
            ):
                best_mse, best_alpha = mse, float(a)
    coef = _solve(Z_tr, y_tr, best_alpha)
    return np.column_stack([np.ones(n, dtype=np.float64), Z_tr]) @ coef, np.column_stack(
        [np.ones(len(Z_te), dtype=np.float64), Z_te]
    ) @ coef


def _fit_pred_tabular(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    *,
    model_type: str,
    seed: int,
    leaf_floor: int,
    leaf_div: int,
) -> tuple[np.ndarray, np.ndarray]:
    if model_type == "ridge":
        return _fit_predict_ridge_cv(Xtr, ytr, Xte)
    from ..utils._lazy import require

    lgb = require("lightgbm", hint="pip install lightgbm")
    est = lgb.LGBMRegressor(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=max(leaf_floor, len(ytr) // leaf_div),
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
        # Each validation event contributes one label. If two launches match the
        # same model timestamp, retain the closer launch.
        met_values = pd.to_numeric(work[met_col], errors="coerce")
        usable = np.isfinite(met_values) & ((met_values > 0) if log_positive else True)
        candidates = (
            work.loc[usable, ["date"]].drop_duplicates().rename(columns={"date": "__met_date"})
        )
        candidates["__row"] = candidates.index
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
# 2. Model-agnostic SIMEX EIV debiasing (with AR(1)/OU correlated errors)
# ---------------------------------------------------------------------------


@dataclass
class SimexResult:
    """SIMEX output. The trend SE measures conditional Monte Carlo variability.

    The trend of the exported series is reported separately because clipping and
    nonlinear slope estimators need not commute with extrapolation.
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
    mrf_naive: float
    mrf_simex: float
    warnings: list[str] = field(default_factory=list)
    error_autocorr: float = 0.0
    error_tau_hours: float | None = None
    trajectory_trend_per_year: float = float("nan")
    refreshed_columns: list[str] = field(default_factory=list)

    def to_normet_frame(self) -> pd.DataFrame:
        return self.df[["observed", "normalised", "naive_normalised"]].copy()

    def to_dict(self) -> dict[str, Any]:
        f_keys = (
            "trend_naive_per_year",
            "trend_simex_per_year",
            "trend_simex_linear_per_year",
            "trend_simex_se_per_year",
            "trajectory_trend_per_year",
            "trend_correction_per_year",
            "attenuation_ratio",
            "mrf_naive",
            "mrf_simex",
            "error_autocorr",
        )
        return {
            "noisy_vars": list(self.noisy_vars),
            "noise_sd": {k: float(v) for k, v in self.noise_sd.items()},
            "noise_mode": self.noise_mode,
            "extrapolant": self.extrapolant,
            "trend_estimator": self.trend_estimator,
            **{k: float(getattr(self, k)) for k in f_keys},
            "error_tau_hours": None
            if self.error_tau_hours is None
            else float(self.error_tau_hours),
            "refreshed_columns": list(self.refreshed_columns),
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        noise_desc = ", ".join(f"{k}={v:.4g}" for k, v in self.noise_sd.items())
        lines = [
            f"SIMEX EIV Debiasing (mode={self.noise_mode}, extrapolant={self.extrapolant}, trend={self.trend_estimator})",
            f"  Perturbed covariates    : {noise_desc}",
        ]
        if self.refreshed_columns:
            lines.append(f"  Refreshed derived cols  : {', '.join(self.refreshed_columns)}")
        lines.extend(
            [
                f"  Naive trend             : {self.trend_naive_per_year:+.4g} /yr",
                f"  SIMEX-debiased trend    : {self.trend_simex_per_year:+.4g} /yr (Monte Carlo SE {self.trend_simex_se_per_year:.4g} /yr) (linear extrapolant: {self.trend_simex_linear_per_year:+.4g} /yr)",
                f"  Exported series trend   : {self.trajectory_trend_per_year:+.4g} /yr",
                f"  EIV bias correction     : {self.trend_correction_per_year:+.4g} /yr (attenuation ratio={self.attenuation_ratio:.3f})",
                f"  Meteorological removal (MRF): naive={100.0 * self.mrf_naive:.1f}% -> SIMEX={100.0 * self.mrf_simex:.1f}%",
            ]
        )
        if self.warnings:
            lines.append("  Warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def _trend_slope_per_year(series: pd.Series, estimator: str) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 10:
        return float("nan")
    if estimator == "theil_sen":
        return _safe_theil_sen_per_year(clean)
    if estimator == "ols":
        dates = pd.DatetimeIndex(clean.index)
        t_yr = (dates - dates[0]).total_seconds().to_numpy(dtype=np.float64) / (86400.0 * 365.25)
        t_c, y = t_yr - float(np.mean(t_yr)), clean.to_numpy(dtype=np.float64)
        denom = float(np.dot(t_c, t_c))
        return float("nan") if denom <= 1e-12 else float(np.dot(t_c, y - float(np.mean(y))) / denom)
    raise ConfigError(f"`trend_estimator` must be 'theil_sen' or 'ols', got {estimator!r}.")


def _poly_extrapolate_weights(lambdas: np.ndarray, degree: int) -> np.ndarray:
    X = np.vstack([lambdas**d for d in range(degree + 1)]).T
    return np.array([(-1.0) ** d for d in range(degree + 1)], dtype=np.float64) @ np.linalg.pinv(X)


def _rational_extrapolate(
    lambdas: np.ndarray, values: np.ndarray, ses: np.ndarray
) -> tuple[np.ndarray, float, bool]:
    from scipy.optimize import least_squares

    w_q = _poly_extrapolate_weights(lambdas, min(2, len(lambdas) - 1))
    q_val, q_se = float(w_q @ values), float(np.sqrt(np.sum((w_q * ses) ** 2)))
    if len(lambdas) < 4 or not np.all(np.isfinite(values)):
        return w_q, q_se, False
    y0, y_end = float(values[0]), float(values[-1])
    span = y_end - y0
    if abs(span) <= 1e-12:
        return w_q, q_se, False
    p0 = np.array([y_end + 0.5 * span, -1.5 * span, 2.0], dtype=np.float64)
    try:
        opt = least_squares(
            lambda p: (p[0] + p[1] / (p[2] + lambdas)) - values,
            p0,
            bounds=([-np.inf, -np.inf, 1.05], [np.inf, np.inf, 50.0]),
            max_nfev=400,
        )
    except Exception:
        return w_q, q_se, False
    if not opt.success:
        return w_q, q_se, False
    a_hat, b_hat, c_hat = (float(v) for v in opt.x)
    X_q = np.vstack([lambdas**d for d in range(3)]).T
    rss_q = float(np.sum((X_q @ (np.linalg.pinv(X_q) @ values) - values) ** 2))
    if float(np.sum(opt.fun**2)) > max(rss_q * 1.5, 1e-12) and rss_q > 0.0:
        return w_q, q_se, False
    theta_rat = a_hat + b_hat / (c_hat - 1.0)
    if not np.isfinite(theta_rat) or abs(theta_rat - y0) > 6.0 * max(abs(q_val - y0), abs(span)):
        return w_q, q_se, False
    J = opt.jac
    grad = np.array([1.0, 1.0 / (c_hat - 1.0), -b_hat / ((c_hat - 1.0) ** 2)], dtype=np.float64)
    inv_jtj = np.linalg.pinv(J.T @ J)
    cov_p = inv_jtj @ (J.T @ np.diag(ses**2) @ J) @ inv_jtj
    design = np.column_stack((np.ones(len(lambdas)), 1.0 / (c_hat + lambdas)))
    weights = np.array([1.0, 1.0 / (c_hat - 1.0)]) @ np.linalg.pinv(design)
    return weights, float(np.sqrt(np.maximum(0.0, grad @ cov_p @ grad))), True


def _estimate_ensemble_noise_sd(df: pd.DataFrame, cols: Sequence[str], *, noise_mode: str) -> float:
    use = [c for c in cols if c in df.columns]
    if len(use) < 2:
        raise ConfigError("`reanalysis_cols` needs at least 2 replicate columns to estimate noise.")
    mat = df[use].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    ok = np.all(np.isfinite(mat), axis=1) & (
        np.all(mat > 0.0, axis=1) if noise_mode == "multiplicative" else True
    )
    mat_use = np.log(mat[ok]) if noise_mode == "multiplicative" else mat[ok]
    if len(mat_use) < 10:
        raise DataError(
            "Need at least 10 complete rows across `reanalysis_cols` to estimate noise."
        )
    return float(np.sqrt(max(0.0, float(np.mean(np.var(mat_use, axis=1, ddof=1))))))


_WS_NAMES: tuple[str, ...] = ("ws", "wind_speed")
_BLH_NAMES: tuple[str, ...] = ("blh", "pblh")
_USTAR_NAMES: tuple[str, ...] = ("u_star", "ustar", "friction_velocity")
_NON_KINEMATIC_MET_NAMES: tuple[str, ...] = (
    "t2m",
    "temp",
    "temperature",
    "air_temp",
    "rh",
    "relative_humidity",
    "d2m",
    "dewpoint",
    "sp",
    "surface_pressure",
    "pressure",
    "ssrd",
    "solar_radiation",
    "tp",
    "precip",
    "precipitation",
)


def _num(frame: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float64)


def _same_values(a: np.ndarray, b: np.ndarray) -> bool:
    """Equal finite masks and values equal to a relative 1e-6."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    fin_a, fin_b = np.isfinite(a), np.isfinite(b)
    if a.shape != b.shape or not np.array_equal(fin_a, fin_b):
        return False
    if not np.any(fin_a):
        return True
    scale = max(float(np.max(np.abs(a[fin_a]))), 1e-12)
    return bool(np.allclose(a[fin_a], b[fin_a], rtol=1e-6, atol=1e-9 * scale))


def _plan_physics_refresh(
    work: pd.DataFrame, noisy_vars: Sequence[str], relevant: Sequence[str] | None
) -> tuple[Callable[[pd.DataFrame], None], list[str], list[str]]:
    """Plan how SIMEX rebuilds derived physics columns from perturbed inputs.

    A derived column (``ventilation_coef``, ``mechanical_mixing_scale``, ``u_wind`` /
    ``v_wind``, ``stagnation_memory``, ``shear_stability_proxy``) is rebuilt only from
    inputs that reproduce its stored values on the unperturbed table, so the perturbed
    table at zero noise equals the original one. The inputs are found among the usual
    column names and the perturbed columns, so a BLH column named e.g. ``pbl_height``
    is recognised by ``ventilation_coef = ws * pbl_height``. ``relevant`` limits the
    check to the columns the estimator reads (``None``: every column).

    Returns ``(apply, refreshed_columns, warnings)``. Raises ``ConfigError`` when a
    relevant derived column depends on a perturbed column by its usual name but cannot
    be reproduced (built with other parameters, per site, or edited): left frozen it
    would absorb the signal SIMEX perturbs, rebuilt with defaults it would differ from
    the original at zero noise.
    """
    cols = set(work.columns)
    noisy = [str(v) for v in noisy_vars]
    keep = set(relevant) if relevant is not None else cols

    def cands(names: Sequence[str]) -> list[str]:
        return [c for c in names if c in cols] + [v for v in noisy if v not in names]

    def vent(f: pd.DataFrame, w: str, b: str) -> dict[str, np.ndarray]:
        return {"ventilation_coef": _num(f, w) * _num(f, b)}

    def mms(f: pd.DataFrame, u: str, b: str) -> dict[str, np.ndarray]:
        return {
            "mechanical_mixing_scale": np.maximum(_num(f, u), 0.0) * np.maximum(_num(f, b), 0.0)
        }

    def uv(f: pd.DataFrame, w: str, d: str) -> dict[str, np.ndarray]:
        u, v = wind_to_uv(_num(f, w), _num(f, d), convention="meteorological")
        return {
            "u_wind": np.asarray(u, dtype=np.float64),
            "v_wind": np.asarray(v, dtype=np.float64),
        }

    def mem(f: pd.DataFrame, b: str, w: str | None) -> dict[str, np.ndarray]:
        out = add_met_physics_features(
            f,
            ws_col=w,
            wd_col=None,
            blh_col=b,
            temp_col=None,
            rh_col=None,
            dewpoint_col=None,
            ssrd_col=None,
            precip_col=None,
            include_memory=True,
        )
        return {"stagnation_memory": out["stagnation_memory"].to_numpy(dtype=np.float64)}

    def ssp(f: pd.DataFrame, w: str) -> dict[str, np.ndarray]:
        cr, wv = _num(f, "nocturnal_cooling_rate"), np.maximum(_num(f, w), 0.0)
        ok = np.isfinite(cr) & np.isfinite(wv)
        return {
            "shear_stability_proxy": np.where(ok, np.maximum(0.0, cr) / (wv * wv + 0.5), np.nan)
        }

    # (outputs, builder, role names, candidate inputs per role)
    specs: list[
        tuple[
            tuple[str, ...],
            Callable[..., dict[str, np.ndarray]],
            tuple[str, ...],
            list[list[Any]],
        ]
    ] = [
        (
            ("ventilation_coef",),
            vent,
            ("ws", "blh"),
            [cands(_WS_NAMES), cands(_BLH_NAMES)],
        ),
        (
            ("mechanical_mixing_scale",),
            mms,
            ("ustar", "blh"),
            [cands(_USTAR_NAMES), cands(_BLH_NAMES)],
        ),
        (("u_wind", "v_wind"), uv, ("ws", "wd"), [cands(_WS_NAMES), cands(("wd",))]),
        (
            ("stagnation_memory",),
            mem,
            ("blh", "ws"),
            [cands(_BLH_NAMES), [*cands(_WS_NAMES), None]],
        ),
    ]
    if "nocturnal_cooling_rate" in cols:
        specs.append((("shear_stability_proxy",), ssp, ("ws",), [cands(_WS_NAMES)]))

    from itertools import product

    role_cols: dict[str, set[str]] = {
        "ws": {c for c in _WS_NAMES if c in cols},
        "blh": {c for c in _BLH_NAMES if c in cols},
        "ustar": {c for c in _USTAR_NAMES if c in cols},
        "wd": {"wd"} & cols,
    }
    refreshers: list[tuple[Callable[..., dict[str, np.ndarray]], tuple[Any, ...], list[str]]] = []
    identified: set[str] = set()
    unbuildable: list[tuple[str, tuple[str, ...]]] = []
    for out_cols, builder, role_names, roles in specs:
        present_outs = [c for c in out_cols if c in cols]
        if not present_outs:
            continue
        is_relevant = bool(set(present_outs) & keep)
        match: tuple[Any, ...] | None = None
        for combo in product(*roles):
            named = [c for c in combo if c is not None]
            if len(set(named)) < len(named):
                continue
            built = builder(work, *combo)
            if all(_same_values(built[c], _num(work, c)) for c in present_outs):
                match = combo
                break
        if match is None:
            if is_relevant:
                for c in present_outs:
                    if c in keep:
                        unbuildable.append((c, role_names))
            continue
        for r_name, col in zip(role_names, match, strict=True):
            if col is not None:
                col_s = str(col)
                identified.add(col_s)
                role_cols[r_name].add(col_s)
        if is_relevant and (set(noisy) & {str(c) for c in match if c is not None}):
            refreshers.append((builder, match, present_outs))

    # Bulk Richardson scales as 1 / (ws^2 + 0.25): its stored value is updated by the ratio,
    # which is the identity at zero noise.
    ri_ws = next(
        (v for v in noisy if v in role_cols["ws"]),
        next((c for c in _WS_NAMES if c in cols), None),
    )
    use_ri = (
        "bulk_richardson" in cols
        and "bulk_richardson" in keep
        and ri_ws is not None
        and ri_ws in noisy
    )

    errors = [
        c
        for c, r_names in unbuildable
        if set(noisy) & set().union(*(role_cols[r] for r in r_names))
    ]
    if errors:
        raise ConfigError(
            f"SIMEX cannot rebuild {errors} from the perturbed columns {noisy}: the stored values "
            "do not match how SIMEX would recompute them (for example stagnation_memory built "
            "with a non-default residence_tau_hours or per site). Left frozen they would absorb "
            "the error SIMEX adds; pass `derive_fn` to rebuild them, or leave them out."
        )
    known_kinematic = set().union(*role_cols.values())
    unknown = [
        v
        for v in noisy
        if v not in identified and v not in known_kinematic and v not in _NON_KINEMATIC_MET_NAMES
    ]
    warn = (
        [
            f"Could not tell whether {[c for c, _ in unbuildable]} depend on {unknown}; if they do, "
            "pass `derive_fn` to rebuild them from the perturbed columns."
        ]
        if unbuildable and unknown
        else []
    )
    refreshed = [c for _, _, outs in refreshers for c in outs if c in keep] + (
        ["bulk_richardson"] if use_ri else []
    )

    def apply(df_pert: pd.DataFrame) -> None:
        for builder, combo, outs in refreshers:
            built = builder(df_pert, *combo)
            for c in outs:
                df_pert[c] = built[c]
        if use_ri and ri_ws is not None:
            w_old = np.maximum(_num(work, ri_ws), 0.0)
            w_new = np.maximum(_num(df_pert, ri_ws), 0.0)
            df_pert["bulk_richardson"] = _num(work, "bulk_richardson") * (
                (w_old * w_old + 0.25) / (w_new * w_new + 0.25)
            )

    return apply, refreshed, warn


def _generate_unit_ar1_noise(
    rng: np.random.Generator,
    n: int,
    dt_hours: np.ndarray | None,
    *,
    error_autocorr: float = 0.0,
    error_tau_hours: float | None = None,
) -> np.ndarray:
    """Draw unit-variance stationary Gaussian noise with optional AR(1)/OU persistence."""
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
    else:
        rho = float(np.clip(error_autocorr, 0.0, 0.995))
        if dt_hours is not None and len(dt_hours) == n:
            fin_dt = dt_hours[np.isfinite(dt_hours) & (dt_hours > 0.0)]
            med_dt = float(np.median(fin_dt)) if fin_dt.size > 0 else 1.0
            ratio = np.where(
                np.isfinite(dt_hours) & (dt_hours > 0.0), dt_hours / max(med_dt, 1e-6), np.inf
            )
            phi = np.where(np.isfinite(ratio), np.power(rho, ratio), 0.0)
        else:
            phi = np.full(n, rho, dtype=np.float64)
    phi = np.clip(phi, 0.0, 0.995)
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
    derive_fn: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
) -> SimexResult:
    """Model-agnostic SIMEX EIV debiasing supporting multiplicative/additive and AR(1)/OU errors.

    Columns derived from a perturbed column must be perturbed with it, or the
    estimator reads the error-free copy and the correction vanishes. SIMEX rebuilds
    ``ventilation_coef``, ``mechanical_mixing_scale``, ``u_wind`` / ``v_wind``,
    ``stagnation_memory``, ``shear_stability_proxy`` and ``bulk_richardson`` from
    the inputs that reproduce their stored values, found among the usual names and
    the perturbed columns. A derived column the estimator reads that depends on a
    perturbed column but cannot be reproduced (built with other parameters or per
    site) raises ``ConfigError``. ``derive_fn`` takes over: it receives each
    perturbed table and returns it with the derived columns rebuilt, and it must
    return the original table unchanged when given it. Either way the perturbed
    table at zero noise equals the original, so SIMEX at vanishing noise returns
    the naive estimate. ``refreshed_columns`` lists what was rebuilt.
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
    if missing_cov := [c for c in cov_list if c not in work.columns and not _is_time_feature(c)]:
        raise DataError(f"Missing covariate columns: {missing_cov}.")

    resolved_sd: dict[str, float] = {}
    for k, v in (noise_sd or {}).items():
        if k not in work.columns:
            raise DataError(f"Noisy covariate {k!r} not found in DataFrame.")
        if float(v) < 0.0:
            raise ConfigError(f"`noise_sd[{k!r}]` must be non-negative, got {v!r}.")
        if float(v) > 0.0:
            resolved_sd[str(k)] = float(v)
    for var, rep_cols in (reanalysis_cols or {}).items():
        if var not in work.columns:
            raise DataError(f"Target noisy column {var!r} not found in DataFrame.")
        if (
            var not in resolved_sd
            and (est_sd := _estimate_ensemble_noise_sd(work, rep_cols, noise_mode=noise_mode)) > 0.0
        ):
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
    n_pairs = max(1, (int(n_sim) + 1) // 2)
    n_sim_eff = 2 * n_pairs

    dates = pd.DatetimeIndex(work["date"], name="date")
    y_obs = pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=np.float64)
    met_only = [c for c in cov_list if not _is_time_feature(c) and c in work.columns]
    X_met_obs = (
        work[met_only].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if met_only
        else np.empty((len(work), 0))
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

    raw_mult = np.where(
        np.isin(dates.hour.to_numpy(), list({int(h) % 24 for h in night_hours})),
        float(diurnal_night_multiplier),
        1.0,
    )
    diurnal_scale = raw_mult / max(float(np.sqrt(np.mean(raw_mult * raw_mult))), 1e-12)

    user_cores: int | None = int(n_cores) if (n_cores is not None and int(n_cores) > 0) else None
    total_cores = user_cores if user_cores is not None else available_cores()
    total_replicates = int(n_sim_eff) * max(1, int(lam_arr.size - 1))

    deweather_accepts_cores = False
    if deweather_fn is not None:
        try:
            deweather_accepts_cores = "n_cores" in inspect.signature(deweather_fn).parameters
        except (TypeError, ValueError):
            deweather_accepts_cores = False

    # Parallelise independent SIMEX replicates across isolated worker processes (`joblib`/loky)
    # rather than threads: `flaml.tune` mutates module-global `_runner`/`_running_trial` state and
    # raises `StopIteration` if called concurrently across threads, and isolated processes avoid
    # CPython GIL and multi-thread `libomp` contention. Opaque `deweather_fn` callbacks that do not
    # accept `n_cores` stay serial so we neither oversubscribe cores nor break unpicklable closures.
    can_parallel_reps = deweather_fn is None or deweather_accepts_cores
    if can_parallel_reps and total_cores >= 4 and total_replicates >= 2:
        sim_workers = min(total_replicates, 4 if total_cores >= 8 else 2)
        inner_cores: int | None = max(1, total_cores // sim_workers)
    else:
        sim_workers = 1
        inner_cores = user_cores

    def _run_one(
        df_in: pd.DataFrame, rep_seed: int, rep_cores: int | None = inner_cores
    ) -> np.ndarray:
        if deweather_fn is not None:
            s = (
                deweather_fn(df_in, n_cores=rep_cores)
                if deweather_accepts_cores
                else deweather_fn(df_in)
            )
            if isinstance(s, pd.DataFrame):
                s = s["normalised" if "normalised" in s.columns else str(s.columns[0])]
            return pd.to_numeric(
                s.reindex(dates) if isinstance(s.index, pd.DatetimeIndex) else s, errors="coerce"
            ).to_numpy(dtype=np.float64)
        if method == "world_model":
            from ..world_model.latent_wm import WorldModelConfig, fit_world_model

            wm_kw = {"seed": int(rep_seed), "ar_persistence": False, **(model_config or {})}
            wm = fit_world_model(df_in, [target], met_only, config=WorldModelConfig(**wm_kw))
            return pd.to_numeric(
                wm.normalise(df_in, paired=bool(paired), method="auto")
                .to_normet_frame(target)
                .reindex(dates)["normalised"],
                errors="coerce",
            ).to_numpy(dtype=np.float64)
        if method == "dml":
            res = dml_normalise(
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
                n_cores=rep_cores,
                compute_oof_metrics=False,
            ).normalised.reindex(dates)
            return pd.to_numeric(
                res["paired" if (paired and "paired" in res.columns) else "normalised"],
                errors="coerce",
            ).to_numpy(dtype=np.float64)
        from ..model.train import build_model
        from ..utils.prepare import add_date_variables, process_date

        work_std = df_in.copy()
        if any(c not in work_std.columns for c in ("date_unix", "day_julian", "weekday", "hour")):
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
            n_cores=rep_cores,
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
            n_cores=rep_cores,
        ).reindex(dates)
        return pd.to_numeric(
            res["paired" if (paired and "paired" in res.columns) else "normalised"], errors="coerce"
        ).to_numpy(dtype=np.float64)

    def _mrf_of(y_norm: np.ndarray) -> float:
        if (
            not np.isfinite(r2_obs)
            or r2_obs <= 1e-6
            or not met_only
            or int((ok_n := ok_met & np.isfinite(y_norm)).sum()) < 20
        ):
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

    refresh_warn: list[str] = []
    if derive_fn is not None:
        check = derive_fn(work.copy())
        if not isinstance(check, pd.DataFrame) or len(check) != len(work):
            raise ConfigError("`derive_fn` must return a DataFrame with the rows it was given.")
        check = check.reset_index(drop=True)
        changed = [
            str(c)
            for c in check.columns
            if c in work.columns
            and pd.api.types.is_numeric_dtype(work[c])
            and pd.api.types.is_numeric_dtype(check[c])
            and not _same_values(_num(check, c), _num(work, c))
        ]
        if changed:
            raise ConfigError(
                f"`derive_fn` changes {changed} on the unperturbed table, so SIMEX at zero noise "
                "would not return the naive estimate; it must rebuild them as they were built."
            )
        probe = work.copy()
        for nv in noisy_vars:
            probe[nv] = (
                np.maximum(base_vals[nv], 1e-6) * np.exp(0.1)
                if noise_mode == "multiplicative"
                else base_vals[nv] + max(float(resolved_sd[nv]), 0.1)
            )
        probed = derive_fn(probe)
        if not isinstance(probed, pd.DataFrame) or len(probed) != len(work):
            raise ConfigError("`derive_fn` must return a DataFrame with the rows it was given.")
        probed = probed.reset_index(drop=True)
        refreshed_cols = [
            str(c)
            for c in probed.columns
            if c in work.columns
            and c not in noisy_vars
            and pd.api.types.is_numeric_dtype(work[c])
            and pd.api.types.is_numeric_dtype(probed[c])
            and not _same_values(_num(probed, c), _num(work, c))
        ]
    else:
        relevant = None if deweather_fn is not None else [c for c in cov_list if c in work.columns]
        apply_refresh, refreshed_cols, refresh_warn = _plan_physics_refresh(
            work, noisy_vars, relevant
        )

    is_stochastic_est = deweather_fn is None and (
        method in ("standard", "dml")
        or (
            method == "world_model"
            and (
                str((model_config or {}).get("backend", "separable")) == "torch"
                or str((model_config or {}).get("met_head", "gam")) == "tree"
            )
        )
    )

    def _eval_rep(
        df_t: pd.DataFrame, r_seed: int, cap_blas: bool = False
    ) -> tuple[np.ndarray, float, float]:
        if cap_blas and inner_cores is not None:
            c_str = str(inner_cores)
            for ev in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            ):
                os.environ[ev] = c_str
        y_t = _run_one(df_t, r_seed, inner_cores)
        return (
            y_t,
            _trend_slope_per_year(pd.Series(y_t, index=dates), trend_estimator),
            _mrf_of(y_t),
        )

    def _dispatch_reps(
        tasks: list[tuple[pd.DataFrame, int]],
    ) -> list[tuple[np.ndarray, float, float]]:
        if sim_workers <= 1 or len(tasks) <= 1:
            return [_eval_rep(df_t, r_s, False) for df_t, r_s in tasks]
        from joblib import Parallel, delayed

        n_w = min(sim_workers, len(tasks))
        try:
            return list(
                Parallel(n_jobs=n_w, prefer="processes")(
                    delayed(_eval_rep)(df_t, r_s, True) for df_t, r_s in tasks
                )
            )
        except Exception as exc:
            # Fall back cleanly to serial execution ONLY if a custom `deweather_fn` closure cannot be pickled;
            # genuine estimator / data exceptions must always propagate.
            if deweather_fn is not None and "pickle" in f"{type(exc).__name__} {exc}".lower():
                return [_eval_rep(df_t, r_s, False) for df_t, r_s in tasks]
            raise

    mean_series_by_lam, curve_rows = [], []
    slopes_mean, slopes_se, mrf_mean = (
        np.empty(lam_arr.size),
        np.zeros(lam_arr.size),
        np.empty(lam_arr.size),
    )
    for idx_l, lam in enumerate(lam_arr):
        if lam == 0.0:
            if not is_stochastic_est:
                # Use `inner_cores` identically at lambda=0 and lambda>0 so thread-count-sensitive
                # histogram reductions / AutoML configs preserve the exact zero-noise SIMEX identity.
                y_base, s0, w0 = _eval_rep(work, int(seed), False)
                mean_series_by_lam.append(y_base)
                slopes_mean[idx_l], mrf_mean[idx_l] = s0, w0
                curve_rows.append(
                    {"lambda": 0.0, "n_sim": 1, "trend_per_year": s0, "trend_se": 0.0, "mrf": w0}
                )
            else:
                outs0 = _dispatch_reps([(work, int(seed) + r0_i) for r0_i in range(n_sim_eff)])
                rep_s0, rep_w0 = [], []
                acc_s0, acc_c0 = np.zeros(len(work)), np.zeros(len(work))
                for y_r0, sl0, mr0 in outs0:
                    fin_r0 = np.isfinite(y_r0)
                    acc_s0[fin_r0] += y_r0[fin_r0]
                    acc_c0[fin_r0] += 1.0
                    rep_s0.append(sl0)
                    rep_w0.append(mr0)
                y_base = np.where(acc_c0 > 0, acc_s0 / np.maximum(acc_c0, 1.0), np.nan)
                mean_series_by_lam.append(y_base)
                s0_arr = np.asarray(rep_s0, dtype=float)
                s0_fin = s0_arr[np.isfinite(s0_arr)]
                w0_fin = np.asarray(rep_w0, dtype=float)[np.isfinite(rep_w0)]
                s0 = float(np.mean(s0_fin)) if s0_fin.size else float("nan")
                se0 = (
                    float(np.std(s0_fin, ddof=1) / np.sqrt(s0_fin.size))
                    if s0_fin.size >= 2
                    else 0.0
                )
                w0 = float(np.mean(w0_fin)) if w0_fin.size else float("nan")
                slopes_mean[idx_l], slopes_se[idx_l], mrf_mean[idx_l] = s0, se0, w0
                curve_rows.append(
                    {
                        "lambda": 0.0,
                        "n_sim": int(n_sim_eff),
                        "trend_per_year": s0,
                        "trend_se": se0,
                        "mrf": w0,
                    }
                )
            continue
        sqrt_lam = float(np.sqrt(lam))
        rep_slopes, rep_mrfs = [], []
        acc_s, acc_c = np.zeros(len(work)), np.zeros(len(work))
        # Batch perturbed DataFrames in waves of at most `max(2, 2 * sim_workers)` so large `n_sim`
        # runs cap memory at O(sim_workers) instead of holding all `n_sim_eff` DataFrames in RAM.
        batch_cap = max(2, 2 * sim_workers)
        tasks_batch: list[tuple[pd.DataFrame, int]] = []
        for p_i in range(n_pairs):
            z_draws = {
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
                    step = sign * sqrt_lam * resolved_sd[nv] * diurnal_scale * z_draws[nv]
                    df_pert[nv] = (
                        np.maximum(base_vals[nv], 1e-6) * np.exp(np.clip(step, -4.0, 4.0))
                        if noise_mode == "multiplicative"
                        else base_vals[nv] + step
                    )
                if derive_fn is not None:
                    df_pert = derive_fn(df_pert).reset_index(drop=True)
                else:
                    apply_refresh(df_pert)
                tasks_batch.append((df_pert, int(seed) + 1000 * idx_l + 2 * p_i + sign_i + 1))
            if len(tasks_batch) >= batch_cap or p_i == n_pairs - 1:
                for y_rep, sl_r, mr_r in _dispatch_reps(tasks_batch):
                    fin_r = np.isfinite(y_rep)
                    acc_s[fin_r] += y_rep[fin_r]
                    acc_c[fin_r] += 1.0
                    rep_slopes.append(sl_r)
                    rep_mrfs.append(mr_r)
                tasks_batch.clear()
        mean_series_by_lam.append(np.where(acc_c > 0, acc_s / np.maximum(acc_c, 1.0), np.nan))
        pair_means = np.asarray(rep_slopes, dtype=float).reshape(-1, 2).mean(axis=1)
        sl_fin = pair_means[np.isfinite(pair_means)]
        mrf_fin = np.asarray(rep_mrfs, dtype=np.float64)[np.isfinite(rep_mrfs)]
        mu_s = float(np.mean(sl_fin)) if sl_fin.size else float("nan")
        se_s = (
            float(np.std(sl_fin, ddof=1) / np.sqrt(sl_fin.size))
            if sl_fin.size >= 2
            else float("nan")
        )
        mu_w = float(np.mean(mrf_fin)) if mrf_fin.size else float("nan")
        slopes_mean[idx_l], slopes_se[idx_l], mrf_mean[idx_l] = mu_s, se_s, mu_w
        curve_rows.append(
            {
                "lambda": float(lam),
                "n_sim": int(n_sim_eff),
                "trend_per_year": mu_s,
                "trend_se": se_s,
                "mrf": mu_w,
            }
        )

    linear_weights = _poly_extrapolate_weights(lam_arr, 1)
    trend_naive, trend_lin = float(slopes_mean[0]), float(linear_weights @ slopes_mean)
    if extrapolant == "rational":
        weights, trend_se, used_rat = _rational_extrapolate(lam_arr, slopes_mean, slopes_se)
        used_extrap = "rational" if used_rat else "quadratic"
    else:
        weights = (
            linear_weights if extrapolant == "linear" else _poly_extrapolate_weights(lam_arr, 2)
        )
        trend_se = float(np.sqrt(np.sum((weights * slopes_se) ** 2)))
        used_extrap = extrapolant
    trend_simex = float(weights @ slopes_mean)

    trend_corr = float(trend_simex - trend_naive)
    att_ratio = (
        float(trend_naive / trend_simex)
        if (np.isfinite(trend_simex) and abs(trend_simex) > 1e-12)
        else float("nan")
    )
    mrf_naive = float(mrf_mean[0])
    mrf_simex = (
        float(np.clip(float(weights @ mrf_mean), -1.0, 1.0))
        if np.all(np.isfinite(mrf_mean))
        else float("nan")
    )
    y_simex = weights @ np.vstack(mean_series_by_lam)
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

    warn_list: list[str] = list(refresh_warn)
    if (
        np.isfinite(trend_corr)
        and np.isfinite(trend_naive)
        and abs(trend_corr) > 0.25 * max(abs(trend_naive), 1e-6)
    ):
        warn_list.append(
            f"Substantial EIV trend correction ({trend_corr:+.4g}/yr vs naive {trend_naive:+.4g}/yr): measurement error noticeably biases the naive trend."
        )
    if (
        used_extrap == "quadratic"
        and np.isfinite(trend_simex)
        and np.isfinite(trend_lin)
        and abs(trend_simex - trend_lin) > max(0.5 * abs(trend_corr), 2.0 * max(trend_se, 1e-6))
    ):
        warn_list.append(
            "Quadratic and linear SIMEX extrapolants diverge noticeably; verify `noise_sd` or increase `n_sim`."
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
        trajectory_trend_per_year=_trend_slope_per_year(out_df["normalised"], trend_estimator),
        trend_correction_per_year=trend_corr,
        attenuation_ratio=att_ratio,
        mrf_naive=mrf_naive,
        mrf_simex=mrf_simex,
        warnings=warn_list,
        error_autocorr=float(error_autocorr),
        error_tau_hours=None if error_tau_hours is None else float(error_tau_hours),
        refreshed_columns=list(refreshed_cols),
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

    def to_dict(self) -> dict[str, Any]:
        f_keys = (
            "trend_full_per_year",
            "trend_day_anchor_per_year",
            "trend_night_per_year",
            "trend_night_minus_day_per_year",
            "trend_diff_se_per_year",
            "trend_diff_p_value",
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
            "severity": self.severity,
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        lines = [
            f"Diurnal Well-Mixed Layer EIV Audit (n={self.n_obs}, day={self.n_day}, night={self.n_night})",
            f"  Trends (Theil-Sen)      : full={self.trend_full_per_year:+.4g}/yr, afternoon anchor={self.trend_day_anchor_per_year:+.4g}/yr, night={self.trend_night_per_year:+.4g}/yr",
            f"  Paired night−day drift  : {self.trend_night_minus_day_per_year:+.4g} ± {self.trend_diff_se_per_year:.4g} /yr (p={self.trend_diff_p_value:.4g})",
            f"  Stability-proxy R² leak : day={100.0 * self.day_proxy_leakage_r2:.1f}% vs. night={100.0 * self.night_proxy_leakage_r2:.1f}% (ratio={self.leakage_ratio_night_over_day:.2f}x)",
            f"  Stagnation–divergence r : {self.stagnation_divergence_spearman:+.3f} (p={self.stagnation_divergence_p_value:.4g})",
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
    """Audit nocturnal boundary-layer EIV leakage without external soundings."""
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

    from scipy import stats as sp_stats

    if len(daily_df) >= 15:
        civil_dates = pd.DatetimeIndex(daily_df.index).tz_localize(None)
        days = (civil_dates - civil_dates[0]).days.to_numpy()
        diff_vals = daily_df["night_minus_day"].to_numpy(dtype=float)
        if len(days) == int(days[-1] - days[0]) + 1:
            slope_day, se_day, df_t = low_frequency_slope(diff_vals)
            diff_trend_yr, diff_se_yr = slope_day * 365.25, se_day * 365.25
            diff_p = (
                float(2.0 * sp_stats.t.sf(abs(diff_trend_yr / diff_se_yr), df=max(1, df_t)))
                if (np.isfinite(diff_se_yr) and diff_se_yr > 1e-12 and df_t >= 1)
                else float("nan")
            )
        else:
            slope_day, se_day, lags_nw = newey_west_se_slope(
                diff_vals, days=days, bandwidth="andrews"
            )
            diff_trend_yr, diff_se_yr = slope_day * 365.25, se_day * 365.25
            df_eff = max(2, int(len(days) // max(1, lags_nw + 1)))
            diff_p = (
                float(2.0 * sp_stats.t.sf(abs(diff_trend_yr / diff_se_yr), df=df_eff))
                if (np.isfinite(diff_se_yr) and diff_se_yr > 1e-12)
                else float("nan")
            )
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
    if stag_components and not daily_df.empty:
        daily_df["nocturnal_stagnation_index"] = (
            pd.concat(stag_components, axis=1).mean(axis=1).reindex(daily_df.index)
        )
        pair_ok = daily_df[["night_minus_day", "nocturnal_stagnation_index"]].dropna()
        if len(pair_ok) >= 12 and float(pair_ok["nocturnal_stagnation_index"].std()) > 1e-12:
            rank_x, rank_y = (
                sp_stats.rankdata(pair_ok[col])
                for col in ("nocturnal_stagnation_index", "night_minus_day")
            )
            if np.std(rank_y) > 0:
                rank_x = (rank_x - rank_x.mean()) / rank_x.std()
                rank_y = (rank_y - rank_y.mean()) / rank_y.std()
                pair_civil = pd.DatetimeIndex(pair_ok.index).tz_localize(None)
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

    sig_drift = bool(np.isfinite(diff_p) and diff_p < 0.05)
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
    if sig_drift:
        warn_list.append(
            f"Significant night−day deweathered trend divergence ({diff_trend_yr:+.4g}/yr, p={diff_p:.4g}): cross-check headline trend against afternoon well-mixed anchor ({trend_day:+.4g}/yr)."
        )
    if high_night_leak or mod_night_leak:
        warn_list.append(
            f"Elevated nocturnal stability-proxy leakage (night R²={100.0 * night_r2:.1f}% vs day R²={100.0 * day_r2:.1f}%): compare nocturnal emissions, chemistry and BLH measurement error."
        )
    if sig_stag:
        warn_list.append(
            f"Daily night−day deweathered anomaly correlates with nocturnal stagnation (Spearman r={stag_r:+.2f}, p={stag_p:.4g}): add independent stability proxies (include_stability=True), run calibrate_met_errors(), or debias with simex_deweather()."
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
# 4. Zero-sonde Latent Multi-Proxy BLH State-Space Fusion (RTS Kalman)
# ---------------------------------------------------------------------------


@dataclass
class LatentBLHResult:
    """Output of :func:`fuse_latent_blh`."""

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
        f_keys = (
            "proxy_r2_oof",
            "estimated_day_noise_sd",
            "estimated_night_noise_sd",
            "estimated_signal_sd",
            "kalman_weight_day",
            "kalman_weight_night",
            "kalman_tau_hours",
        )
        return {
            "blh_col": self.blh_col,
            "output_col": self.output_col,
            "proxy_iv_col": self.proxy_iv_col,
            "latent_sd_col": self.latent_sd_col,
            "proxy_cols": list(self.proxy_cols),
            "model_type": self.model_type,
            **{k: float(getattr(self, k)) for k in f_keys},
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        lines = [
            f"Latent Multi-Proxy BLH Fusion ({self.blh_col} -> {self.output_col}, model={self.model_type}, tau={self.kalman_tau_hours:.1f}h)",
            f"  Independent proxies ({len(self.proxy_cols)}): {', '.join(self.proxy_cols)}",
            f"  Proxy IV OOF R² (log)   : {100.0 * self.proxy_r2_oof:.1f}%",
            f"  Model-implied log-BLH noise SD   : day={self.estimated_day_noise_sd:.3f}, night={self.estimated_night_noise_sd:.3f} (signal={self.estimated_signal_sd:.3f})",
            f"  Mean Kalman gain (re)   : day={self.kalman_weight_day:.2f} vs. night={self.kalman_weight_night:.2f}",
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
    """Exact 1D Rauch-Tung-Striebel Kalman smoother (with Safe-Rust acceleration)."""
    n, sig_v = len(r_obs), max(float(signal_var), 1e-8)
    from ..core.rust_accel import load_rust

    if (rs := load_rust()) is not None and n > 0:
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
        gains, p_prev = np.zeros(n, dtype=np.float64), sig_v
        for t in range(n):
            p_p = sig_v if t == 0 else max(phis[t] * phis[t] * p_prev + q_vars[t], 1e-12)
            r_t = float(obs_var[t])
            if np.isfinite(r_obs[t]) and np.isfinite(r_t) and r_t > 0.0:
                gains[t] = p_p / (p_p + r_t)
                p_prev = max((1.0 - gains[t]) * p_p, 1e-12)
            else:
                p_prev = p_p
        return np.asarray(a_sm, dtype=np.float64), np.asarray(p_sm, dtype=np.float64), gains

    a_pred, p_pred = np.zeros(n), np.full(n, sig_v)
    a_filt, p_filt = np.zeros(n), np.full(n, sig_v)
    gains, phis = np.zeros(n), np.zeros(n)
    for t in range(n):
        if t == 0 or tau_hours <= 0.0:
            phi_t, a_p, p_p = 0.0, 0.0, sig_v
        else:
            dt = float(dt_hours[t])
            phi_t = (
                float(np.exp(-dt / float(tau_hours)))
                if (np.isfinite(dt) and 0.0 < dt <= 24.0)
                else 0.0
            )
            a_p = phi_t * a_filt[t - 1]
            p_p = max(
                (phi_t * phi_t) * p_filt[t - 1] + max(0.0, (1.0 - phi_t * phi_t) * sig_v), 1e-12
            )
        phis[t], a_pred[t], p_pred[t] = phi_t, a_p, p_p
        r_t = float(obs_var[t])
        if np.isfinite(r_obs[t]) and np.isfinite(r_t) and r_t > 0.0:
            k_t = p_p / (p_p + r_t)
            gains[t], a_filt[t], p_filt[t] = (
                k_t,
                a_p + k_t * (float(r_obs[t]) - a_p),
                max(1e-12, (1.0 - k_t) * p_p),
            )
        else:
            a_filt[t], p_filt[t] = a_p, p_p

    a_smooth, p_smooth = a_filt.copy(), p_filt.copy()
    for t in range(n - 2, -1, -1):
        if p_pred[t + 1] > 1e-15:
            j_t = (phis[t + 1] * p_filt[t]) / p_pred[t + 1]
            a_smooth[t] = a_filt[t] + j_t * (a_smooth[t + 1] - a_pred[t + 1])
            p_smooth[t] = max(1e-12, p_filt[t] + (j_t * j_t) * (p_smooth[t + 1] - p_pred[t + 1]))
    return a_smooth, p_smooth, gains


def _build_proxy_design_pair(
    raw_proxies: np.ndarray,
    cal_base: np.ndarray,
    h_s: np.ndarray,
    h_c: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    extra_cols: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build fold-standardised proxy design matrices without cross-fold mean/SD leakage."""
    raw_tr, raw_te = raw_proxies[tr_idx], raw_proxies[te_idx]
    mu = np.where(np.isfinite(m := np.nanmean(raw_tr, axis=0)), m, 0.0)
    sd = np.where(np.isfinite(s := np.nanstd(raw_tr, axis=0)) & (s > 1e-12), s, 1.0)
    Z_tr = np.where(np.isfinite(raw_tr), (raw_tr - mu[None, :]) / sd[None, :], 0.0)
    Z_te = np.where(np.isfinite(raw_te), (raw_te - mu[None, :]) / sd[None, :], 0.0)
    parts_tr = [
        cal_base[tr_idx],
        Z_tr,
        Z_tr * Z_tr,
        Z_tr * h_s[tr_idx, None],
        Z_tr * h_c[tr_idx, None],
    ]
    parts_te = [
        cal_base[te_idx],
        Z_te,
        Z_te * Z_te,
        Z_te * h_s[te_idx, None],
        Z_te * h_c[te_idx, None],
    ]
    if extra_cols is not None and extra_cols.shape[1] > 0:
        parts_tr.append(extra_cols[tr_idx])
        parts_te.append(extra_cols[te_idx])
    return np.hstack(parts_tr), np.hstack(parts_te)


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
    scale: str = "geometric",
    group_col: str | None = None,
    output_col: str | None = None,
    replace: bool = False,
    seed: int = DEFAULT_SEED,
) -> LatentBLHResult:
    """Zero-sonde latent BLH fusion combining cross-fitted stability proxies with an RTS Kalman smoother.

    Stage 1 predicts log-BLH out of fold from BLH-free surface stability proxies; stage 2
    splits the day and night proxy-residual variances under the assumption that unexplained
    true BLH variation has the same variance by day and night; stage 3 runs a 1-D RTS
    Kalman smoother on the unresolved anomaly ``a_t`` with observation model ``r_t = a_t + eta_t``.

    Assumptions and uncertainty limits:

    - Reanalysis error ``eta_t`` is modelled as temporally uncorrelated (white) noise, unlike
      the persistent AR(1)/OU errors allowed in :func:`simex_deweather`. When the surface
      proxies explain most of the nocturnal signal the nocturnal Kalman gain is near zero and
      error persistence scarcely matters; when substantial true variation sits outside the
      proxy span, persistent reanalysis errors are partly retained as apparent signal, reducing
      (though not reversing) the nocturnal variance reduction.
    - Any systematic diurnal bias ``E[eta_t | hour]`` is absorbed into the stage-1 proxy target
      and cannot be removed without external reference soundings (:func:`calibrate_met_errors`).
    - ``latent_sd`` reports the smoother's conditional posterior SD ``sqrt(P_{t|n})`` only: it
      omits stage-1 prediction uncertainty, variance-split error, and error persistence, so
      nominal intervals built from ``latent_sd`` alone under-cover. Vary ``day_noise_fraction``
      and ``night_noise_ratio`` to check sensitivity to the stage-2 variance split.
    """
    if model_type not in ("ridge", "lightgbm"):
        raise ConfigError(f"`model_type` must be 'ridge' or 'lightgbm', got {model_type!r}.")
    if scale not in ("geometric", "arithmetic", "harmonic"):
        raise ConfigError(
            f"`scale` must be 'geometric', 'arithmetic', or 'harmonic', got {scale!r}."
        )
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
    if group_col is not None and group_col not in work.columns:
        raise DataError(f"Group column {group_col!r} not found in DataFrame.")

    resolved_group = group_col
    auto_grouped = False
    if resolved_group is None and bool(work["date"].duplicated().any()):
        for cand_g in ("site", "site_id", "station", "station_id"):
            if cand_g in work.columns and not bool(work.duplicated([cand_g, "date"]).any()):
                resolved_group = cand_g
                auto_grouped = True
                break

    if resolved_group is not None:
        # Sort chronologically within each site group while preserving a clean mapping back to work.
        work["_orig_row_"] = np.arange(len(work), dtype=np.int64)
        work_sorted = work.sort_values([resolved_group, "date"], kind="mergesort").reset_index(
            drop=True
        )
        grp_vals = work_sorted[resolved_group].to_numpy()
        unique_grps = list(dict.fromkeys(grp_vals))
        blh_num = pd.to_numeric(work_sorted[blh_col], errors="coerce").to_numpy(dtype=np.float64)
        grp_slices = [np.flatnonzero(grp_vals == g) for g in unique_grps]
        if len(unique_grps) > 1 and all(
            int((np.isfinite(blh_num[idx_g]) & (blh_num[idx_g] > 0.0)).sum()) >= 30
            for idx_g in grp_slices
        ):
            # Independent per-site state-space fusion: zero cross-site leakage or level pooling.
            sub_results: list[tuple[np.ndarray, LatentBLHResult]] = []
            for idx_g in grp_slices:
                sub_df = work_sorted.iloc[idx_g].drop(columns=["_orig_row_"]).reset_index(drop=True)
                res_g = fuse_latent_blh(
                    sub_df,
                    blh_col=blh_col,
                    proxy_cols=proxy_cols,
                    ws_col=ws_col,
                    temp_col=temp_col,
                    floor=floor,
                    model_type=model_type,
                    n_cv_splits=n_cv_splits,
                    kalman_tau_hours=kalman_tau_hours,
                    day_noise_fraction=day_noise_fraction,
                    night_noise_ratio=night_noise_ratio,
                    day_hours=day_hours,
                    night_hours=night_hours,
                    scale=scale,
                    group_col=None,
                    output_col=output_col,
                    replace=replace,
                    seed=seed,
                )
                sub_results.append((idx_g, res_g))
            first_res = sub_results[0][1]
            out_col = first_res.output_col
            iv_col, sd_col = first_res.proxy_iv_col, first_res.latent_sd_col
            n_tot = len(work_sorted)
            fused_all = np.full(n_tot, np.nan, dtype=np.float64)
            iv_all = np.full(n_tot, np.nan, dtype=np.float64)
            sd_all = np.full(n_tot, np.nan, dtype=np.float64)
            weights_g = []
            for idx_g, res_g in sub_results:
                fused_all[idx_g] = res_g.df[out_col].to_numpy(dtype=np.float64)
                iv_all[idx_g] = res_g.df[iv_col].to_numpy(dtype=np.float64)
                sd_all[idx_g] = res_g.df[sd_col].to_numpy(dtype=np.float64)
                weights_g.append(float(len(idx_g)))
            w_arr = np.asarray(weights_g, dtype=np.float64)
            w_arr /= max(float(np.sum(w_arr)), 1.0)
            inv_order = np.argsort(work_sorted["_orig_row_"].to_numpy(dtype=np.int64))
            work_clean = work.drop(columns=["_orig_row_"])
            out_df, out_col = _write_calibrated_col(
                work_clean,
                blh_col,
                fused_all[inv_order],
                replace=replace,
                output_col=output_col,
                suffix="latent",
            )
            out_df[iv_col] = iv_all[inv_order]
            out_df[sd_col] = sd_all[inv_order]
            agg_warns = list(first_res.warnings)
            if auto_grouped:
                agg_warns.insert(
                    0,
                    f"Detected multi-site duplicate timestamps; isolated RTS Kalman fusion by `{resolved_group}`.",
                )
            return LatentBLHResult(
                df=out_df,
                blh_col=blh_col,
                output_col=out_col,
                proxy_iv_col=iv_col,
                latent_sd_col=sd_col,
                proxy_cols=list(first_res.proxy_cols),
                model_type=model_type,
                proxy_r2_oof=float(
                    sum(w * r.proxy_r2_oof for w, (_, r) in zip(w_arr, sub_results, strict=True))
                ),
                estimated_day_noise_sd=float(
                    np.sqrt(
                        sum(
                            w * (r.estimated_day_noise_sd**2)
                            for w, (_, r) in zip(w_arr, sub_results, strict=True)
                        )
                    )
                ),
                estimated_night_noise_sd=float(
                    np.sqrt(
                        sum(
                            w * (r.estimated_night_noise_sd**2)
                            for w, (_, r) in zip(w_arr, sub_results, strict=True)
                        )
                    )
                ),
                estimated_signal_sd=float(
                    np.sqrt(
                        sum(
                            w * (r.estimated_signal_sd**2)
                            for w, (_, r) in zip(w_arr, sub_results, strict=True)
                        )
                    )
                ),
                kalman_weight_day=float(
                    sum(
                        w * r.kalman_weight_day
                        for w, (_, r) in zip(w_arr, sub_results, strict=True)
                    )
                ),
                kalman_weight_night=float(
                    sum(
                        w * r.kalman_weight_night
                        for w, (_, r) in zip(w_arr, sub_results, strict=True)
                    )
                ),
                kalman_tau_hours=float(kalman_tau_hours),
                warnings=agg_warns,
            )

    blh_dependent = {blh_col, "ventilation_coef", "mechanical_mixing_scale", "stagnation_memory"}
    work_feat = (
        _enrich_stability_proxies(
            work, ws_col=ws_col, blh_col=None, temp_col=temp_col, group_col=resolved_group
        )
        if proxy_cols is None
        else work.copy()
    )

    if proxy_cols is not None:
        if bad := [c for c in proxy_cols if c in blh_dependent]:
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
            "No BLH-independent numeric proxy columns found; supply `proxy_cols` or include surface meteorology."
        )

    dates = pd.DatetimeIndex(work_feat["date"])
    blh_raw = pd.to_numeric(work_feat[blh_col], errors="coerce").to_numpy(dtype=np.float64)
    ok_y = np.isfinite(blh_raw) & (blh_raw > 0.0)
    if int(ok_y.sum()) < 30:
        raise DataError(
            f"Need at least 30 positive finite `{blh_col}` observations, got {int(ok_y.sum())}."
        )
    y_log = np.where(ok_y, np.log(np.maximum(blh_raw, float(floor))), np.nan)

    hours, doy = dates.hour.to_numpy(dtype=np.float64), dates.dayofyear.to_numpy(dtype=np.float64)
    hours_int = dates.hour.to_numpy(dtype=np.int64)
    h_s, h_c = np.sin(2.0 * np.pi * hours / 24.0), np.cos(2.0 * np.pi * hours / 24.0)
    cal_base = np.column_stack(
        [
            h_s,
            h_c,
            np.sin(4.0 * np.pi * hours / 24.0),
            np.cos(4.0 * np.pi * hours / 24.0),
            np.sin(6.0 * np.pi * hours / 24.0),
            np.cos(6.0 * np.pi * hours / 24.0),
            np.sin(8.0 * np.pi * hours / 24.0),
            np.cos(8.0 * np.pi * hours / 24.0),
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
        ]
    )
    raw_proxies = (
        work_feat[use_proxies].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    )
    extra_grp_dummies: np.ndarray | None = None
    if resolved_group is not None:
        g_codes = pd.Categorical(work_feat[resolved_group]).codes
        n_g = int(np.max(g_codes)) + 1 if g_codes.size else 0
        if n_g >= 2:
            extra_grp_dummies = np.column_stack(
                [(g_codes == j).astype(np.float64) for j in range(1, n_g)]
            )

    def _center_hourly_bias(
        tr_rows: np.ndarray, pred_tr_v: np.ndarray, te_rows: np.ndarray, pred_te_v: np.ndarray
    ) -> np.ndarray:
        adj = pred_te_v.copy()
        res_tr = y_log[tr_rows] - pred_tr_v
        hr_tr, hr_te = hours_int[tr_rows], hours_int[te_rows]
        for h_val in range(24):
            m_h = hr_tr == h_val
            if int(m_h.sum()) >= 3:
                adj[hr_te == h_val] += float(np.mean(res_tr[m_h]))
        return adj

    valid_idx = np.flatnonzero(ok_y)
    x_phys: np.ndarray = np.full(len(work_feat), np.nan, dtype=np.float64)
    for tr_v, te_v in _blocked_folds(len(valid_idx), n_cv_splits, 10):
        if tr_v.size >= 10:
            tr_rows, te_rows = valid_idx[tr_v], valid_idx[te_v]
            X_tr_p, X_te_p = _build_proxy_design_pair(
                raw_proxies,
                cal_base,
                h_s,
                h_c,
                tr_rows,
                te_rows,
                extra_cols=extra_grp_dummies,
            )
            p_tr_f, p_te_f = _fit_pred_tabular(
                X_tr_p,
                y_log[tr_rows],
                X_te_p,
                model_type=model_type,
                seed=seed,
                leaf_floor=10,
                leaf_div=30,
            )
            x_phys[te_rows] = _center_hourly_bias(tr_rows, p_tr_f, te_rows, p_te_f)
    if np.any(~np.isfinite(x_phys)):
        all_rows = np.arange(len(work_feat), dtype=np.int64)
        X_all_tr, X_all_te = _build_proxy_design_pair(
            raw_proxies,
            cal_base,
            h_s,
            h_c,
            valid_idx,
            all_rows,
            extra_cols=extra_grp_dummies,
        )
        p_all_tr, p_all_te = _fit_pred_tabular(
            X_all_tr,
            y_log[valid_idx],
            X_all_te,
            model_type=model_type,
            seed=seed,
            leaf_floor=10,
            leaf_div=30,
        )
        p_all_adj = _center_hourly_bias(valid_idx, p_all_tr, all_rows, p_all_te)
        x_phys = np.where(np.isfinite(x_phys), x_phys, p_all_adj)

    ok_oof = ok_y & np.isfinite(x_phys)
    ss_res = float(np.sum((y_log[ok_oof] - x_phys[ok_oof]) ** 2))
    ss_tot = float(np.sum((y_log[ok_oof] - float(np.mean(y_log[ok_oof]))) ** 2))
    proxy_r2 = float(max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12)))

    resid = y_log - x_phys
    is_day, is_night, _, _ = _day_night_masks(dates.hour.to_numpy(), day_hours, night_hours)
    v_all = float(np.var(resid[ok_oof]))
    v_day = float(np.var(r_d)) if (r_d := resid[ok_oof & is_day]).size >= 10 else v_all
    v_night = float(np.var(r_n)) if (r_n := resid[ok_oof & is_night]).size >= 10 else v_all
    f_day = float(day_noise_fraction)
    sig_var, r_var_day = max((1.0 - f_day) * v_day, 1e-6), max(f_day * v_day, 1e-6)
    r_var_night = max(
        r_var_day,
        float(night_noise_ratio) * r_var_day
        if night_noise_ratio is not None
        else v_night - sig_var,
    )
    obs_var = np.where(
        is_day, r_var_day, np.where(is_night, r_var_night, float(np.sqrt(r_var_day * r_var_night)))
    )

    if resolved_group is not None:
        a_smooth = np.zeros(len(work_feat), dtype=np.float64)
        p_smooth = np.full(len(work_feat), sig_var, dtype=np.float64)
        gains = np.zeros(len(work_feat), dtype=np.float64)
        g_arr = work_feat[resolved_group].to_numpy()
        for g_val in dict.fromkeys(g_arr):
            idx_g = np.flatnonzero(g_arr == g_val)
            dt_g = (
                pd.Series(dates[idx_g]).diff().dt.total_seconds().to_numpy(dtype=np.float64)
                / 3600.0
            )
            a_g, p_g, k_g = _rts_kalman_smooth_1d(
                resid[idx_g],
                dt_g,
                obs_var[idx_g],
                signal_var=sig_var,
                tau_hours=float(kalman_tau_hours),
            )
            a_smooth[idx_g], p_smooth[idx_g], gains[idx_g] = a_g, p_g, k_g
    else:
        dt_hours = pd.Series(dates).diff().dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0
        a_smooth, p_smooth, gains = _rts_kalman_smooth_1d(
            resid, dt_hours, obs_var, signal_var=sig_var, tau_hours=float(kalman_tau_hours)
        )

    var_mult = 0.0 if scale == "geometric" else (0.5 if scale == "arithmetic" else -0.5)
    blh_fused = np.maximum(
        float(floor), np.exp(np.clip(x_phys + a_smooth + var_mult * p_smooth, -2.0, 10.0))
    )
    out_df, out_col = _write_calibrated_col(
        work.drop(columns=["_orig_row_"], errors="ignore"),
        blh_col,
        blh_fused,
        replace=replace,
        output_col=output_col,
        suffix="latent",
    )
    iv_col, sd_col = f"{blh_col}_proxy_iv", f"{blh_col}_latent_sd"
    out_df[iv_col] = np.maximum(float(floor), np.exp(np.clip(x_phys, -2.0, 10.0)))
    out_df[sd_col] = np.sqrt(np.maximum(p_smooth, 0.0))

    k_day = (
        float(np.mean(gains[ok_oof & is_day])) if np.any(ok_oof & is_day) else float(np.mean(gains))
    )
    k_night = (
        float(np.mean(gains[ok_oof & is_night]))
        if np.any(ok_oof & is_night)
        else float(np.mean(gains))
    )
    warn_list: list[str] = [
        "Fusion assumes comparable unresolved BLH signal variances by day and night and zero systematic diurnal reanalysis bias; "
        "use `calibrate_met_errors` with external soundings/lidar when nocturnal reanalysis bias is non-zero."
    ]
    if resolved_group is None and bool(work["date"].duplicated().any()):
        warn_list.append(
            "Duplicate timestamps detected without a `group_col`; pass `group_col` on multi-site panels to prevent cross-site Kalman smoothing."
        )
    if proxy_r2 < 0.25:
        warn_list.append(
            f"Weak stability-proxy R² ({100.0 * proxy_r2:.1f}%): add upper-air dtheta_dz, bulk_richardson, or radiative_cooling_flux to sharpen latent BLH estimation."
        )
    if r_var_night <= r_var_day * 1.15 and night_noise_ratio is None:
        warn_list.append(
            "Nocturnal innovation variance did not markedly exceed daytime variance; pass explicit `night_noise_ratio` if nocturnal BLH EIV is known to be elevated."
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
