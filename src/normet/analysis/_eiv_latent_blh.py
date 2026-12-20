"""Second-tier zero-sonde multi-proxy RTS-Kalman latent BLH state-space fusion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError
from ..utils._config import DEFAULT_SEED
from ._eiv_shared import (
    _blocked_folds,
    _day_night_masks,
    _enrich_stability_proxies,
    _fit_pred_tabular,
    _write_calibrated_col,
)
from .mediation import _ensure_dated_frame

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


LatentBLHResult.__module__ = "normet.analysis.eiv"
fuse_latent_blh.__module__ = "normet.analysis.eiv"
