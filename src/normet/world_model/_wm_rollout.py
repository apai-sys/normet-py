"""Quadrature normalisation, factual auditing, operating window, and counterfactual rollout."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..core.met_coords import _DIRECTIONS, support_audit
from ..core.separability import counterfactual_separability_audit
from ._common import (
    _align_timestamp,
    _day_interleaved_folds,
    _ensure_datetime_frame,
    _inv_shifted_power_checked,
)
from ._wm_types import (
    _NONLINEAR_RC_MAX,
    _SEASON_MIN_DAYS,
    _SEASON_RC_MAX,
    TrajectoryRolloutResult,
    WorldModelNormaliseResult,
    _annual_phase,
    _empirical_quad_nodes,
    _interp_sorted_q,
    _lagged_pairs,
    _phase_bins,
    _record_step,
    _season_rc,
    _UnsupportedIntegration,
)


def quadrature_mean(
    self: Any,
    anchor: np.ndarray,
    effect: np.ndarray | Callable[[float], np.ndarray],
    n_quad: int = 64,
    *,
    phase: np.ndarray | None = None,
) -> np.ndarray:
    """Exact mean of the decoded state over a pool of weather effects.

    ``effect`` is the pool, one row per draw. Under a seasonal response it is a
    callable giving the pool at a phase, and ``phase`` holds each anchor row's
    own phase: the rows are integrated in five-day phase bins.
    """
    if callable(effect):
        if phase is None:
            raise ValueError("a phase-dependent effect needs each anchor row's phase")
        out = np.full(len(anchor), np.nan)
        bin_idx, centres = _phase_bins(np.asarray(phase, dtype=float))
        for b_i in np.unique(bin_idx):
            sel = bin_idx == b_i
            out[sel] = self._quadrature_mean(anchor[sel], effect(float(centres[b_i])), n_quad)
        return out
    quad_u = (np.arange(n_quad, dtype=float) + 0.5) / float(n_quad)
    out, valid = np.full(len(anchor), np.nan), np.isfinite(anchor[:, 0])
    if not np.any(valid):
        return out
    bg0 = float(self._bg_offset[0]) if self._bg_offset.size > 0 else 0.0
    if self._coord_order == "mix_then_warp":
        z_a = anchor * self._z_sd[None, :] + self._z_mu[None, :]
        delta = _empirical_quad_nodes((effect * self._z_sd[None, :])[:, 0], quad_u)
        nq_eff = len(delta)
        out[valid] = (
            np.mean(
                self._apply_power_decode((z_a[valid, 0:1] + delta[None, :]).reshape(-1, 1)).reshape(
                    -1, nq_eff
                )
                * float(self._W_inv[0, 0]),
                axis=1,
            )
            + bg0
        )
    else:
        zn_a, delta = (
            anchor @ self._W_inv.T,
            _empirical_quad_nodes((effect @ self._W_inv.T)[:, 0], quad_u),
        )
        nq_eff = len(delta)
        z = (zn_a[valid, 0:1] + delta[None, :]).reshape(-1, 1) * self._z_sd[None, :] + self._z_mu[
            None, :
        ]
        out[valid] = np.mean(self._apply_power_decode(z).reshape(-1, nq_eff), axis=1) + bg0
    return out


def _audit_met_names(self: Any, df: pd.DataFrame) -> list[str]:
    """Include derived physical coordinates in the same order as the raw matrix."""
    if self._inter_on:
        return self._augment_met_physics(df.iloc[:0], self._met_cols)[1]
    return self._met_cols


def audit(self: Any, df: pd.DataFrame, *, nonlinear: bool = False) -> dict[str, Any]:
    """Run factual separability audit in raw vs learned latent coordinates."""
    self._require_fitted()
    df_v, Y = self._finite_subset(_ensure_datetime_frame(df), self._species, self._met_cols)
    X_met, X_met_raw = self._build_met_features(df_v, fit_state=False)
    met_names = self._audit_met_names(df_v)
    S = self.encode(Y)
    base_lat, met_lat = self._predict_latent_components(
        self._calendar_basis(pd.DatetimeIndex(df_v.index)), X_met, X_met_raw
    )
    S_fact, Y_fact = base_lat + met_lat, self.decode(base_lat + met_lat)
    folds = _day_interleaved_folds(len(df_v), block_len=24, n_splits=3, embargo=6)
    raw_sp, lat_dim = {}, {}
    for j, sp in enumerate(self._species):
        raw_sp[sp] = counterfactual_separability_audit(
            Y[:, j],
            Y_fact[:, j],
            X_met_raw,
            folds=folds,
            nonlinear=nonlinear,
            met_names=met_names,
            n_boot=0,
            seed=self.config.seed,
        )
        lat_dim[f"latent_{j}"] = counterfactual_separability_audit(
            S[:, j],
            S_fact[:, j],
            X_met_raw,
            folds=folds,
            nonlinear=nonlinear,
            met_names=met_names,
            n_boot=0,
            seed=self.config.seed,
        )

    def _mk(d: Mapping[str, dict[str, Any]], k: str) -> float:
        values = np.asarray([v[k] for v in d.values()], dtype=float)
        return float(np.nanmean(values)) if not np.isnan(values).all() else float("nan")

    # A met response that changes with the season leaves residual structure that
    # is a product of met and season. The linear RC cannot see it, since the
    # product is uncorrelated with met itself. Below half a year the season is
    # confounded with the trend, so no score is given.
    span = float((self._cal_basis or {}).get("span_days", 0.0))
    if span >= _SEASON_MIN_DAYS and X_met_raw.shape[1] > 0:
        tau_v = _annual_phase(pd.DatetimeIndex(df_v.index))
        R_lat = S - S_fact
        rc_season = float(
            np.mean([_season_rc(R_lat[:, j], X_met_raw, tau_v, folds) for j in range(S.shape[1])])
        )
    else:
        rc_season = float("nan")

    raw_rho, lat_rho = (
        _mk(raw_sp, "interaction_rho_lb_raw"),
        _mk(lat_dim, "interaction_rho_lb_raw"),
    )
    return {
        "raw_audit": raw_sp,
        "latent_audit": lat_dim,
        "separability_gain": {
            "mean_rho_lb_raw": raw_rho,
            "mean_rho_lb_latent": lat_rho,
            "rho_lb_reduction": float(raw_rho - lat_rho) if np.isfinite(raw_rho) else float("nan"),
            "mean_rc_raw": _mk(raw_sp, "rc_score_linear"),
            "mean_rc_latent": _mk(lat_dim, "rc_score_linear"),
            "mean_w2_raw": _mk(raw_sp, "interaction_w2_lb_raw"),
            "mean_w2_latent": _mk(lat_dim, "interaction_w2_lb_raw"),
            "mean_rc_season_latent": rc_season,
            "mean_rc_nonlinear_latent": _mk(lat_dim, "rc_score_nonlinear")
            if nonlinear
            else float("nan"),
        },
    }


def operating_window(
    self: Any,
    df: pd.DataFrame,
    *,
    horizons: Sequence[int] = (1, 6, 12, 24, 48, 72),
    max_rc: float = 0.10,
    max_rho_lb: float = 0.15,
) -> pd.DataFrame:
    """Audit predictive accuracy and factual separability across rollout lead horizons."""
    self._require_fitted()
    df_v, Yv = self._finite_subset(_ensure_datetime_frame(df), self._species, self._met_cols)
    n, idx_v = len(df_v), pd.DatetimeIndex(df_v.index)
    X_met, X_met_raw = self._build_met_features(df_v, fit_state=False)
    met_names = self._audit_met_names(df_v)
    base_lat, met_lat = self._predict_latent_components(
        self._calendar_basis(pd.DatetimeIndex(df_v.index)), X_met, X_met_raw
    )
    S_fact = base_lat + met_lat
    R_lat = self.encode(Yv) - S_fact
    rows = []
    for h_raw in horizons:
        h = int(h_raw)
        if h < 1 or h >= n - 15:
            continue
        origin, target = _lagged_pairs(idx_v, h)
        if len(target) <= 15:
            continue
        yf, yo, Xm_h = (
            self.decode(S_fact[target] + (self._phi**h)[None, :] * R_lat[origin])[:, 0],
            Yv[target, 0],
            X_met_raw[target],
        )
        mse, var_y = float(np.mean((yo - yf) ** 2)), float(np.var(yo))
        audit_h = (
            counterfactual_separability_audit(
                yo,
                yf,
                Xm_h,
                folds=_day_interleaved_folds(len(yo), block_len=24, n_splits=3, embargo=6),
                nonlinear=False,
                met_names=met_names,
                n_boot=0,
                seed=self.config.seed,
            )
            if Xm_h.shape[1] > 0
            else {}
        )
        rc, rho_raw = (
            float(audit_h.get("rc_score_linear", 0.0)),
            float(audit_h.get("interaction_rho_lb_raw", 0.0)),
        )
        rows.append(
            {
                "horizon": h,
                "n_obs": len(yo),
                "rmse": float(np.sqrt(mse)),
                "r2": float(1.0 - mse / var_y) if var_y > 1e-12 else float("nan"),
                "rc_score_linear": rc,
                "interaction_rho_lb_raw": rho_raw,
                "interaction_rho_lb_log": float(audit_h.get("interaction_rho_lb_log", 0.0)),
                "separable": bool(
                    np.isfinite(rc)
                    and rc <= max_rc
                    and np.isfinite(rho_raw)
                    and rho_raw <= max_rho_lb
                ),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "horizon",
            "n_obs",
            "rmse",
            "r2",
            "rc_score_linear",
            "interaction_rho_lb_raw",
            "interaction_rho_lb_log",
            "separable",
        ],
    )


def _format_norm_cols(
    self: Any,
    Y_arr: np.ndarray,
    mean_phys: np.ndarray,
    Y_fact: np.ndarray,
    q_arrays: dict[float, np.ndarray],
    quantiles: Sequence[float] | None,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for j, sp in enumerate(self._species):
        pref = "" if len(self._species) == 1 else f"{sp}_"
        out[f"{pref}observed"], out[f"{pref}normalised"], out[f"{pref}factual"] = (
            Y_arr[:, j],
            mean_phys[:, j],
            Y_fact[:, j],
        )
        for q in quantiles or ():
            qf = float(q)
            out[f"{pref}q{int(round(1000 * qf)):03d}"] = q_arrays[qf][:, j]
    return out


def normalise(
    self: Any,
    df: pd.DataFrame,
    *,
    n_samples: int = 100,
    paired: bool = True,
    pool_df: pd.DataFrame | None = None,
    quantiles: Sequence[float] | None = None,
    seed: int | None = None,
    method: str = "auto",
    n_quad: int = 64,
) -> WorldModelNormaliseResult:
    """De-weather all modeled species via exact quantile quadrature or Monte Carlo resampling.

    ``normalised`` is the fitted calendar level with the weather averaged out, and the
    ``qNNN`` columns are the weather's spread around it. ``paired=True`` (the default)
    adds ``paired`` and ``paired_qNNN``: the same average with the hour's own residual,
    observation minus factual, put back. A change the calendar terms cannot follow, such
    as a lockdown, is in that residual, so read an event from ``paired``.

    Pool rows with a missing met covariate are not drawn. An hour whose own met is
    missing gets NaN for ``factual`` and ``paired``, which both need that hour's
    weather; ``normalised`` stays defined. ``metadata["missing_met_fraction"]`` gives
    their share.
    """
    self._require_fitted()
    method_norm = str(method).strip().lower()
    if method_norm not in {"auto", "mc", "exact"}:
        raise ValueError(f"`method` must be 'auto', 'exact', or 'mc', got {method!r}.")
    df_s = _ensure_datetime_frame(df)
    n, m_dim = len(df_s), len(self._species)
    pool_src = (
        df_s
        if pool_df is None
        else (
            _ensure_datetime_frame(pool_df)
            if (isinstance(pool_df.index, pd.DatetimeIndex) or "date" in pool_df.columns)
            else pool_df
        )
    )
    pool_src = self._complete_pool(pool_src)

    Y_arr = df_s[self._species].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    fin_y = np.all(np.isfinite(Y_arr), axis=1)
    base_lat, met_fact = self._predict_latent_components(
        self._calendar_basis(pd.DatetimeIndex(df_s.index)),
        *self._build_met_features(df_s, fit_state=False),
    )
    S_fact = base_lat + met_fact
    # An hour whose own weather is missing has no known weather effect to replace:
    # its factual value and its disturbance (observed minus factual) are unknown.
    no_met = ~self._met_observed(df_s)
    S_fact[no_met] = np.nan
    Y_fact = self.decode(S_fact)
    S_obs = np.full_like(S_fact, np.nan)
    if np.any(fin_y):
        S_obs[fin_y] = self.encode(Y_arr[fin_y])
    season = self._season_on
    if season:
        # g(W', tau) depends on the target hour's season: the pool's weather is
        # evaluated at each row's own phase, not at the phase it was observed in.
        pool_parts = self._pool_parts(pool_src)
        tau_rows = self._frame_phase(df_s)
        met_pool = pool_parts[0]
    else:
        _, met_pool = self._predict_latent_components(
            np.zeros((len(pool_src), self._n_cal), dtype=float),
            *self._build_met_features(pool_src, fit_state=False),
        )
    resid_lat = S_obs - S_fact

    # Decoding is linear in the warped coordinates under mix_then_warp, so the
    # mean only needs each coordinate's marginal and is exact. Quantiles of a
    # mixed species need the joint law, and only Monte Carlo has that.
    mixed_q = m_dim > 1 and self._coord_order == "mix_then_warp" and bool(quantiles)
    can_exact = self.config.backend != "torch" and not mixed_q
    if method_norm == "auto":
        method_norm = "exact" if can_exact else "mc"

    if method_norm == "exact" and self.config.backend == "torch":
        raise _UnsupportedIntegration(
            "`method='exact'` is not supported for backend='torch'; use method='mc'."
        )
    if method_norm == "exact" and mixed_q:
        raise _UnsupportedIntegration(
            "`method='exact'` gives quantiles only for one species or coord_order='warp_then_mix': "
            "under mix_then_warp a species' quantile needs the joint law of the mixed coordinates. "
            "Use method='mc', or drop `quantiles` (the mean is exact)."
        )
    ns_meta = max(4, int(n_quad)) if method_norm == "exact" else max(2, int(n_samples))

    def integrate(paired: bool) -> tuple[np.ndarray, dict[float, np.ndarray], float]:
        """Mean, quantiles and below-background share, with or without the hour's residual."""
        anchor_lat = (base_lat + resid_lat) if paired else base_lat
        q_arrays: dict[float, np.ndarray] = {}
        mean_phys: np.ndarray
        if method_norm == "exact":
            nq = max(4, int(n_quad))
            valid_a, quad_u = (
                np.all(np.isfinite(anchor_lat), axis=1),
                (np.arange(nq, dtype=float) + 0.5) / float(nq),
            )
            mean_phys = np.full((n, m_dim), np.nan, dtype=float)
            for q in quantiles or ():
                q_arrays[float(q)] = np.full((n, m_dim), np.nan, dtype=float)
            bg_vec = (
                self._bg_offset if self._bg_offset.size == m_dim else np.zeros(m_dim, dtype=float)
            )

            def _exact(sel: np.ndarray, met_pool: np.ndarray) -> None:
                if self._coord_order == "mix_then_warp":
                    w_sign, bg0 = float(self._W_inv[0, 0]), float(bg_vec[0])
                    z_a, z_pool = (
                        anchor_lat * self._z_sd[None, :] + self._z_mu[None, :],
                        met_pool * self._z_sd[None, :],
                    )
                    z_p = z_pool[:, 0]
                    # E[Y_j] = sum_k Winv[j, k] * E[psi_k^-1(z_a,k + g_k(W'))] + bg_j:
                    # one-dimensional quadrature per coordinate, then the linear unmixing.
                    warped_cols = []
                    for k in range(m_dim):
                        nodes_k = _empirical_quad_nodes(z_pool[:, k], quad_u)
                        dec_k, _ = _inv_shifted_power_checked(
                            (z_a[sel, k : k + 1] + nodes_k[None, :]).ravel(),
                            float(self._gammas[k]),
                        )
                        warped_cols.append(np.mean(dec_k.reshape(-1, len(nodes_k)), axis=1))
                    warped_mean = np.column_stack(warped_cols)
                    mean_phys[sel] = warped_mean @ self._W_inv.T + bg_vec[None, :]
                    if quantiles:
                        z_sorted = np.sort(z_p[np.isfinite(z_p)])
                        for q in quantiles:
                            qf = float(q)
                            lo_v, hi_v, alpha = _interp_sorted_q(
                                z_sorted, qf if w_sign >= 0 else 1.0 - qf
                            )
                            c_lo = self._apply_power_decode(z_a[sel, 0:1] + lo_v)[:, 0]
                            c_hi = (
                                c_lo
                                if hi_v == lo_v
                                else self._apply_power_decode(z_a[sel, 0:1] + hi_v)[:, 0]
                            )
                            q_arrays[qf][sel, 0] = (
                                (1.0 - alpha) * c_lo + alpha * c_hi
                            ) * w_sign + bg0
                else:
                    zn_a, zn_p = anchor_lat @ self._W_inv.T, met_pool @ self._W_inv.T
                    mean_cols = []
                    for j in range(m_dim):
                        nodes_j = _empirical_quad_nodes(zn_p[:, j], quad_u)
                        z_j = (zn_a[sel, j : j + 1] + nodes_j[None, :]) * float(
                            self._z_sd[j]
                        ) + float(self._z_mu[j])
                        dec_j, _ = _inv_shifted_power_checked(z_j.ravel(), float(self._gammas[j]))
                        mean_cols.append(
                            np.mean(dec_j.reshape(-1, len(nodes_j)), axis=1) + float(bg_vec[j])
                        )
                    mean_phys[sel] = np.column_stack(mean_cols)
                    if quantiles:
                        zn_sorted = [
                            np.sort(zn_p[np.isfinite(zn_p[:, j]), j]) for j in range(m_dim)
                        ]
                        for q in quantiles:
                            qf = float(q)
                            lo_d, hi_d, al = (
                                np.array(x)
                                for x in zip(
                                    *(_interp_sorted_q(zn_sorted[j], qf) for j in range(m_dim)),
                                    strict=True,
                                )
                            )
                            y_lo = self._apply_power_decode(
                                (zn_a[sel] + lo_d[None, :]) * self._z_sd[None, :]
                                + self._z_mu[None, :]
                            )
                            y_hi = self._apply_power_decode(
                                (zn_a[sel] + hi_d[None, :]) * self._z_sd[None, :]
                                + self._z_mu[None, :]
                            )
                            q_arrays[qf][sel] = (
                                (1.0 - al[None, :]) * y_lo + al[None, :] * y_hi + bg_vec[None, :]
                            )

            if season:
                bin_idx, centres = _phase_bins(tau_rows)
                for b_i in np.unique(bin_idx[valid_a]):
                    _exact(
                        valid_a & (bin_idx == b_i),
                        self._at_phase(pool_parts, float(centres[b_i])),
                    )
            elif np.any(valid_a):
                _exact(valid_a, met_pool)
        else:
            rng = np.random.default_rng(self.config.seed if seed is None else int(seed))
            ns = max(2, int(n_samples))
            draws = np.full((ns, n, m_dim), np.nan, dtype=float)
            for k in range(ns):
                if season:
                    ids = rng.integers(0, len(pool_parts[0]), size=n)
                    S_cf = base_lat + self._at_phase(
                        (pool_parts[0][ids], pool_parts[1][ids], pool_parts[2][ids]), tau_rows
                    )
                else:
                    S_cf = base_lat + met_pool[rng.integers(0, len(pool_src), size=n)]
                if paired:
                    S_k = S_cf + resid_lat
                    vk = np.all(np.isfinite(S_k), axis=1)
                    if np.any(vk):
                        draws[k, vk] = self.decode(S_k[vk])
                else:
                    draws[k] = self.decode(S_cf)
            mean_phys = np.nanmean(draws, axis=0)
            for q in quantiles or ():
                qf = float(q)
                q_arrays[qf] = np.column_stack(
                    [np.nanquantile(draws[:, :, j], qf, axis=0) for j in range(m_dim)]
                )

        below_bg = 0.0
        if paired:
            short = self.shortfall(Y_arr)
            carried = np.where(np.isfinite(short), short, 0.0)
            mean_phys = mean_phys + carried
            if self._has_bg() or self._nonneg_targets:
                mean_phys = np.where(np.isnan(mean_phys), np.nan, np.maximum(0.0, mean_phys))
            for qf in q_arrays:
                q_arrays[qf] = q_arrays[qf] + carried
                if self._has_bg() or self._nonneg_targets:
                    q_arrays[qf] = np.where(
                        np.isnan(q_arrays[qf]), np.nan, np.maximum(0.0, q_arrays[qf])
                    )
            below_bg = (
                float(np.mean(np.any(carried < 0.0, axis=1)[fin_y])) if np.any(fin_y) else 0.0
            )
        return mean_phys, q_arrays, below_bg

    mean_phys, q_arrays, below_bg = integrate(False)
    columns = self._format_norm_cols(Y_arr, mean_phys, Y_fact, q_arrays, quantiles)
    if paired:
        pair_phys, pair_q, below_bg = integrate(True)
        for j, sp in enumerate(self._species):
            pref = "" if m_dim == 1 else f"{sp}_"
            columns[f"{pref}paired"] = pair_phys[:, j]
            for qf, arr in pair_q.items():
                columns[f"{pref}paired_q{int(round(1000 * qf)):03d}"] = arr[:, j]

    audit_res = self.audit(df_s)
    return WorldModelNormaliseResult(
        df=pd.DataFrame(
            columns,
            index=df_s.index,
        ),
        species=list(self._species),
        latent_audit=audit_res["latent_audit"],
        raw_audit=audit_res["raw_audit"],
        separability_gain=audit_res["separability_gain"],
        metadata={
            **self.fit_metadata_,
            "n_samples": ns_meta,
            "paired": bool(paired),
            "method": method_norm,
            "below_background_fraction": below_bg,
            "missing_met_fraction": float(np.mean(no_met)) if n else 0.0,
            "met_season": "on" if season else "off",
        },
    )


def sample_normalised_draws(
    self: Any,
    df: pd.DataFrame,
    *,
    n_samples: int,
    pool_df: pd.DataFrame | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Return ``(n_samples, n_unique_dates)`` common-random-number counterfactual draws (species 0)."""
    self._require_fitted()
    df_s = _ensure_datetime_frame(df)
    n = len(df_s)
    pool_src = (
        df_s
        if pool_df is None
        else (
            _ensure_datetime_frame(pool_df)
            if (isinstance(pool_df.index, pd.DatetimeIndex) or "date" in pool_df.columns)
            else pool_df
        )
    )
    pool_src = self._complete_pool(pool_src)
    base_lat, _ = self._predict_latent_components(
        self._calendar_basis(pd.DatetimeIndex(df_s.index)),
        *self._build_met_features(df_s, fit_state=False),
    )
    season = self._season_on
    if season:
        pool_parts = self._pool_parts(pool_src)
        tau_rows = self._frame_phase(df_s)
        n_pool = len(pool_parts[0])
    else:
        _, met_pool = self._predict_latent_components(
            np.zeros((len(pool_src), self._n_cal), dtype=float),
            *self._build_met_features(pool_src, fit_state=False),
        )
        n_pool = len(pool_src)
    ns = max(1, int(n_samples))
    rng = np.random.default_rng(int(seed))
    draws = np.empty((ns, n), dtype=float)
    for k in range(ns):
        ids = rng.integers(0, n_pool, size=n)
        if season:
            S_cf = base_lat + self._at_phase(
                (pool_parts[0][ids], pool_parts[1][ids], pool_parts[2][ids]), tau_rows
            )
        else:
            S_cf = base_lat + met_pool[ids]
        y_cf = self.decode(S_cf)[:, 0]
        if self._has_bg() or self._nonneg_targets:
            y_cf = np.where(np.isnan(y_cf), np.nan, np.maximum(0.0, y_cf))
        draws[k] = y_cf
    idx_dt = pd.DatetimeIndex(df_s.index)
    if idx_dt.is_unique and idx_dt.is_monotonic_increasing:
        return draws
    wide = pd.DataFrame(draws.T, index=idx_dt).groupby(level=0).mean().sort_index()
    return wide.to_numpy(dtype=float).T


def counterfactual_rollout(
    self: Any,
    df: pd.DataFrame,
    *,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    weather_scenario: pd.DataFrame | None = None,
    met_shifts: Mapping[str, float | tuple[str, float]] | None = None,
    disturbance_scale: float = 1.0,
    species_scale: Mapping[str, float] | None = None,
    ar_carryover: bool = True,
    n_boot: int = 0,
    block_hours: int = 24,
    seed: int | None = None,
) -> TrajectoryRolloutResult:
    """Execute a trajectory-level What-If rollout over ``[start, end]``.

    The counterfactual latent state is
    ``base + g(W_cf) + disturbance_scale * R``, where ``R`` is the hour's
    realised disturbance.

    A ``weather_scenario`` whose DatetimeIndex shares any hour with the window
    is aligned by time, and the hours it does not cover give NaN. One that
    shares none (another year's weather, or no DatetimeIndex) is read row by
    row from its first row.

    ``species_scale`` multiplies a species' *excess over background* in
    physical space, ``bg + f * (Y - bg)``. That is exact for any power
    ``gamma``. A latent shift computed at the fitted values is exact only in
    log coordinates; at ``gamma = 1`` it was 34% off and could go negative.

    The hour's below-background deficit (:meth:`shortfall`) is part of its
    disturbance. It is carried at ``disturbance_scale`` and is not scaled.

    With ``n_boot > 0``, ``counterfactual_p10/p90`` is the predictive band
    for a *fresh* disturbance under the scenario's weather. The realised
    disturbance ``disturbance_scale * R`` is replaced by block-bootstrap
    training residuals, not added to them, because adding both would
    double-count it. When the AR(1) carry-over is used, each residual is
    shrunk to the conditional scale ``sqrt(1 - phi^(2k))``.
    """
    self._require_fitted()
    df_s = _ensure_datetime_frame(df)
    idx = pd.DatetimeIndex(df_s.index)
    ep_s, ep_e = _align_timestamp(start, idx), _align_timestamp(end, idx)
    if ep_e < ep_s:
        raise ValueError(f"`end` ({ep_e}) precedes `start` ({ep_s}).")
    ep_mask = np.asarray((idx >= ep_s) & (idx <= ep_e), dtype=bool)
    if not np.any(ep_mask):
        raise ValueError("No timestamps fall inside the requested rollout window.")

    df_ep = df_s.iloc[ep_mask].copy()
    n_ep = len(df_ep)
    Y_ep = df_ep[self._species].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    X_cal_ep = self._calendar_basis(pd.DatetimeIndex(df_ep.index))
    df_met_cf = df_ep[self._met_cols].copy()
    if weather_scenario is not None:
        ep_dti = pd.DatetimeIndex(df_ep.index)
        w_idx = weather_scenario.index
        if isinstance(w_idx, pd.DatetimeIndex) and w_idx.isin(ep_dti).any():
            src = weather_scenario.loc[~w_idx.duplicated()].reindex(ep_dti)
            n_gap = int((~ep_dti.isin(w_idx)).sum())
            if n_gap:
                warnings.warn(
                    f"`weather_scenario` does not cover {n_gap} of the window's {n_ep} "
                    "timestamps; the counterfactual is NaN there.",
                    UserWarning,
                    stacklevel=2,
                )
        elif len(weather_scenario) >= n_ep:
            src = weather_scenario.iloc[:n_ep]
        else:
            raise ValueError("`weather_scenario` must overlap or match rollout length.")
        for c in self._met_cols:
            if c in src.columns:
                df_met_cf[c] = pd.to_numeric(src[c], errors="coerce").to_numpy(dtype=float)
    for col, spec in (met_shifts or {}).items():
        if col not in df_met_cf.columns:
            raise KeyError(f"Shift column {col!r} not in met_cols {self._met_cols}.")
        cur = pd.to_numeric(df_met_cf[col], errors="coerce").to_numpy(dtype=float)
        if isinstance(spec, tuple):
            op, val = spec
            if op not in ("*", "+"):
                raise ValueError(f"Unsupported met shift op {op!r}; expected '*' or '+'.")
            df_met_cf[col] = cur * float(val) if op == "*" else cur + float(val)
        else:
            df_met_cf[col] = cur + float(spec)

    base_ep, met_fact_ep = self._predict_latent_components(
        X_cal_ep, *self._build_met_features(df_ep, fit_state=False)
    )
    S_fact_ep = base_ep + met_fact_ep
    S_fact_ep[~self._met_observed(df_ep)] = np.nan  # no disturbance without the hour's weather
    R_ep = self.encode(Y_ep) - S_fact_ep
    kappa = float(disturbance_scale)
    short_ep = np.nan_to_num(self.shortfall(Y_ep), nan=0.0)
    _, met_cf_ep = self._predict_latent_components(
        X_cal_ep, *self._build_met_features(df_met_cf, fit_state=False)
    )
    bad_met_cf = ~self._met_observed(df_met_cf)
    S_cf_ep = (base_ep + met_cf_ep) if abs(kappa) <= 1e-12 else (base_ep + met_cf_ep + kappa * R_ep)
    S_fresh_ep = base_ep + met_cf_ep  # the state a fresh disturbance is added to
    if np.any(bad_met_cf):
        S_cf_ep[bad_met_cf] = np.nan
        S_fresh_ep[bad_met_cf] = np.nan
    boot_scale = np.ones((n_ep, len(self._species)), dtype=float)

    pre_mask = np.asarray(idx < ep_s, dtype=bool)
    if ar_carryover and abs(kappa) < 1e-9 and np.any(pre_mask):
        df_pre, Y_pre = self._finite_subset(
            df_s.iloc[pre_mask].tail(24), self._species, self._met_cols
        )
        if len(df_pre) > 0:
            b_pre, m_pre = self._predict_latent_components(
                self._calendar_basis(pd.DatetimeIndex(df_pre.index)),
                *self._build_met_features(df_pre, fit_state=False),
            )
            r_tail = self.encode(Y_pre) - (b_pre + m_pre)
            r0 = np.mean(r_tail[-min(6, len(r_tail)) :], axis=0)
            steps: np.ndarray = np.arange(1, n_ep + 1, dtype=float)
            if (step := _record_step(idx)) is not None:
                # Steps since the last observed disturbance, gaps counted.
                steps = np.asarray((df_ep.index - df_pre.index[-1]) / step, dtype=float)
            for j, phi_j in enumerate(self._phi):
                if phi_j >= self.config.carryover_min_phi:
                    carry = r0[j] * (phi_j**steps)
                    S_cf_ep[:, j] += carry
                    S_fresh_ep[:, j] += carry
                    boot_scale[:, j] = np.sqrt(np.maximum(1.0 - phi_j ** (2.0 * steps), 0.0))

    scale_idx: dict[int, float] = {}
    for sp, fac in (species_scale or {}).items():
        if sp not in self._species:
            raise KeyError(f"Species {sp!r} not in modeled species {self._species}.")
        scale_idx[self._species.index(sp)] = float(fac)
    bg_vec = (
        self._bg_offset
        if self._bg_offset.size == len(self._species)
        else np.zeros(len(self._species), dtype=float)
    )

    def _scale_species(Y_dec: np.ndarray) -> np.ndarray:
        if not scale_idx:
            return Y_dec
        out = Y_dec.copy()
        for j, fac in scale_idx.items():
            out[..., j] = np.maximum(0.0, bg_vec[j] + fac * (Y_dec[..., j] - bg_vec[j]))
        return out

    Y_cf_ep = self.decode(S_cf_ep)
    clamp_frac = float(self._last_decode_clamp_fraction)
    short_term = np.zeros_like(Y_cf_ep) if abs(kappa) <= 1e-12 else kappa * short_ep
    Y_cf_ep = _scale_species(Y_cf_ep) + short_term
    clamp_nonneg = self._has_bg() or self._nonneg_targets or bool(scale_idx)
    if clamp_nonneg:
        Y_cf_ep = np.where(np.isnan(Y_cf_ep), np.nan, np.maximum(0.0, Y_cf_ep))
    if np.any(bad_met_cf):
        Y_cf_ep[bad_met_cf] = np.nan
    p10_df = p90_df = None
    if int(n_boot) > 0 and len(self._train_resid_centered) >= 4:
        n_tr, m_dim = self._train_resid_centered.shape
        tr_short = (
            self._train_shortfall
            if self._train_shortfall.shape == (n_tr, m_dim)
            else np.zeros((n_tr, m_dim), dtype=float)
        )
        b_len = max(1, min(int(block_hours), n_tr // 2))
        rng_b = np.random.default_rng(self.config.seed if seed is None else int(seed))
        nb, n_blocks, offsets = (
            max(10, int(n_boot)),
            int(np.ceil(n_ep / b_len)),
            np.arange(b_len)[None, :],
        )
        boot = np.empty((nb, n_ep, m_dim), dtype=float)
        for bi in range(nb):
            draw_idx = (
                rng_b.integers(0, n_tr - b_len + 1, size=n_blocks)[:, None] + offsets
            ).ravel()[:n_ep]
            r_star = self._train_resid_centered[draw_idx]
            s_star = tr_short[draw_idx]
            b_val = _scale_species(self.decode(S_fresh_ep + boot_scale * r_star)) + (
                boot_scale * s_star
            )
            if clamp_nonneg:
                b_val = np.where(np.isnan(b_val), np.nan, np.maximum(0.0, b_val))
            if np.any(bad_met_cf):
                b_val[bad_met_cf] = np.nan
            boot[bi] = b_val
        p10_df = pd.DataFrame(
            np.nanquantile(boot, 0.10, axis=0), index=df_ep.index, columns=self._species
        )
        p90_df = pd.DataFrame(
            np.nanquantile(boot, 0.90, axis=0), index=df_ep.index, columns=self._species
        )

    actual_df, cf_df = (
        pd.DataFrame(Y_ep, index=df_ep.index, columns=self._species),
        pd.DataFrame(Y_cf_ep, index=df_ep.index, columns=self._species),
    )
    # The certificate runs the nonlinear audit too: a met x met interaction
    # the additive head missed is invisible to the linear RC. Also audit
    # counterfactual meteorology support (range + multivariate kNN) so OOD
    # extrapolation scenarios cannot inherit an in-sample reliable pass.
    gain, primary = self.audit(df_s, nonlinear=True)["separability_gain"], self._species[0]
    scenario_active = (weather_scenario is not None) or bool(met_shifts)
    cf_supp: dict[str, Any] = (
        support_audit(df_met_cf, df_s, self._met_cols)
        if self._met_cols
        else {"per_col": {}, "support_fraction": 1.0, "extrapolation_rate": 0.0}
    )
    train_range = self._met_design_state.get("train_range")
    per_col_supp: Mapping[str, Any] = cf_supp.get("per_col", {})
    per_col_range: dict[str, float] = {}
    for col in self._met_cols:
        if col.lower().removesuffix("_era5") in _DIRECTIONS or not (
            isinstance(train_range, Mapping) and col in train_range
        ):
            per_col_range[col] = float(per_col_supp.get(col, float("nan")))
        else:
            lo_v, hi_v = float(train_range[col][0]), float(train_range[col][1])
            c_vals = pd.to_numeric(df_met_cf[col], errors="coerce").to_numpy(dtype=float)
            fin_c = c_vals[np.isfinite(c_vals)]
            per_col_range[col] = (
                float(np.mean((fin_c >= lo_v - 1e-10) & (fin_c <= hi_v + 1e-10)))
                if fin_c.size > 0
                else float("nan")
            )
    out_of_range_cols = [
        col for col, frac in per_col_range.items() if np.isfinite(frac) and frac < 1.0 - 1e-12
    ]
    fin_fracs = [frac for frac in per_col_range.values() if np.isfinite(frac)]
    scenario_support_fraction = float(np.mean(fin_fracs)) if fin_fracs else 1.0
    scenario_extrapolation_rate = (
        float(cf_supp.get("extrapolation_rate", float("nan"))) if self._met_cols else 0.0
    )
    joint_ood = False
    if (
        scenario_active
        and self._met_cols
        and len(df_s) > len(df_ep)
        and np.isfinite(scenario_extrapolation_rate)
    ):
        fact_supp = support_audit(df_ep[self._met_cols], df_s, self._met_cols)
        fact_extrap = float(fact_supp.get("extrapolation_rate", float("nan")))
        joint_ood = bool(
            scenario_extrapolation_rate > 0.20
            and (not np.isfinite(fact_extrap) or (scenario_extrapolation_rate - fact_extrap) > 0.10)
        )
    scenario_in_support = bool((not out_of_range_cols) and (not joint_ood))
    model_separable = bool(
        np.isfinite(gain["mean_rc_latent"])
        and gain["mean_rc_latent"] <= 0.12
        and gain["mean_rho_lb_latent"] <= 0.20
        and not (gain["mean_rc_season_latent"] > _SEASON_RC_MAX)
        and not (gain["mean_rc_nonlinear_latent"] > _NONLINEAR_RC_MAX)
    )
    m_act, m_cf = float(actual_df[primary].mean()), float(cf_df[primary].mean())
    return TrajectoryRolloutResult(
        start=pd.Timestamp(df_ep.index[0]),
        end=pd.Timestamp(df_ep.index[-1]),
        species=list(self._species),
        actual=actual_df,
        counterfactual=cf_df,
        difference=actual_df - cf_df,
        latent_disturbance=pd.DataFrame(
            R_ep, index=df_ep.index, columns=[f"latent_{j}" for j in range(len(self._species))]
        ),
        separability_certificate={
            "latent_rc_score": gain["mean_rc_latent"],
            "latent_rho_lb": gain["mean_rho_lb_latent"],
            "raw_rho_lb": gain["mean_rho_lb_raw"],
            "rho_lb_reduction": gain["rho_lb_reduction"],
            "latent_rc_season": gain["mean_rc_season_latent"],
            "latent_rc_nonlinear": gain["mean_rc_nonlinear_latent"],
            "model_separable": model_separable,
            "scenario_in_support": scenario_in_support,
            "scenario_support_fraction": scenario_support_fraction,
            "scenario_extrapolation_rate": scenario_extrapolation_rate,
            "scenario_out_of_range_cols": out_of_range_cols,
            "reliable": bool(model_separable and scenario_in_support),
        },
        summary_metrics={
            "primary_species": primary,
            "n_steps": int(n_ep),
            "mean_actual": m_act,
            "mean_counterfactual": m_cf,
            "mean_diff": float(m_act - m_cf),
            "pct_change": float(100.0 * (m_cf - m_act) / max(abs(m_act), 1e-12)),
            "peak_actual": float(actual_df[primary].max()),
            "peak_counterfactual": float(cf_df[primary].max()),
            "decode_clamp_fraction": clamp_frac,
        },
        counterfactual_p10=p10_df,
        counterfactual_p90=p90_df,
    )
