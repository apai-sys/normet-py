# src/normet/causal/inference.py
"""Inference layers for synthetic-control estimates: HAC intervals, CWZ conformal inference, and RMSPE-ratio test."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..utils.logging import get_logger
from ._common import (
    _att_noise_variance,
    _extract_synthetic_df,
    _welch_dof,
    newey_west_se_mean,
    pivot_panel,
    solve_simplex_weights_fast,
)

log = get_logger(__name__)

__all__ = ["conformal_effect_interval", "conformal_inference", "rmspe_ratio_test"]


def conformal_effect_interval(
    scm_result: Any,
    cutoff_date: str,
    *,
    n_perm: int = 1000,
    ci_level: float = 0.95,
    circular: bool = True,
    random_state: int = 7_654_321,
) -> dict[str, float]:
    """Student-t interval and two-sided p-value for the post-period ATT from the effect path.

    The ATT is the post-period mean of ``effect``. Its error has two parts that
    this function can see, and one that it cannot.

    * **Post-period noise.** The mean of the post-period error.
    * **Level calibration.** Every backend calibrates the counterfactual's level
      on the pre period, so the pre-period mean of the error is carried into
      every post-period effect.
    * **Weight estimation (not seen here).** The error of the donor weights
      times the donors' drift between the periods.

    The two visible parts are long-run variances of serially correlated paths.
    Each is estimated by the equal-weighted cosine estimator (:func:`ewc_lrv`),
    whose ``t_nu`` reference distribution keeps the size on persistent
    residuals. They are combined with Welch-Satterthwaite degrees of freedom.

    ``mcnnm`` and ``mlscm`` fit the treated unit's pre-period outcomes, so their
    in-sample pre-period effects understate the error. Where the result has an
    ``effect_holdout`` column (``pre_holdout=True``), the pre-period part is
    taken from those held-out effects instead.

    The test panels are null panels with AR(1) noise (phi = 0.7) and
    persistent common factors, 100 per backend. On them the nominal 95 %
    interval covered 0.87 / 0.86 / 0.83 for ``scm`` / ``ascm`` / ``sdid``. The
    former Newey-West interval on the post period alone covered 0.68 / 0.62 /
    0.59.

    The rest of the gap is the weight-estimation error, which needs the panel.
    Two intervals can see it:

    * the refitting :func:`conformal_inference` (0.97 / 0.96 / 0.95, on 300
      panels per backend);
    * :func:`uncertainty_bands` (``att_low`` / ``att_high``), which adds the
      jackknife or bootstrap spread of the ATT (0.88 / 0.91 / 0.92-0.94).

    ``n_perm``, ``circular`` and ``random_state`` are kept for compatibility.
    They no longer change the interval; ``n_perm`` only floors the p-value of
    a noiseless path.
    """
    synth, _ = _extract_synthetic_df(scm_result, require_cols=("effect",))
    eff = synth["effect"].dropna()
    post_mask = (eff.index.to_series() >= pd.to_datetime(cutoff_date)).to_numpy()
    n_post = int(post_mask.sum())
    if n_post == 0:
        raise ValueError("No post-period observations.")
    all_vals = eff.to_numpy(dtype=float)
    if len(all_vals) <= n_post:
        raise ValueError("Need pre-period observations to build a null distribution.")

    post_vals, pre_vals = all_vals[post_mask], all_vals[~post_mask]
    if "effect_holdout" in synth.columns:
        # Pre-period effects predicted with their own block hidden (``mcnnm`` or
        # ``mlscm`` with ``pre_holdout=True``) measure the error the post period has;
        # the in-sample ones of a fit that passes through the treated unit's pre cells
        # do not.
        held = synth["effect_holdout"].reindex(eff.index).to_numpy(dtype=float)[~post_mask]
        held = held[np.isfinite(held)]
        if held.size >= 4:
            pre_vals = held
    att, n_positions = float(post_vals.mean()), max(1, min(int(n_perm), len(all_vals)))
    v1, v0, _lrv0, nu1, nu0 = _att_noise_variance(post_vals, pre_vals)
    if np.isfinite(v1):
        v0 = v0 if np.isfinite(v0) else 0.0
        se = float(np.sqrt(v1 + v0))
        dof = _welch_dof([(v1, nu1), (v0, nu0)])
        dof = dof if np.isfinite(dof) else float(max(nu1, 1))
    else:
        se = float(np.std(post_vals, ddof=1) / np.sqrt(n_post)) if n_post > 1 else 0.0
        dof = float(max(n_post - 1, 1))

    from scipy import stats as _stats

    alpha = 1.0 - float(ci_level)
    if se > 0.0 and np.isfinite(se):
        q = float(_stats.t.ppf(1.0 - alpha / 2.0, dof)) * se
        p_two_sided = min(max(float(_stats.t.sf(abs(att) / se, dof)) * 2.0, 0.0), 1.0)
    else:
        q, p_two_sided = 0.0, 1.0 / (n_positions + 1.0)
    return {
        "att": att,
        "low": att - q,
        "high": att + q,
        "p_value": p_two_sided,
        "n_post": n_post,
        "n_perm": n_positions,
    }


def _stat_value(v: np.ndarray, statistic: str, q_norm: float) -> float:
    fin = v[np.isfinite(v)]
    if fin.size == 0:
        return float("nan")
    return (
        float(abs(np.mean(fin)))
        if statistic == "mean"
        else float((np.mean(np.abs(fin) ** float(q_norm))) ** (1.0 / float(q_norm)))
    )


def _stat_values_2d(mat: np.ndarray, statistic: str, q_norm: float) -> np.ndarray:
    """Vectorized row-wise equivalent of :func:`_stat_value`."""
    if mat.size == 0:
        return np.empty(mat.shape[0], dtype=float)
    q = float(q_norm)
    if np.all(np.isfinite(mat)):
        return (
            np.abs(np.mean(mat, axis=1))
            if statistic == "mean"
            else np.power(np.mean(np.abs(mat) ** q, axis=1), 1.0 / q)
        )
    fin = np.isfinite(mat)
    counts = fin.sum(axis=1)
    res, valid = np.full(mat.shape[0], np.nan, dtype=float), counts > 0
    if not np.any(valid):
        return res
    safe = np.where(fin[valid], mat[valid], 0.0)
    res[valid] = (
        np.abs(safe.sum(axis=1) / counts[valid])
        if statistic == "mean"
        else np.power(
            np.where(fin[valid], np.abs(safe) ** q, 0.0).sum(axis=1) / counts[valid], 1.0 / q
        )
    )
    return res


def conformal_inference(
    df: pd.DataFrame,
    *,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    treated_unit: str,
    cutoff_date: str,
    donors: list[str] | None = None,
    scm_backend: str = "ascm",
    null_effect: float = 0.0,
    ci_level: float = 0.95,
    statistic: str = "mean",
    q_norm: float = 1.0,
    permutation: str = "circular",
    n_perm: int | None = None,
    grid_points: int = 31,
    pointwise: bool = True,
    random_state: int = 7_654_321,
    **scm_kwargs: Any,
) -> dict[str, Any]:
    """Refitting conformal inference for the ATT (Chernozhukov, Wüthrich & Zhu 2021, JASA).

    For each candidate effect ``tau_0`` the treated unit's post-period outcomes are
    lowered by ``tau_0``. The backend's model of the path is then refitted on every
    period, and the post-period statistic of its residuals is compared with the
    same statistic over permuted periods (circular shifts by default). The
    interval is the set of ``tau_0`` that this test does not reject at
    ``1 - ci_level``, found on a grid and refined by bisection.

    ``p_value`` tests ``null_effect``. Inside the grid that value is a grid point
    of its own, so the interval holds it exactly when ``p_value`` does not
    reject it.

    The refit is the backend's model of the path: ``run_scm`` with every period
    as pre-period for the ``run_scm`` backends. For ``sdid`` it is an intercept
    plus simplex unit weights, without sdid's ridge ``T * zeta_omega**2``. The
    ridge serves sdid's ATT estimate, which the time weights then debias. It
    grows with ``T`` as the residual sum does, so a refit under it never reaches
    the donor combination and leaves part of the factor path in the residuals
    the test permutes. ``zeta_omega`` and ``zeta_lambda`` still shape the point
    estimate ``att``.

    For ``mcnnm`` the refit is MC-NNM's model, two-way fixed effects plus a
    low-rank term, fitted as in gsynth (Xu 2017). The donors' time effect and
    leading factors are estimated from the donors alone, with the rank cut at the
    noise floor of the singular values (Gavish & Donoho 2014). The treated path,
    lowered by ``tau_0``, is then regressed on them over every period. MC-NNM's
    own ``lam`` is chosen by CV to predict missing cells. With the treated path
    observed, it sat below the noise's singular values, and the refit residual was
    ``lam * (U V')`` of the treated column, not its noise.

    A rank-``k`` refit of the whole panel is the wrong fix. It lets the treated
    column turn a factor towards any shift imposed on it, so the test cannot
    reject. Its intervals were 9-19 noise standard deviations wide on persistent
    or short panels.

    The test is as good as the backend's model. ``did`` assumes parallel trends.
    On panels whose units load differently on common factors, its residuals
    carry the factors, and the test rejects a true null about twice as often as
    it should.

    The interval is the hull of the accepted set. ``ci_connected`` is False when
    the set has gaps, which come from p-values stepping around ``alpha`` near
    its edges.

    Tested on null panels: AR(1) noise (phi = 0.7), persistent common factors,
    20 donors, 300 panels per backend. There the nominal 95 % interval covered:

    * ``scm`` 0.97, ``ascm`` 0.96;
    * ``sdid`` 0.95. With the ridge in the refit it covered 0.91 (0.89 at
      phi = 0.3), and its interval was 7 % wider (41 % at phi = 0.3);
    * ``mcnnm`` 0.96, against 0.91 with the CV-``lam`` refit. Its interval was
      as wide as ``scm``'s.

    At the truth, the test rejected at a rate of 0.037 for ``robust``, 0.05 for
    ``mlscm`` (60 panels), 0.048 for ``abadie`` (400 panels) and 0.11 for ``did``.
    """
    from .run_scm import run_scm

    stat_mode, perm_mode, backend_eff = (
        (statistic or "mean").lower(),
        (permutation or "circular").lower(),
        (scm_backend or "ascm").lower(),
    )
    if stat_mode not in {"mean", "lp"}:
        raise ValueError(f"statistic must be 'mean' or 'lp', got {statistic!r}")
    if float(q_norm) <= 0.0:
        raise ValueError(f"q_norm must be positive, got {q_norm}")
    if perm_mode not in {"circular", "iid"}:
        raise ValueError(f"permutation must be 'circular' or 'iid', got {permutation!r}")
    if not (0.0 < float(ci_level) < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")

    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    if d[date_col].isna().any():
        raise ValueError(f"Invalid timestamps in `{date_col}`.")
    cutoff_ts = pd.to_datetime(cutoff_date)
    # a date-only string where the cutoff is midnight, else the full timestamp, so an
    # intraday cutoff is not moved to the start of its day in every refit
    cutoff_str = (
        cutoff_ts.strftime("%Y-%m-%d")
        if cutoff_ts == cutoff_ts.normalize()
        else cutoff_ts.isoformat()
    )
    base_kw = dict(scm_kwargs)

    if backend_eff == "sdid":
        from .sdid import sdid

        sdid_out = sdid(
            d,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            treated_unit=treated_unit,
            cutoff_date=cutoff_str,
            donors=donors,
            **base_kw,
        )
        unrest_df = sdid_out["synthetic"]
    else:
        unrest_df = run_scm(
            df=d,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            treated_unit=treated_unit,
            cutoff_date=cutoff_str,
            donors=donors,
            scm_backend=backend_eff,
            **base_kw,
        )

    eff_unrest = unrest_df["effect"].sort_index()
    dates_all = eff_unrest.index
    pre_mask = np.asarray(pd.to_datetime(dates_all) < cutoff_ts, dtype=bool)
    post_mask = ~pre_mask
    n_pre, n_post = int(pre_mask.sum()), int(post_mask.sum())
    if n_pre < 3 or n_post < 1:
        raise ValueError(
            f"conformal_inference requires >=3 pre and >=1 post rows, got ({n_pre}, {n_post})."
        )

    eff_pre, eff_post = (
        eff_unrest.to_numpy(dtype=float)[pre_mask],
        eff_unrest.to_numpy(dtype=float)[post_mask],
    )
    att, pre_rmse = float(np.nanmean(eff_post)), float(np.sqrt(np.nanmean(eff_pre**2)))
    se_init = float(newey_west_se_mean(eff_post)[0])
    if not np.isfinite(se_init) or se_init <= 0.0:
        se_init = float(np.nanstd(eff_pre, ddof=1) / np.sqrt(max(n_post, 1)))

    sym_cutoff_str = (
        pd.Timestamp(pd.to_datetime(d[date_col]).max()).normalize() + pd.Timedelta(days=2)
    ).strftime("%Y-%m-%d")
    treated_mask = (d[unit_col] == treated_unit) & (d[date_col] >= cutoff_ts)
    y_treated_post = d.loc[treated_mask, outcome_col].to_numpy(dtype=float)

    if backend_eff == "sdid":
        panel_all, donors_eff = pivot_panel(
            d,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            treated_unit=treated_unit,
            donors=donors,
            parse_dates=False,
        )
        panel_all = panel_all.reindex(dates_all)
        Y_co_all, y_tr_all_orig = (
            panel_all[donors_eff].to_numpy(dtype=float),
            panel_all[treated_unit].to_numpy(dtype=float),
        )
        finite_all = np.all(np.isfinite(Y_co_all), axis=1) & np.isfinite(y_tr_all_orig)
        Y_co_c_all = Y_co_all[finite_all] - Y_co_all[finite_all].mean(axis=0, keepdims=True)
    elif backend_eff == "mcnnm":
        from .variants import _donor_factor_basis

        panel_mc, donors_mc = pivot_panel(
            d,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            treated_unit=treated_unit,
            donors=donors,
            parse_dates=False,
        )
        panel_mc = panel_mc.reindex(dates_all)
        D_mc = panel_mc[donors_mc].to_numpy(dtype=float)
        y_mc = panel_mc[treated_unit].to_numpy(dtype=float)
        X_mc, _ = _donor_factor_basis(D_mc, np.isfinite(D_mc))
        obs_mc = np.isfinite(y_mc)

    T, post_pos, rng = (
        len(dates_all),
        np.flatnonzero(post_mask),
        np.random.default_rng(random_state),
    )
    shifts: np.ndarray[Any, Any]
    if perm_mode == "circular":
        if n_perm is None or int(n_perm) >= T:
            shifts = np.arange(T, dtype=int)
        elif int(n_perm) <= 1:
            shifts = np.array([0], dtype=int)
        else:
            shifts = np.concatenate(
                [
                    np.array([0], dtype=int),
                    rng.choice(np.arange(1, T, dtype=int), size=int(n_perm) - 1, replace=False),
                ]
            )
        n_perm_eff, iid_perms = int(shifts.size), None
    else:
        n_perm_eff = max(2, int(n_perm) if n_perm is not None else 500)
        iid_perms = [np.arange(T, dtype=int)] + [rng.permutation(T) for _ in range(n_perm_eff - 1)]
        shifts = np.empty(0, dtype=int)

    def _refit_null_residuals(tau_0: float) -> np.ndarray:
        if backend_eff == "sdid":
            # sdid's model of the path: intercept plus simplex unit weights. Its ridge,
            # T * zeta_omega^2, is left out here. The ridge serves the ATT estimate, which
            # the time weights then debias; it grows with T as the residual sum does, so a
            # refit under it never reaches the donor combination and leaves part of the
            # factor path in the residuals the test permutes. On the null panels of the
            # docstring that took the test's size from 0.05 to 0.09.
            y_null = y_tr_all_orig.copy()
            y_null[post_mask] -= float(tau_0)
            omega = solve_simplex_weights_fast(
                Y_co_c_all,
                y_null[finite_all] - float(np.mean(y_null[finite_all])),
            )
            return y_null - (
                float(np.mean(y_null[finite_all] - Y_co_all[finite_all] @ omega)) + Y_co_all @ omega
            )
        if backend_eff == "mcnnm":
            # MC-NNM's model, two-way fixed effects plus a low-rank term, fitted as in
            # gsynth: the time effect and factors come from the donors, at the rank of
            # the noise floor, and the treated path is regressed on them. MC-NNM's own
            # lambda is chosen by CV to predict missing cells. With the treated path
            # observed, the CV lambda sat below the noise's singular values, and the
            # residual was lambda * (U V')_treated, not the treated unit's noise. On the
            # null panels of the docstring that took the test's size from 0.05 to 0.09.
            y_null = y_mc.copy()
            y_null[post_mask] -= float(tau_0)
            beta = np.linalg.lstsq(X_mc[obs_mc], y_null[obs_mc], rcond=None)[0]
            return np.where(obs_mc, y_null - X_mc @ beta, np.nan)
        d_null = d.copy()
        d_null.loc[treated_mask, outcome_col] = y_treated_post - float(tau_0)
        syn_null = run_scm(
            df=d_null,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            treated_unit=treated_unit,
            cutoff_date=sym_cutoff_str,
            donors=donors,
            scm_backend=backend_eff,
            **base_kw,
        )
        return syn_null["effect"].reindex(dates_all).to_numpy(dtype=float)

    from ..core.rust_accel import rust_perm_stats

    iid_idx: np.ndarray | None = None

    def _iid_idx() -> np.ndarray:
        nonlocal iid_idx
        if iid_idx is None:
            iid_idx = np.stack([p_idx[post_pos] for p_idx in iid_perms or []])
        return iid_idx

    def _eval_null(tau_0: float) -> tuple[float, np.ndarray]:
        u = _refit_null_residuals(tau_0)
        s_obs = _stat_value(u[post_pos], stat_mode, q_norm)
        if not np.isfinite(s_obs):
            return float("nan"), u
        fast = rust_perm_stats(
            u,
            post_pos,
            lp=stat_mode == "lp",
            q=float(q_norm),
            shifts=shifts if perm_mode == "circular" else None,
            idx=None if perm_mode == "circular" else _iid_idx,
        )
        if fast is not None:
            fin = fast[np.isfinite(fast)]
            return (float(np.mean(fin >= (s_obs - 1e-12))) if fin.size else float("nan")), u
        n_items = int(shifts.size) if perm_mode == "circular" else len(iid_perms or [])
        stats_arr, chunk = (
            np.empty(n_items, dtype=float),
            max(1, min(n_items, 262_144 // max(int(post_pos.size), 1))),
        )
        u2 = np.concatenate([u, u]) if perm_mode == "circular" else u
        for start in range(0, n_items, chunk):
            end = min(start + chunk, n_items)
            block = (
                u2[post_pos[None, :] + shifts[start:end, None]]
                if perm_mode == "circular"
                else np.asarray(
                    [u[p_idx][post_pos] for p_idx in (iid_perms or [])[start:end]], dtype=float
                )
            )
            stats_arr[start:end] = _stat_values_2d(block, stat_mode, q_norm)
        fin = stats_arr[np.isfinite(stats_arr)]
        return (float(np.mean(fin >= (s_obs - 1e-12))) if fin.size else float("nan")), u

    p_null, _ = _eval_null(float(null_effect))
    alpha, half_span, n_pts = (
        1.0 - float(ci_level),
        4.0 * max(se_init, pre_rmse / np.sqrt(max(n_post, 1)), 0.1 * max(abs(att), 1.0), 1e-2),
        max(9, int(grid_points)),
    )
    cache: dict[float, float] = {round(float(null_effect), 12): p_null}

    def _p_cached(tau_val: float) -> float:
        key = round(float(tau_val), 12)
        if key not in cache:
            cache[key] = _eval_null(float(tau_val))[0]
        return cache[key]

    taus = np.linspace(att - half_span, att + half_span, n_pts)
    pvals = np.array([_p_cached(t) for t in taus], dtype=float)
    if n_perm_eff > int(np.ceil(1.0 / max(alpha, 1e-12))):
        n_ext = max(4, n_pts // 2)
        for _ in range(4):
            exp_l, exp_r = (
                np.isfinite(pvals[0]) and pvals[0] > alpha,
                np.isfinite(pvals[-1]) and pvals[-1] > alpha,
            )
            if not (exp_l or exp_r):
                break
            half_span *= 2.0
            parts_t, parts_p = [], []
            if exp_l:
                lt = np.linspace(att - half_span, float(taus[0]), n_ext + 1)[:-1]
                parts_t.append(lt)
                parts_p.append(np.array([_p_cached(t) for t in lt], dtype=float))
            parts_t.append(taus)
            parts_p.append(pvals)
            if exp_r:
                rt = np.linspace(float(taus[-1]), att + half_span, n_ext + 1)[1:]
                parts_t.append(rt)
                parts_p.append(np.array([_p_cached(t) for t in rt], dtype=float))
            taus, pvals = np.concatenate(parts_t), np.concatenate(parts_p)

    # The tested null is a grid point whenever it lies inside the grid, so the interval
    # holds it exactly when ``p_value`` does not reject it. With a near exact fit the
    # accepted set can be narrower than the grid step and fall between two points.
    null_f = float(null_effect)
    if taus[0] < null_f < taus[-1] and not np.any(np.isclose(taus, null_f, rtol=0.0, atol=1e-12)):
        at = int(np.searchsorted(taus, null_f))
        taus, pvals = np.insert(taus, at, null_f), np.insert(pvals, at, p_null)
    accepted, ci_connected = np.flatnonzero(np.isfinite(pvals) & (pvals > alpha)), True
    if accepted.size == 0:
        ci_low = ci_high = float(
            taus[int(np.nanargmax(pvals)) if np.any(np.isfinite(pvals)) else n_pts // 2]
        )
    else:
        # The confidence set is every accepted tau_0. Gaps in it come from p-values
        # that step around alpha near its edges, so the interval is its hull, which
        # covers whenever the set does; ``ci_connected`` says whether there were gaps.
        ci_connected = bool(np.all(np.diff(accepted) == 1))
        lo_i, hi_i = int(accepted[0]), int(accepted[-1])
        ci_low, ci_high = float(taus[lo_i]), float(taus[hi_i])

        def _bisect(a: float, b: float, keep_right: bool) -> float:
            for _ in range(8):
                mid = 0.5 * (a + b)
                if (_p_cached(mid) > alpha) == keep_right:
                    b = mid
                else:
                    a = mid
            return float(b if keep_right else a)

        if lo_i > 0:
            ci_low = _bisect(float(taus[lo_i - 1]), float(taus[lo_i]), True)
        if hi_i < len(taus) - 1:
            ci_high = _bisect(float(taus[hi_i]), float(taus[hi_i + 1]), False)

    pointwise_df: pd.DataFrame | None = None
    if pointwise:
        _, u_att = _eval_null(att)
        fin_u = np.abs(u_att[np.isfinite(u_att)])
        pointwise_df = pd.DataFrame({"effect": eff_post}, index=dates_all[post_mask])
        if fin_u.size > 0:
            q_pt = float(
                np.quantile(
                    fin_u,
                    min(1.0, float(np.ceil((1.0 - alpha) * (fin_u.size + 1))) / float(fin_u.size)),
                )
            )
            pointwise_df["lower"], pointwise_df["upper"] = eff_post - q_pt, eff_post + q_pt
        else:
            pointwise_df["lower"] = pointwise_df["upper"] = np.nan

    return {
        "att": att,
        "low": float(min(ci_low, ci_high)),
        "high": float(max(ci_low, ci_high)),
        "p_value": float(p_null),
        "null_effect": float(null_effect),
        "ci_level": float(ci_level),
        "n_pre": n_pre,
        "n_post": n_post,
        "n_perm": n_perm_eff,
        "permutation": perm_mode,
        "refit": True,
        "ci_connected": ci_connected,
        "grid": pd.DataFrame({"tau": taus, "p_value": pvals}),
        "pointwise": pointwise_df,
    }


def rmspe_ratio_test(placebo_space_out: Mapping[str, Any], cutoff_date: str) -> dict[str, Any]:
    """Abadie's post/pre RMSPE-ratio placebo significance test."""
    if "treated" not in placebo_space_out:
        raise ValueError("`placebo_space_out` must contain a 'treated' DataFrame.")
    cutoff_ts = pd.to_datetime(cutoff_date)

    def _ratio(s: pd.Series) -> float:
        pre, post = (
            s[s.index.to_series() < cutoff_ts].dropna(),
            s[s.index.to_series() >= cutoff_ts].dropna(),
        )
        if pre.empty or post.empty:
            return np.nan
        pre_r = float(np.sqrt(np.mean(pre.to_numpy(dtype=float) ** 2)))
        return (
            float(np.sqrt(np.mean(post.to_numpy(dtype=float) ** 2))) / pre_r
            if pre_r > 0
            else np.nan
        )

    treated_ratio = _ratio(placebo_space_out["treated"]["effect"])
    ratios = pd.Series(
        {
            u: _ratio(
                f["effect"] if "effect" in f.columns else (f[u] if u in f.columns else f.iloc[:, 0])
            )
            for u, f in (placebo_space_out.get("placebos") or {}).items()
        },
        name="rmspe_ratio",
    ).dropna()
    if ratios.empty or not np.isfinite(treated_ratio):
        return {
            "treated_ratio": treated_ratio,
            "placebo_ratios": ratios,
            "p_value": float("nan"),
            "rank": 1 if ratios.empty and np.isfinite(treated_ratio) else float("nan"),
        }
    p_value = float(
        (np.sum(ratios.to_numpy(dtype=float) >= float(treated_ratio)) + 1.0) / (ratios.size + 1.0)
    )
    all_sorted = np.sort(np.concatenate([ratios.values, [treated_ratio]]))[::-1]
    return {
        "treated_ratio": float(treated_ratio),
        "placebo_ratios": ratios,
        "p_value": p_value,
        "rank": int(np.searchsorted(-all_sorted, -treated_ratio) + 1),
    }
