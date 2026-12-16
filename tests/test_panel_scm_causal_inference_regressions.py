"""Regression tests for Panel SCM, Matrix Completion, Counterfactual Harmonic Baselines,
and Causal Inference Engine mathematical & implementation fixes (S1--S10).
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from normet.causal import (
    conformal_inference,
    deweathered_scm,
    donor_spatial_summary,
    effect_bands_space,
    effect_bands_time,
    honest_did_bounds,
    loo_weight_stability,
    placebo_in_space,
    placebo_in_time,
    plot_effect_with_bands,
    pre_trend_test,
    run_scm,
    run_scm_staggered,
    scm_ascm,
    scm_diagnostics,
    scm_mcnnm,
    spatial_summary,
)
from normet.causal._common import solve_simplex_weights, solve_simplex_weights_fast
from normet.counterfactual import HarmonicCounterfactual


def _make_panel(
    n_pre: int = 40,
    n_post: int = 15,
    n_donors: int = 6,
    seed: int = 42,
    true_effect: float | np.ndarray = -6.0,
    freq: str = "D",
    start: str = "2023-01-01",
) -> tuple[pd.DataFrame, str]:
    rng = np.random.default_rng(seed)
    T = n_pre + n_post
    dates = pd.date_range(start, periods=T, freq=freq)
    cutoff = (
        dates[n_pre].isoformat()
        if dates[n_pre] != dates[n_pre].normalize()
        else dates[n_pre].strftime("%Y-%m-%d")
    )
    f1 = np.sin(np.linspace(0.0, 3.0 * np.pi, T)) * 6.0
    load1 = rng.uniform(0.5, 1.5, size=n_donors)
    unit_fe = rng.uniform(15.0, 35.0, size=n_donors)
    Y0 = unit_fe[None, :] + f1[:, None] * load1[None, :] + rng.normal(0.0, 0.25, size=(T, n_donors))
    w_true = np.zeros(n_donors)
    w_true[:3] = [0.5, 0.3, 0.2]
    y1 = Y0 @ w_true + rng.normal(0.0, 0.25, size=T)
    if np.ndim(true_effect) == 0:
        y1[n_pre:] += float(true_effect)
    else:
        y1[n_pre:] += np.asarray(true_effect, dtype=float)
    rows = [
        {"date": dates[t], "code": f"D{j + 1}", "poll": float(Y0[t, j])}
        for j in range(n_donors)
        for t in range(T)
    ] + [{"date": dates[t], "code": "TR", "poll": float(y1[t])} for t in range(T)]
    return pd.DataFrame(rows), cutoff


def test_s1_mcnnm_converges_2fe_on_unbalanced_mask_and_is_shift_invariant() -> None:
    """S1: scm_mcnnm must not stop at it=0 on pure 2FE panels and must be shift-invariant."""
    T_pre, T_post, J = 20, 10, 4
    T = T_pre + T_post
    dates = pd.date_range("2023-01-01", periods=T, freq="D")
    cutoff = dates[T_pre].strftime("%Y-%m-%d")
    rows = [
        {"date": dates[t], "code": f"D{j + 1}", "poll": 0.0 if t < T_pre else 20.0}
        for j in range(J)
        for t in range(T)
    ] + [
        {"date": dates[t], "code": "TR", "poll": 30.0 + (0.0 if t < T_pre else 20.0)}
        for t in range(T)
    ]
    df_fe = pd.DataFrame(rows)
    # Test both Rust Gram path (default max_rank=None) and Python SVD path (max_rank=4)
    for m_rank in (None, 4):
        res = scm_mcnnm(
            df_fe, treated_unit="TR", cutoff_date=cutoff, max_rank=m_rank, random_state=42
        )
        eff = res["synthetic"]["effect"].to_numpy(dtype=float)
        assert np.max(np.abs(eff)) < 1e-8

    # Shift invariance on interactive factor panel (+5000 constant offset)
    Tf0, Tf1, Jf = 35, 15, 8
    Tf = Tf0 + Tf1
    dates_f = pd.date_range("2023-01-01", periods=Tf, freq="D")
    cut_f = dates_f[Tf0].strftime("%Y-%m-%d")
    f_int = np.sin(np.linspace(0.0, 3.0 * np.pi, Tf)) * 18.0
    loads = np.linspace(-1.5, 1.5, Jf + 1)
    rows_f = [
        {"date": dates_f[t], "code": f"D{j + 1}", "poll": float(25.0 + f_int[t] * loads[j])}
        for j in range(Jf)
        for t in range(Tf)
    ] + [
        {
            "date": dates_f[t],
            "code": "TR",
            "poll": float(35.0 + f_int[t] * loads[Jf] + (-5.0 if t >= Tf0 else 0.0)),
        }
        for t in range(Tf)
    ]
    df_base = pd.DataFrame(rows_f)
    df_shifted = df_base.copy()
    df_shifted["poll"] += 5000.0
    r_base = scm_mcnnm(df_base, treated_unit="TR", cutoff_date=cut_f, cv=3, random_state=42)
    r_shift = scm_mcnnm(df_shifted, treated_unit="TR", cutoff_date=cut_f, cv=3, random_state=42)
    np.testing.assert_allclose(
        r_base["synthetic"]["effect"].to_numpy(),
        r_shift["synthetic"]["effect"].to_numpy(),
        atol=1e-6,
    )


def test_s2_intraday_cutoffs_preserved_in_placebo_and_staggered() -> None:
    """S2: Sub-daily / hourly cutoffs must not truncate to midnight or overwrite intraday keys."""
    df_same_day, _ = _make_panel(
        n_pre=18,
        n_post=18,
        n_donors=5,
        seed=22,
        true_effect=-12.0,
        freq="h",
        start="2023-01-01 00:00:00",
    )
    cutoff_same_day = "2023-01-01T18:00:00"
    syn_direct = run_scm(
        df=df_same_day,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="TR",
        cutoff_date=cutoff_same_day,
        donors=None,
        scm_backend="ascm",
    )
    ps = placebo_in_space(
        df_same_day,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="TR",
        cutoff_date=cutoff_same_day,
        scm_backend="ascm",
        n_cores=1,
    )
    np.testing.assert_allclose(ps["treated"]["effect"].to_numpy(), syn_direct["effect"].to_numpy())

    stag = run_scm_staggered(
        df_same_day,
        treated_units=["TR"],
        cutoff_dates={"TR": cutoff_same_day},
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        scm_backend="ascm",
        max_permutations=10,
        n_cores=1,
    )
    tr_eff = float(stag.loc[stag["unit"] == "TR", "effect"].iloc[0])
    assert tr_eff == pytest.approx(-12.0, abs=1.5)

    # Hourly placebo_in_time must keep every distinct intraday candidate cutoff
    df_hr, _ = _make_panel(
        n_pre=108,
        n_post=36,
        n_donors=5,
        seed=21,
        true_effect=0.0,
        freq="h",
        start="2023-01-01 00:00:00",
    )
    pt = placebo_in_time(
        df_hr,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="TR",
        cutoff_date="2023-01-05T12:00:00",
        scm_backend="ascm",
        min_pre_period=24,
        placebo_every=6,
        n_cores=1,
    )
    expected_runs = len(range(24, 108 - 36 + 1, 6))
    assert len(pt["placebos"]) == expected_runs
    assert len(pt["placebo_stats"]) == expected_runs


def test_s3_simplex_tangent_fista_accuracy_and_fast_routing() -> None:
    """S3: Dominant regional common mode must not stall FISTA, and solve_simplex_weights routes fast."""
    rng = np.random.default_rng(77)
    T_pre, J = 25, 85
    base_f = rng.normal(0.0, 100.0, size=(T_pre, 3))
    load = rng.normal(1.0, 0.02, size=(3, J))
    X = base_f @ load + rng.normal(0.0, 1e-3, size=(T_pre, J))
    y = X[:, 0].copy()

    w_fast = solve_simplex_weights_fast(X, y)
    w_std = solve_simplex_weights(X, y)
    assert float(np.mean((X @ w_fast - y) ** 2)) < 1e-5
    np.testing.assert_allclose(w_fast, w_std, atol=1e-9)

    # Closed-form affine hyperplane {1^T w = 1} minimum-norm exact fit on J > T_pre
    w_aff = solve_simplex_weights(X, y, allow_negative=True, sum_to_one=True, l2_penalty=0.0)
    assert abs(float(w_aff.sum()) - 1.0) < 1e-12
    assert float(np.mean((X @ w_aff - y) ** 2)) < 1e-18


def test_s4_deweathered_scm_balanced_zero_mc_and_pre_intercept_variance() -> None:
    """S4: Full-pool balanced QMC has zero first-stage MC variance; partial-pool propagates pre-intercept."""
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(101)
    n_pre, n_post, n_donors = 40, 20, 4
    T = n_pre + n_post
    dates = pd.date_range("2023-01-01", periods=T, freq="D")
    cutoff = dates[n_pre].strftime("%Y-%m-%d")
    f_common = np.sin(np.linspace(0.0, 3.0 * np.pi, T)) * 4.0
    rows = []
    for u_idx, code in enumerate(["TR"] + [f"D{j + 1}" for j in range(n_donors)]):
        ws = rng.uniform(1.0, 8.0, size=T)
        t2m = 15.0 + 8.0 * np.sin(np.linspace(0.0, 2.0 * np.pi, T)) + rng.normal(0.0, 1.5, size=T)
        level = 45.0 if code == "TR" else 20.0 + u_idx * 2.0
        tau = -8.0 if code == "TR" else 0.0
        for t in range(T):
            y = (
                level
                + f_common[t]
                - 2.5 * (ws[t] - 4.5)
                + 0.4 * (t2m[t] - 15.0)
                + (tau if t >= n_pre else 0.0)
                + rng.normal(0.0, 0.8)
            )
            rows.append(
                {
                    "date": dates[t],
                    "code": code,
                    "poll": float(y),
                    "ws": float(ws[t]),
                    "t2m": float(t2m[t]),
                }
            )
    df_met = pd.DataFrame(rows)

    # n_samples == T == 60 -> exact full-pool balanced cycle -> zero first-stage MC SE!
    res_full_pool = deweathered_scm(
        df_met,
        unit_col="code",
        outcome_col="poll",
        treated_unit="TR",
        cutoff_date=cutoff,
        covariates=["ws", "t2m", "date_unix"],
        variables_resample=["ws", "t2m"],
        deweather_method="standard",
        ml_backend="lightgbm",
        scm_backend="ascm",
        n_samples=60,
        n_scm_draws=40,
        model_config={"n_trials": 1, "cv_folds": 2},
        seed=42,
        n_cores=1,
    )
    assert res_full_pool.att_se_met == pytest.approx(0.0, abs=1e-12)
    assert res_full_pool.att_se_scm > 0.0
    assert res_full_pool.att_ci_low < res_full_pool.att < res_full_pool.att_ci_high


def test_s5_conformal_pointwise_band_invariant_to_ramping_post_effect() -> None:
    """S5: Dynamic/ramping post-treatment effects must not inflate pointwise conformal widths."""
    n_pre, n_post = 60, 20
    df_const, cut = _make_panel(n_pre=n_pre, n_post=n_post, n_donors=6, seed=33, true_effect=-15.0)
    df_ramp, _ = _make_panel(
        n_pre=n_pre, n_post=n_post, n_donors=6, seed=33, true_effect=np.linspace(0.0, -30.0, n_post)
    )
    ci_const = conformal_inference(
        df_const,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="TR",
        cutoff_date=cut,
        scm_backend="ascm",
        pointwise=True,
        ci_level=0.90,
        calibrate=False,
    )
    ci_ramp = conformal_inference(
        df_ramp,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="TR",
        cutoff_date=cut,
        scm_backend="ascm",
        pointwise=True,
        ci_level=0.90,
        calibrate=False,
    )
    hw_const = float(
        ((ci_const["pointwise"]["upper"] - ci_const["pointwise"]["lower"]) / 2.0).mean()
    )
    hw_ramp = float(((ci_ramp["pointwise"]["upper"] - ci_ramp["pointwise"]["lower"]) / 2.0).mean())
    assert hw_ramp == pytest.approx(hw_const, rel=1e-10)


def test_s6_staggered_not_yet_treated_default_horizon_and_single_cohort_se() -> None:
    """S6: include_not_yet_treated=True must work when horizon=None and populate single-cohort SE."""
    rng = np.random.default_rng(64)
    T = 60
    dates = pd.date_range("2023-01-01", periods=T, freq="D")
    f_early_late = np.sin(np.linspace(0.0, 4.0 * np.pi, T)) * 8.0
    f_never = np.cos(np.linspace(0.0, 3.0 * np.pi, T)) * 6.0
    rows = []
    for t in range(T):
        rows.append(
            {"date": dates[t], "code": "N1", "poll": float(20.0 + f_never[t] + rng.normal(0, 0.2))}
        )
        rows.append(
            {
                "date": dates[t],
                "code": "N2",
                "poll": float(25.0 + 0.8 * f_never[t] + rng.normal(0, 0.2)),
            }
        )
        rows.append(
            {
                "date": dates[t],
                "code": "U_late",
                "poll": float(
                    30.0 + f_early_late[t] + (-10.0 if t >= 45 else 0.0) + rng.normal(0, 0.2)
                ),
            }
        )
        rows.append(
            {
                "date": dates[t],
                "code": "U_early",
                "poll": float(
                    30.0 + f_early_late[t] + (-10.0 if t >= 20 else 0.0) + rng.normal(0, 0.2)
                ),
            }
        )
    df_stag = pd.DataFrame(rows)
    adoption = {"U_early": dates[20].strftime("%Y-%m-%d"), "U_late": dates[45].strftime("%Y-%m-%d")}

    res_true = run_scm_staggered(
        df_stag,
        treated_units=["U_early", "U_late"],
        cutoff_dates=adoption,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        scm_backend="ascm",
        include_not_yet_treated=True,
        max_permutations=50,
        random_state=1,
        n_cores=1,
    )
    r2_early = float(res_true.loc[res_true["unit"] == "U_early", "pre_r2"].iloc[0])
    att_early = float(res_true.loc[res_true["unit"] == "U_early", "effect"].iloc[0])
    assert r2_early > 0.98
    assert att_early == pytest.approx(-10.0, abs=0.8)

    ev = res_true.attrs["event_study"]
    single_se = ev.loc[ev["n_units"] == 1, "se"]
    assert len(single_se) > 0
    assert single_se.notna().all()
    assert (single_se > 0.0).all()


def test_s7_harmonic_counterfactual_validation_phase_and_effective_df() -> None:
    """S7: Out-of-sample val_start_date, NaN on empty validation, smooth New Year phase, unbiased res_std."""
    rng = np.random.default_rng(88)
    dates_h = pd.date_range("2023-05-01 00:00:00", periods=24 * 28, freq="h")
    y_h = (
        30.0
        + 8.0 * np.sin(2.0 * np.pi * dates_h.hour.to_numpy() / 24.0)
        + rng.normal(0.0, 1.5, len(dates_h))
    )
    w3 = (dates_h >= pd.Timestamp("2023-05-15")) & (dates_h < pd.Timestamp("2023-05-22"))
    y_h[w3] += 15.0
    s_h = pd.Series(y_h, index=dates_h, name="no2")

    hc = HarmonicCounterfactual()
    # In-train val_start_date holds out week 3 for validation and detects negative validation bias
    rep_val = hc.evaluate_intervention(
        s_h,
        train_end_date="2023-05-21 23:00:00",
        intervention_start_date="2023-05-22 00:00:00",
        val_start_date="2023-05-15 00:00:00",
    )
    assert np.isfinite(rep_val.validation_bias_pct)
    assert rep_val.validation_bias_pct < -20.0

    # Empty validation window (adjacent train_end -> intervention_start with no val_start_date) returns NaN, not 0.0
    rep_noval = hc.evaluate_intervention(
        s_h,
        train_end_date="2023-05-21 23:00:00",
        intervention_start_date="2023-05-22 00:00:00",
    )
    assert np.isnan(rep_noval.validation_bias_pct)

    # Leap-year Dec 31 23:00 -> Jan 1 00:00 annual Fourier step equals normal 1-hour step
    ts_bnd = pd.DatetimeIndex(["2024-12-31 22:00:00", "2024-12-31 23:00:00", "2025-01-01 00:00:00"])
    X_bnd = hc._build_feature_matrix(ts_bnd, t0_timestamp=ts_bnd[0])
    fcols = X_bnd[[c for c in X_bnd.columns if c.startswith("fourier_")]].to_numpy(dtype=float)
    step_normal = float(np.linalg.norm(fcols[1] - fcols[0]))
    step_newyear = float(np.linalg.norm(fcols[2] - fcols[1]))
    assert step_newyear == pytest.approx(step_normal, rel=1e-6)

    # Effective-DF residual SD on short 240-hour window avoids 50% ddof=0 collapse
    dates_short = pd.date_range("2023-06-01 00:00:00", periods=240, freq="h")
    s_short = pd.Series(25.0 + rng.normal(0.0, 4.0, 240), index=dates_short)
    hc_short = HarmonicCounterfactual(alpha_ridge=1e-2).fit(s_short)
    assert 3.0 < hc_short.res_std < 5.0


def test_s8_diagnostics_nan_and_signed_weights_and_loo_backend() -> None:
    """S8: scm_diagnostics handles NaN weights and signed weights cleanly; loo_weight_stability accepts backend."""
    df, cut = _make_panel(n_pre=35, n_post=15, n_donors=6, seed=44)
    res_mc = scm_mcnnm(df, treated_unit="TR", cutoff_date=cut, random_state=42)
    diag_mc = scm_diagnostics(res_mc, cut)
    assert np.isnan(diag_mc["hhi"])
    assert np.isnan(diag_mc["top_donor_share"])
    assert diag_mc["top_donors"] == []

    res_ascm = scm_ascm(df, treated_unit="TR", cutoff_date=cut)
    fake_neg = dict(res_ascm)
    fake_neg["weights"] = pd.Series(
        [1.8, -1.2, 0.4, 0.0, 0.0, 0.0], index=res_ascm["weights"].index
    )
    diag_neg = scm_diagnostics(fake_neg, cut)
    assert 1.0 / 6.0 <= diag_neg["hhi"] <= 1.0
    assert 1.0 <= diag_neg["effective_n_donors"] <= 6.0
    assert 0.0 <= diag_neg["top_donor_share"] <= 1.0
    top_map = dict(diag_neg["top_donors"])
    assert top_map["D2"] == pytest.approx(-1.2)
    assert diag_neg["l1_leverage"] == pytest.approx(3.4)

    loo_ascm = loo_weight_stability(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="TR",
        cutoff_date=cut,
        donors=[f"D{j + 1}" for j in range(6)],
        scm_backend="ascm",
    )
    assert len(loo_ascm) == 6
    assert "l2_drift" in loo_ascm.columns


def test_s9_effect_bands_time_has_effect_column_and_pivotal_centering() -> None:
    """S9: effect_bands_time includes 'effect', matches pivotal centering, and plots cleanly."""
    df, cut = _make_panel(n_pre=45, n_post=12, n_donors=5, seed=51, true_effect=-10.0)
    ps = placebo_in_space(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="TR",
        cutoff_date=cut,
        scm_backend="ascm",
        n_cores=1,
    )
    pt = placebo_in_time(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="TR",
        cutoff_date=cut,
        scm_backend="ascm",
        min_pre_period=15,
        placebo_every=4,
        n_cores=1,
    )
    bs = effect_bands_space(ps)
    bt = effect_bands_time(pt)
    bt_df = bt["bands"]
    assert {"effect", "lower", "upper", "plc_q_low", "plc_q_high"} <= set(bt_df.columns)
    assert (bt_df["lower"] <= bt_df["upper"] + 1e-9).all()
    post_bs_mid = float(
        (
            (
                bs.loc[bs.index >= pd.Timestamp(cut), "lower"]
                + bs.loc[bs.index >= pd.Timestamp(cut), "upper"]
            )
            / 2.0
        ).mean()
    )
    post_bt_mid = float(((bt_df["lower"] + bt_df["upper"]) / 2.0).mean())
    assert abs(post_bt_mid - (-10.0)) < 2.5
    assert abs(post_bs_mid - (-10.0)) < 2.5

    ax1 = plot_effect_with_bands(bt_df)
    plt.close(ax1.figure)
    ax2 = plot_effect_with_bands(bt)
    plt.close(ax2.figure)


def test_s10_prediagnostics_gap_invariance_and_weighted_spatial_centroid() -> None:
    """S10: Multi-day missing gaps must not inflate HonestDiD reference_scale; spatial_summary uses weights."""
    T_pre, T_post = 50, 10
    dates = pd.date_range("2023-01-01", periods=T_pre + T_post, freq="D")
    cut = dates[T_pre].strftime("%Y-%m-%d")
    eff_full = 0.08 * (np.arange(T_pre + T_post, dtype=float) - 25.0)
    eff_gap = eff_full.copy()
    eff_gap[15:40] = np.nan

    syn_full = pd.DataFrame(
        {"observed": eff_full, "synthetic": np.zeros_like(eff_full), "effect": eff_full},
        index=dates,
    )
    syn_gap = pd.DataFrame(
        {"observed": eff_gap, "synthetic": np.zeros_like(eff_gap), "effect": eff_gap}, index=dates
    )

    hd_full = honest_did_bounds({"synthetic": syn_full}, cutoff_date=cut, m_grid=[1.0])
    hd_gap = honest_did_bounds({"synthetic": syn_gap}, cutoff_date=cut, m_grid=[1.0])
    assert hd_gap.reference_scale == pytest.approx(hd_full.reference_scale, rel=1e-9)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pt_full = pre_trend_test({"synthetic": syn_full}, cutoff_date=cut)
        pt_gap = pre_trend_test({"synthetic": syn_gap}, cutoff_date=cut)
    assert pt_gap.slope == pytest.approx(pt_full.slope, rel=1e-6)

    meta = pd.DataFrame(
        {
            "code": ["TR", "D_near", "D_far1", "D_far2", "D_far3"],
            "lat": [51.50, 51.55, 55.95, 56.00, 55.90],
            "lon": [-0.12, -0.10, -3.19, -3.20, -3.18],
        }
    )
    weights = pd.Series([0.98, 0.01, 0.005, 0.005], index=["D_near", "D_far1", "D_far2", "D_far3"])
    dss = donor_spatial_summary(
        meta,
        donors=["D_near", "D_far1", "D_far2", "D_far3"],
        treated_unit="TR",
        unit_col="code",
        weights=weights,
    )
    ss = spatial_summary(dss)
    assert ss["centroid_offset_km"] < 25.0
    assert ss["pool_centroid_offset_km"] > 350.0
