"""Regression tests for Item 6 mathematical audit fixes (L1-L6):
Safe-Rust LAPACK-dsteqr Implicit Symmetric QL & Power-of-Two Equilibration (symeig.rs, blas.rs),
Harmonic Counterfactual Paired Missing-Value Means & Boundary Covariate Isolation (harmonic.py),
Diagnostics Log-Model Scale Alignment, Support kNN LOO/NaN Handling & [0,1] Bounds (diagnostics.py),
and LightGBM Categorical/Numeric Missing-Value Parity & Monotone Physics Constraints (lgb_backend.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from normet.analysis.diagnostics import (
    counterfactual_separability_audit,
    diagnose_normalisation,
    support_audit,
)
from normet.backends.lgb_backend import train_lgb
from normet.counterfactual.harmonic import HarmonicCounterfactual
from normet.utils._rust import rust_core
from normet.utils.prepare import log1p_target


def test_l1_rust_gram_eigh_graded_multiscale_and_extreme_exponent_stability() -> None:
    """L1: Safe-Rust gram_eigh/sym_eigh solves 1e18-to-1 graded blocks & 1e-155..1e150 scales accurately."""
    pytest.importorskip("normet_rust")
    rc = rust_core()
    X_graded = np.array(
        [
            [1.0e9, 0.0, 0.0],
            [0.0, np.sqrt(1.5), np.sqrt(1.5)],
            [0.0, np.sqrt(0.5), -np.sqrt(0.5)],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    G_true = X_graded.T @ X_graded
    w_rs, v_rs, rows_side = rc.gram_eigh(np.ascontiguousarray(X_graded))
    assert not rows_side
    np.testing.assert_allclose(w_rs[:2], [1.0, 3.0], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(w_rs[2], 1.0e18, rtol=1e-13)
    # Verify exact eigenpair residuals ||G v_k - w_k v_k||_2 on the O(1) subspace
    for k in (0, 1):
        res_norm = float(np.linalg.norm(G_true @ v_rs[:, k] - w_rs[k] * v_rs[:, k]))
        assert res_norm < 1e-12

    # Extreme scales (1e-155 subnormal Gram and 1e150 near-DBL_MAX Gram)
    base = np.array([[1.0, 2.0], [2.0, 1.0], [1.0, -1.0]], dtype=np.float64)
    w_base, _, _ = rc.gram_eigh(np.ascontiguousarray(base))
    for scale in (1.0e-155, 1.0e150):
        w_sc, v_sc, _ = rc.gram_eigh(np.ascontiguousarray(base * scale))
        assert np.isfinite(w_sc).all() and np.isfinite(v_sc).all()
        np.testing.assert_allclose(w_sc, w_base * (scale * scale), rtol=1e-12)


def test_l2_harmonic_paired_nan_impact_cov_boundary_isolation_and_default_t0() -> None:
    """L2: Post-intervention NaNs never flip net_impact sign, covs do not bfill across interv_ts, & predict defaults t0."""
    idx = pd.date_range("2023-01-01", periods=24 * 60, freq="h")
    is_day = (idx.hour >= 8) & (idx.hour < 20)
    bau_true = np.where(is_day, 60.0, 20.0)
    interv_ts = pd.Timestamp("2023-02-01")
    y_true = bau_true + np.where(idx >= interv_ts, -10.0, 0.0)
    s = pd.Series(y_true, index=idx, dtype=float)
    # Nighttime outage during post-intervention window
    s.loc[(idx >= interv_ts) & (~is_day)] = np.nan

    cov_leak = pd.DataFrame({"x": np.ones(len(idx))}, index=idx)
    cov_leak.loc[idx == pd.Timestamp("2023-01-31 23:00"), "x"] = np.nan
    cov_leak.loc[idx >= interv_ts, "x"] = 101.0

    hc = HarmonicCounterfactual(
        n_harmonics=1, alpha_ridge=1e-4, include_trend=False, standardize_covariates=False
    )
    res = hc.evaluate_intervention(
        s,
        train_end_date="2023-01-28",
        intervention_start_date="2023-02-01",
        covariates=cov_leak,
    )
    assert float(res.summary_metrics["net_impact_ugm3"]) == pytest.approx(-10.0, abs=0.05)
    assert float(res.summary_metrics["net_impact_pct"]) == pytest.approx(-100.0 / 6.0, abs=0.2)
    assert np.isfinite(float(res.summary_metrics["net_impact_hac_se"]))

    # Pre-intervention boundary missing covariate must NOT interpolate/bfill from post-intervention 101.0
    X_split = hc._build_feature_matrix(
        idx, t0_timestamp=idx[0], covariates=cov_leak, split_cov_at=interv_ts
    )
    assert float(X_split.loc[pd.Timestamp("2023-01-31 23:00"), "cov_x"]) == pytest.approx(1.0)

    # Default t0_timestamp in predict() preserves accumulated linear trend
    idx_tr = pd.date_range("2021-01-01", periods=24 * 365, freq="h")
    t_yr = (idx_tr - idx_tr[0]).total_seconds().to_numpy() / (3600.0 * 8766.0)
    s_trend = pd.Series(20.0 + 15.0 * t_yr, index=idx_tr)
    hc_tr = HarmonicCounterfactual(n_harmonics=1, alpha_ridge=1e-6, include_trend=True).fit(s_trend)
    fut = pd.date_range("2023-01-01", periods=24, freq="h")
    pred_default_t0 = hc_tr.predict(fut)
    pred_explicit_t0 = hc_tr.predict(fut, t0_timestamp=idx_tr[0])
    pd.testing.assert_series_equal(pred_default_t0, pred_explicit_t0)
    assert float(pred_default_t0.iloc[0]) == pytest.approx(50.0, abs=0.2)


def test_l3_diagnose_normalisation_log_model_backtransform_and_nan_mrf_str() -> None:
    """L3: diagnose_normalisation back-transforms log1p model predictions & formats NaN MRF cleanly."""
    rng = np.random.default_rng(71)
    n = 120
    dates = pd.date_range("2024-03-01", periods=n, freq="h")
    ws = rng.uniform(1.0, 10.0, n)
    t2m = rng.normal(18.0, 4.0, n)
    y_phys = np.exp(3.4 - 0.12 * ws + 0.04 * t2m + rng.normal(0.0, 0.03, n))
    df_raw = pd.DataFrame({"date": dates, "value": y_phys, "ws": ws, "t2m": t2m})
    df_prelog = log1p_target(df_raw.copy(), "value")

    class _ExactLogOracleModel:
        backend = "flaml"
        feature_names_in_ = ("ws", "t2m")

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            val_p = np.exp(
                3.4 - 0.12 * X["ws"].to_numpy(dtype=float) + 0.04 * X["t2m"].to_numpy(dtype=float)
            )
            return np.log1p(val_p)

    df_norm = pd.DataFrame(
        {
            "date": dates,
            "observed": y_phys,
            "normalised": np.full(n, float(np.mean(y_phys))) + rng.normal(0.0, 0.5, n),
        }
    )
    diag = diagnose_normalisation(
        df_norm,
        df_prelog,
        met_cols=["ws", "t2m"],
        model=_ExactLogOracleModel(),
        nonlinear_mrf=False,
    )
    assert diag.residual_diagnostics is not None and diag.counterfactual_diagnostics is not None
    assert float(diag.residual_diagnostics["rmse"]) < 2.0
    assert float(diag.counterfactual_diagnostics["rc_score_linear"]) < 0.05
    assert not any("RC-score" in w for w in diag.warnings)

    df_const_met = pd.DataFrame({"date": dates[:20], "ws": np.ones(20)})
    df_const_norm = pd.DataFrame(
        {"date": dates[:20], "observed": y_phys[:20], "normalised": y_phys[:20]}
    )
    diag_nan_mrf = diagnose_normalisation(
        df_const_norm,
        df_const_met,
        met_cols=["ws"],
        nonlinear_mrf=False,
        audit_mediation=False,
        audit_eiv=False,
    )
    assert "nan%" not in str(diag_nan_mrf)
    assert "MRF(lin)=n/a" in str(diag_nan_mrf)


def test_l4_l5_support_audit_nan_and_loo_symmetry_plus_separability_bounds_and_folds() -> None:
    """L4 & L5: support_audit flags NaN/outliers properly; separability bounds <= 1.0 & preserves folds."""
    rng = np.random.default_rng(64)
    pool = pd.DataFrame({"ws": rng.normal(5.0, 1.0, 100), "t2m": rng.normal(15.0, 3.0, 100)})
    df_nan_tgt = pd.DataFrame({"ws": np.full(20, np.nan), "t2m": np.full(20, np.nan)})
    sup_nan = support_audit(df_nan_tgt, pool, ["ws", "t2m"], k=5)
    assert sup_nan["support_fraction"] == 0.0
    assert sup_nan["extrapolation_rate"] == 1.0

    pool_outliers = pool.copy()
    pool_outliers.iloc[-2] = [30.0, 90.0]
    pool_outliers.iloc[-1] = [-20.0, -60.0]
    sup_self = support_audit(pool_outliers, pool_outliers, ["ws", "t2m"], k=1, quantile=0.95)
    assert sup_self["extrapolation_rate"] == pytest.approx(0.05, abs=0.015)

    n = 400
    w = rng.uniform(0.0, 1.0, n)
    eta = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    y_fact = 10.0 + 2.0 * w
    y_obs = y_fact + (w**4) * eta
    aud = counterfactual_separability_audit(
        y_obs, y_fact, w[:, None], nonlinear=True, n_boot=0, seed=1
    )
    assert 0.0 <= aud["interaction_rho_lb_raw"] <= 1.0
    assert 0.0 <= aud["interaction_w2_lb_raw"] <= 1.0

    custom_folds = [(np.arange(0, 150), np.arange(300, 399))]
    y_drift = y_fact + np.where(np.arange(n) < 250, 2.0 * w, 0.2 * w) + 0.2 * eta
    y_drift_1nan = y_drift.copy()
    y_drift_1nan[0] = np.nan
    aud_clean = counterfactual_separability_audit(
        y_drift[1:],
        y_fact[1:],
        w[1:, None],
        folds=[(np.arange(0, 149), np.arange(299, 398))],
        nonlinear=False,
        n_boot=0,
        seed=1,
    )
    aud_1nan = counterfactual_separability_audit(
        y_drift_1nan, y_fact, w[:, None], folds=custom_folds, nonlinear=False, n_boot=0, seed=1
    )
    assert aud_1nan["rc_score_linear"] == pytest.approx(aud_clean["rc_score_linear"], abs=1e-12)


def test_l6_lgb_categorical_missing_policy_parity_monotone_constraints_and_poisson_guard() -> None:
    """L6: LgbModel honours native_nan on numeric cols with categories, monotone_constraints, & poisson non-negativity."""
    rng = np.random.default_rng(19)
    n = 120
    ws = rng.uniform(0.5, 10.0, n)
    sector = pd.Categorical(
        rng.choice(["N", "E", "S", "W"], size=n), categories=["N", "E", "S", "W"]
    )
    y = 40.0 - 2.5 * ws + rng.normal(0.0, 5.0, n)
    df = pd.DataFrame({"value": y, "ws": ws, "sector": sector})

    mdl = train_lgb(
        df,
        target="value",
        covariates=["ws", "sector"],
        model_config={"n_trials": 1, "cv_folds": 2, "n_estimators": 15, "early_stopping_rounds": 0},
        seed=7,
        n_cores=1,
    )
    assert mdl.booster.num_trees() <= 15
    probe = pd.DataFrame(
        {
            "ws": [np.nan, 3.0],
            "sector": pd.Categorical(["N", np.nan], categories=["N", "E", "S", "W"]),
        }
    )
    arr_prep = mdl._prepare_array(probe)
    # Numeric NaN mapped to 0.0 under default native_nan=False; missing category stays NaN (not category 0!)
    assert arr_prep[0, 0] == 0.0
    assert np.isnan(arr_prep[1, 1])

    # Physics-guided monotone constraint (both dict and list supported): ws -> -1 (non-increasing)
    mdl_mono = train_lgb(
        df,
        target="value",
        covariates=["ws", "sector"],
        model_config={
            "n_trials": 1,
            "cv_folds": 2,
            "n_estimators": 30,
            "early_stopping_rounds": 0,
            "num_leaves_min": 15,
            "num_leaves_max": 20,
            "monotone_constraints": {"ws": -1},
        },
        seed=7,
        n_cores=1,
    )
    grid_df = pd.DataFrame(
        {
            "ws": np.linspace(0.5, 10.0, 80),
            "sector": pd.Categorical(["N"] * 80, categories=["N", "E", "S", "W"]),
        }
    )
    preds = mdl_mono.predict(grid_df)
    assert int(np.sum(np.diff(preds) > 1e-12)) == 0

    df_neg = df.assign(value=df["value"] - 100.0)
    with pytest.raises(ValueError, match="non-negative"):
        train_lgb(
            df_neg,
            target="value",
            covariates=["ws"],
            model_config={"objective": "poisson", "n_trials": 1, "cv_folds": 2, "nrounds": 5},
        )
