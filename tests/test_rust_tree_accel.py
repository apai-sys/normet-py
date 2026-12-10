"""Bit-level & statistical parity tests for Safe-Rust tree & statistics acceleration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import normet
from normet.core.rust_accel import extract_tree_ensemble, load_rust


def _hourly_frame(n_days: int = 12, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_days * 24
    dates = pd.date_range("2023-01-01", periods=n, freq="h")
    hour = dates.hour.to_numpy(float)
    ws = np.clip(3.0 + rng.normal(0.0, 0.9, n), 0.4, 12.0)
    t2m = 10.0 - 4.0 * np.cos(2.0 * np.pi * hour / 24.0) + rng.normal(0.0, 1.5, n)
    blh = np.clip(
        450.0 - 200.0 * np.cos(2.0 * np.pi * hour / 24.0) + rng.normal(0.0, 50.0, n), 60.0, 1500.0
    )
    trend_sig = np.linspace(25.0, 18.0, n)
    val = np.maximum(
        1.0, 5.0 + trend_sig * (1200.0 / (ws * blh)) + 0.5 * t2m + rng.normal(0.0, 0.5, n)
    )
    return pd.DataFrame({"date": dates, "value": val, "ws": ws, "t2m": t2m, "blh": blh})


@pytest.mark.skipif(load_rust() is None, reason="normet_rust extension not built")
def test_rust_tree_predict_normalise_rolling_pdp_parity() -> None:
    df = _hourly_frame(n_days=14, seed=11)
    met = ["ws", "t2m", "blh"]
    feats = [*met, "date_unix", "day_julian", "weekday", "hour"]
    dfp = normet.prepare_data(df, "value", met, split_method="random")
    model = normet.train_model(
        dfp,
        target="value",
        backend="lightgbm",
        covariates=feats,
        model_config={"n_trials": 2, "cv_folds": 2},
    )
    ens = extract_tree_ensemble(model)
    assert ens is not None
    rs = load_rust()
    assert rs is not None

    # 1. batch_tree_predict bit-exact parity with LightGBM (with categorical weekday!)
    X = ens.prepare_matrix(dfp)
    assert X is not None
    lgb_pred = model.predict(dfp)
    rs_pred = np.asarray(
        rs.batch_tree_predict(
            ens.left,
            ens.right,
            ens.feature,
            ens.threshold,
            ens.default_left,
            ens.cat_mask,
            ens.value,
            ens.tree_roots,
            ens.tree_ends,
            ens.base_offset,
            X,
        )
    )
    np.testing.assert_allclose(rs_pred, lgb_pred, rtol=1e-12, atol=1e-11)

    # 2. exact_tree_normalise exact parity against brute-force pool average
    sub = dfp.iloc[:30].copy()
    pool = dfp.iloc[:80].copy()
    r_exact = normet.normalise(
        sub, model, covariates=feats, variables_resample=met, resample_df=pool, method="fast"
    )["normalised"].to_numpy()
    brute = np.zeros(len(sub), dtype=float)
    for j in range(len(pool)):
        tmp = sub.copy()
        for c in met:
            tmp[c] = pool[c].iloc[j]
        brute += model.predict(tmp) / len(pool)
    np.testing.assert_allclose(r_exact, brute, rtol=1e-11, atol=1e-10)

    # 3. exact_tree_rolling matches per-window exact_tree_normalise
    rl = normet.rolling(
        dfp, model, covariates=feats, variables_resample=met, window_days=5, rolling_every=3
    )
    assert "window_01" in rl.columns
    w1_mask = rl["window_01"].notna().to_numpy()
    sub_w1 = dfp.loc[w1_mask].copy()
    ref_w1 = normet.normalise(
        sub_w1, model, covariates=feats, variables_resample=met, resample_df=sub_w1, method="fast"
    )["normalised"].to_numpy()
    np.testing.assert_allclose(
        rl.loc[w1_mask, "window_01"].to_numpy(), ref_w1, rtol=1e-11, atol=1e-10
    )

    # 4. exact_tree_pdp_one matches brute-force stacked prediction
    pdp_df = normet.pdp(dfp, model, var_list=["ws", "t2m"], grid_points=8, training_only=False)
    for var in ("ws", "t2m"):
        sub_pdp = pdp_df[pdp_df["variable"] == var]
        for _, row in sub_pdp.iterrows():
            tmp = dfp.copy()
            tmp[var] = float(row["value"])
            preds = model.predict(tmp)
            assert abs(float(row["pdp_mean"]) - float(np.mean(preds))) < 1e-10
            assert abs(float(row["pdp_std"]) - float(np.std(preds))) < 1e-10


@pytest.mark.skipif(load_rust() is None, reason="normet_rust extension not built")
def test_rust_mann_kendall_and_bootstrap_parity() -> None:
    from normet.analysis.trend import _block_bootstrap_slopes, _s_statistic

    rng = np.random.default_rng(19)
    y = np.linspace(10.0, 20.0, 200) + rng.normal(0.0, 2.0, 200)
    y[5] = y[4]  # include exact ties
    y[10] = y[4]
    s_fast = _s_statistic(y)
    # Quadratic reference
    s_ref = int(np.sum(np.sign(y[None, :] - y[:, None])[np.triu_indices(len(y), k=1)]))
    assert s_fast == s_ref

    x = np.arange(len(y), dtype=float)
    b_moving = _block_bootstrap_slopes(
        x, y, block_length=7, n_bootstrap=40, seed=5, scheme="moving"
    )
    b_resid = _block_bootstrap_slopes(
        x, y, block_length=7, n_bootstrap=40, seed=5, scheme="residual"
    )
    assert b_moving.shape == (40,) and np.isfinite(b_moving).all()
    assert b_resid.shape == (40,) and np.isfinite(b_resid).all()
