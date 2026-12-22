"""Sanity checks for the alternative SCM backends."""

import numpy as np
import pandas as pd
import pytest

from normet.causal import run_scm
from normet.causal.variants import did_baseline, scm_abadie, scm_mcnnm, scm_robust


@pytest.mark.parametrize("backend", ["scm", "abadie", "did", "mcnnm", "robust"])
def test_run_scm_recovers_shock(scm_panel, backend):
    out = run_scm(
        df=scm_panel,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date="2023-05-01",
        donors=["D1", "D2", "D3", "D4", "D5", "D6"],
        scm_backend=backend,
    )
    post = out.loc[out.index >= pd.Timestamp("2023-05-01"), "effect"]
    # All four backends should land near the +10 toy shock
    assert 7.0 < post.mean() < 13.0, f"{backend}: ATT={post.mean():.2f}"


def test_abadie_simplex_weights(scm_panel):
    out = scm_abadie(
        df=scm_panel,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date="2023-05-01",
        donors=["D1", "D2", "D3", "D4", "D5", "D6"],
    )
    w = out["weights"]
    assert (w >= -1e-9).all()
    assert abs(float(w.sum()) - 1.0) < 1e-6


def test_did_synthetic_matches_pre_mean(scm_panel):
    out = did_baseline(
        df=scm_panel,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date="2023-05-01",
        donors=["D1", "D2", "D3", "D4", "D5", "D6"],
    )
    pre_obs = (
        out["synthetic"].loc[out["synthetic"].index < pd.Timestamp("2023-05-01"), "observed"].mean()
    )
    pre_syn = (
        out["synthetic"]
        .loc[out["synthetic"].index < pd.Timestamp("2023-05-01"), "synthetic"]
        .mean()
    )
    # Pre-period averages should agree by construction
    assert abs(pre_obs - pre_syn) < 1e-6


def test_robust_recovers_weights_and_rank(scm_panel):
    # Treated == 0.5*D1 + 0.5*D2 in the pre-period. With full rank retained,
    # HSVT leaves the donor matrix intact and OLS recovers the 0.5/0.5 identity.
    out = scm_robust(
        df=scm_panel,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date="2023-05-01",
        donors=["D1", "D2", "D3", "D4", "D5", "D6"],
        rank=6,
    )
    w = out["weights"]
    assert out["rank"] == 6
    assert abs(w["D1"] - 0.5) < 0.15
    assert abs(w["D2"] - 0.5) < 0.15
    assert w.drop(["D1", "D2"]).abs().max() < 0.15
    post = out["synthetic"].loc[out["synthetic"].index >= pd.Timestamp("2023-05-01"), "effect"]
    assert 7.0 < post.mean() < 13.0


def test_robust_ridge_alpha_path(scm_panel):
    # alpha > 0 exercises the closed-form ridge branch (vs OLS).
    out = scm_robust(
        df=scm_panel,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date="2023-05-01",
        donors=["D1", "D2", "D3", "D4", "D5", "D6"],
        rank=6,
        alpha=1.0,
    )
    post = out["synthetic"].loc[out["synthetic"].index >= pd.Timestamp("2023-05-01"), "effect"]
    assert 5.0 < float(post.mean()) < 15.0


def test_robust_truncates_rank(scm_panel):
    # Energy-based selection should keep at most the donor count.
    out = scm_robust(
        df=scm_panel,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date="2023-05-01",
        donors=["D1", "D2", "D3", "D4", "D5", "D6"],
        energy=0.6,
    )
    assert 1 <= out["rank"] <= 6
    assert {"observed", "synthetic", "effect"} <= set(out["synthetic"].columns)


def test_mcnnm_returns_synthetic_shape(scm_panel):
    out = scm_mcnnm(
        df=scm_panel,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date="2023-05-01",
        donors=["D1", "D2", "D3", "D4", "D5", "D6"],
        max_iter=80,
    )
    syn = out["synthetic"]
    assert {"observed", "synthetic", "effect"} <= set(syn.columns)
    assert len(syn) == 200


def _mcnnm(scm_panel, **kw):
    return scm_mcnnm(
        df=scm_panel,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date="2023-05-01",
        donors=["D1", "D2", "D3", "D4", "D5", "D6"],
        **kw,
    )


def test_mcnnm_cv_selects_lambda(scm_panel):
    out = _mcnnm(scm_panel, cv=3, random_state=0, max_iter=100)
    assert out["rank_lambda"] > 0
    post = out["synthetic"].loc[out["synthetic"].index >= pd.Timestamp("2023-05-01"), "effect"]
    assert 7.0 < post.mean() < 13.0


def test_mcnnm_explicit_lam_disables_cv(scm_panel):
    # An explicit lam must be used verbatim regardless of cv.
    out = _mcnnm(scm_panel, lam=5.0, cv=3, max_iter=60)
    assert out["rank_lambda"] == 5.0


def test_mcnnm_randomized_rank_runs(scm_panel):
    # Truncated randomized SVD path (requires scikit-learn, a core dependency).
    out = _mcnnm(scm_panel, max_rank=4, random_state=0, max_iter=80)
    syn = out["synthetic"]
    assert {"observed", "synthetic", "effect"} <= set(syn.columns)
    assert len(syn) == 200


def _low_rank_null_panel(n_dates: int = 70, n_donors: int = 6, seed: int = 0):
    """A clean rank-2 panel (one common seasonal factor) with no treatment."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="D")
    t = np.arange(n_dates)
    common = 2.0 * np.sin(2.0 * np.pi * t / 12.0) + 0.05 * t
    rows = []
    for j in range(n_donors):
        y = (j * 1.5) + (0.7 + 0.05 * j) * common + rng.normal(0.0, 0.05, n_dates)
        rows.extend({"date": d, "code": f"D{j}", "poll": v} for d, v in zip(dates, y, strict=True))
    y = 3.0 + 0.75 * common + rng.normal(0.0, 0.05, n_dates)
    rows.extend({"date": d, "code": "T", "poll": v} for d, v in zip(dates, y, strict=True))
    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame, dates[n_dates // 2]


def test_mcnnm_default_lambda_is_cross_validated_not_the_heuristic():
    """The default must cross-validate ``lam`` rather than use the fixed heuristic.

    With properly converged two-way fixed effects (no ``it=0`` early stop or
    ``time_fe`` double-subtraction oscillation), three-fold CV on this rank-2
    null panel achieves ~2.5x lower ATT RMSE across seeds (~0.040 vs ~0.099 for
    the ``cv=0`` heuristic) and strictly smaller error on ``seed=0``.
    """
    df, cutoff = _low_rank_null_panel()
    donors = [f"D{j}" for j in range(6)]
    out = scm_mcnnm(
        df,
        "date",
        "code",
        "poll",
        "T",
        cutoff.strftime("%Y-%m-%d"),
        donors,
    )
    syn = out["synthetic"]
    pre = syn[syn.index < cutoff]
    post = syn[syn.index >= cutoff]
    assert float(np.sqrt((pre["effect"] ** 2).mean())) < 0.10
    cv_att_err = abs(float(post["effect"].mean()))
    assert cv_att_err < 0.08

    # cv=0 keeps the un-cross-validated heuristic, which over-shrinks the interactive factor.
    legacy = scm_mcnnm(
        df,
        "date",
        "code",
        "poll",
        "T",
        cutoff.strftime("%Y-%m-%d"),
        donors,
        cv=0,
    )
    legacy_pre = legacy["synthetic"]
    legacy_post = legacy_pre[legacy_pre.index >= cutoff]
    assert abs(float(legacy_post["effect"].mean())) > 1.5 * cv_att_err


def test_mcnnm_default_lambda_is_reproducible_without_a_random_state():
    """Unseeded CV folds would make the default counterfactual differ per call."""
    df, cutoff = _low_rank_null_panel()
    donors = [f"D{j}" for j in range(6)]
    first = scm_mcnnm(df, "date", "code", "poll", "T", cutoff.strftime("%Y-%m-%d"), donors)
    second = scm_mcnnm(df, "date", "code", "poll", "T", cutoff.strftime("%Y-%m-%d"), donors)
    assert first["rank_lambda"] == second["rank_lambda"]


def test_lowrank_fe_fit_finds_the_rank_and_fills_missing_cells():
    from normet.causal.variants import _lowrank_fe_fit

    rng = np.random.default_rng(11)
    T, N = 240, 12
    t = np.arange(T)
    F = np.column_stack([np.sin(2 * np.pi * t / 50), np.cos(2 * np.pi * t / 23)])
    signal = 5 + rng.normal(0, 3, N)[None, :] + 0.5 * t[:, None] / T + F @ rng.normal(0, 2, (2, N))
    Y = signal + rng.normal(0, 0.2, (T, N))

    fitted, rank = _lowrank_fe_fit(Y, np.ones_like(Y, dtype=bool))
    assert rank == 2
    assert np.sqrt(np.mean((fitted - signal) ** 2)) < 0.13  # noise sd 0.2

    M = np.ones_like(Y, dtype=bool)
    M[180:, -1] = False
    filled, rank_m = _lowrank_fe_fit(Y, M)
    assert rank_m == 2  # the column-mean fill alone suggests 3
    # a fill by the column's observed mean misses by 1.1
    assert np.sqrt(np.mean((filled[180:, -1] - signal[180:, -1]) ** 2)) < 0.2


def test_did_is_not_moved_by_the_level_of_a_donor_that_goes_missing():
    """A 60-unit donor absent for part of the post period used to shift the ATT by several units."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=120, freq="D")
    common = np.cumsum(rng.normal(0, 0.3, len(dates)))
    levels = {"T": 30.0, "A": 10.0, "B": 20.0, "C": 60.0}
    panel = pd.concat(
        [
            pd.DataFrame(
                {"date": dates, "code": u, "poll": lv + common + rng.normal(0, 0.2, len(dates))}
            )
            for u, lv in levels.items()
        ],
        ignore_index=True,
    )
    gap = (panel["code"] == "C") & panel["date"].between(dates[90], dates[104])
    kw = dict(treated_unit="T", cutoff_date=str(dates[80].date()))

    full = did_baseline(panel, **kw)["synthetic"]
    gappy = did_baseline(panel.assign(poll=panel["poll"].mask(gap)), **kw)["synthetic"]
    for out in (full, gappy):
        post = out["effect"][out.index >= dates[80]]
        assert post.notna().all() and abs(post.mean()) < 0.1 and post.abs().max() < 1.5

    # with every donor observed it is still the textbook estimate
    wide = panel.pivot(index="date", columns="code", values="poll")
    pre = wide.index < dates[80]
    donor_mean = wide[["A", "B", "C"]].mean(axis=1)
    expected = wide["T"][pre].mean() + donor_mean - donor_mean[pre].mean()
    np.testing.assert_allclose(full["synthetic"].to_numpy(), expected.to_numpy(), atol=1e-9)
