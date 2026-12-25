"""Regression tests for held-out pre-period residual metrics across causal SCM APIs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import normet.causal.batch as batch_mod
import normet.causal.compare as compare_mod
import normet.causal.placebo as placebo_mod
from normet.causal import (
    compare_scm_estimators,
    donut_hole_sensitivity,
    placebo_in_space,
    placebo_in_time,
    rmspe_ratio_test,
    run_scm_staggered,
    scm_diagnostics,
    scm_mcnnm,
)
from normet.causal.diagnostics import _pre_period_fit


def _factor_panel(
    *,
    n_pre: int = 36,
    n_post: int = 12,
    n_donors: int = 12,
    true_effect: float = -8.0,
    seed: int = 123,
) -> tuple[pd.DataFrame, str]:
    """Noisy low-rank factor panel where MC-NNM overfits pre-period cells in-sample."""
    rng = np.random.default_rng(seed)
    T = n_pre + n_post
    dates = pd.date_range("2020-01-01", periods=T, freq="D")
    cutoff = str(dates[n_pre].date())

    def _ar1(n: int, phi: float = 0.65) -> np.ndarray:
        z = rng.normal(0.0, 1.0, n)
        x = np.empty(n, dtype=float)
        x[0] = z[0] / np.sqrt(1.0 - phi * phi)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + z[t]
        return x

    F = np.column_stack([_ar1(T), _ar1(T)])
    rows: list[pd.DataFrame] = []
    for j in range(n_donors + 1):
        unit = "T" if j == 0 else f"D{j}"
        load = rng.normal(0.0, 1.5, size=2)
        y = 30.0 + rng.normal(0.0, 4.0) + F @ load + _ar1(T, phi=0.5)
        if j == 0:
            y[n_pre:] += true_effect
        rows.append(pd.DataFrame({"date": dates, "code": unit, "poll": y}))
    return pd.concat(rows, ignore_index=True), cutoff


def test_compare_scm_estimators_uses_effect_holdout_and_skips_backdate_holdout(monkeypatch) -> None:
    df, cut = _factor_panel(n_pre=36, n_post=12, n_donors=12, true_effect=-8.0, seed=11)
    donors = sorted(u for u in df["code"].unique() if u != "T")
    bd = str((pd.Timestamp(cut) - pd.Timedelta(days=10)).date())

    seen_calls: list[tuple[str, object]] = []
    real_run_scm = compare_mod.run_scm

    def _spy(**kw):
        seen_calls.append((str(kw["cutoff_date"]), kw.get("pre_holdout")))
        return real_run_scm(**kw)

    monkeypatch.setattr(compare_mod, "run_scm", _spy)

    comp = compare_scm_estimators(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="T",
        cutoff_date=cut,
        donors=donors,
        estimators=[
            ("mcnnm", {"pre_holdout": False, "random_state": 7}),
            ("mcnnm", {"pre_holdout": True, "random_state": 7}),
        ],
        backdate=bd,
    ).reset_index(drop=True)

    direct = scm_mcnnm(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="T",
        cutoff_date=cut,
        donors=donors,
        pre_holdout=True,
        random_state=7,
    )["synthetic"]
    pre = direct.index < pd.Timestamp(cut)
    in_rmse = float(np.sqrt(np.mean(direct.loc[pre, "effect"].to_numpy(dtype=float) ** 2)))
    ho_rmse = float(np.sqrt(np.mean(direct.loc[pre, "effect_holdout"].to_numpy(dtype=float) ** 2)))
    post_rmse = float(np.sqrt(np.mean(direct.loc[~pre, "effect"].to_numpy(dtype=float) ** 2)))

    assert comp.loc[0, "pre_rmse"] == pytest.approx(in_rmse, rel=1e-12)
    assert comp.loc[1, "pre_rmse"] == pytest.approx(ho_rmse, rel=1e-12)
    assert comp.loc[1, "pre_rmse"] > comp.loc[0, "pre_rmse"]
    assert comp.loc[1, "rmspe_ratio"] == pytest.approx(post_rmse / ho_rmse, rel=1e-12)
    assert comp.loc[1, "rmspe_ratio"] < comp.loc[0, "rmspe_ratio"]
    # Post-period ATT and % change do not depend on pre_holdout.
    assert comp.loc[1, "post_att"] == pytest.approx(comp.loc[0, "post_att"], rel=1e-12)
    assert comp.loc[1, "post_pct_change"] == pytest.approx(
        comp.loc[0, "post_pct_change"], rel=1e-12
    )
    # Backdate call strips pre_holdout so holdout is not recomputed unnecessarily.
    assert seen_calls == [
        (cut, False),
        (bd, None),
        (cut, True),
        (bd, None),
    ]


def test_compare_metrics_falls_back_when_effect_holdout_is_all_nan() -> None:
    idx = pd.date_range("2023-01-01", periods=6, freq="D")
    cut = pd.Timestamp("2023-01-04")
    r = pd.DataFrame(
        {
            "observed": [10.0, 12.0, 14.0, 10.0, 10.0, 10.0],
            "synthetic": [11.0, 11.0, 13.0, 15.0, 15.0, 15.0],
            "effect": [-1.0, 1.0, 1.0, -5.0, -5.0, -5.0],
            "effect_holdout": [np.nan] * 6,
        },
        index=idx,
    )
    m = compare_mod._metrics(r, cut)
    assert m["pre_rmse"] == pytest.approx(1.0, rel=1e-12)
    assert m["rmspe_ratio"] == pytest.approx(5.0, rel=1e-12)

    # Audit A3: pre-period rows with missing observed are excluded from held-out pre_rmse
    # so compare._metrics matches diagnostics._pre_period_fit.
    r_obs_nan = r.copy()
    r_obs_nan["observed"] = [np.nan, 12.0, 14.0, 10.0, 10.0, 10.0]
    r_obs_nan["effect_holdout"] = [99.0, 2.0, -2.0, np.nan, np.nan, np.nan]
    m_paired = compare_mod._metrics(r_obs_nan, cut)
    d_paired = _pre_period_fit(r_obs_nan, cut)
    assert m_paired["pre_rmse"] == pytest.approx(2.0, rel=1e-12)
    assert m_paired["pre_rmse"] == pytest.approx(d_paired["pre_rmse"], rel=1e-12)


def test_scm_diagnostics_uses_paired_effect_holdout_and_falls_back() -> None:
    df, cut = _factor_panel(n_pre=36, n_post=12, n_donors=12, true_effect=-8.0, seed=19)
    res_in = scm_mcnnm(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="T",
        cutoff_date=cut,
        pre_holdout=False,
        random_state=7,
    )
    res_ho = scm_mcnnm(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="T",
        cutoff_date=cut,
        pre_holdout=True,
        random_state=7,
    )
    d_in = scm_diagnostics(res_in, cut)
    d_ho = scm_diagnostics(res_ho, cut)

    syn = res_ho["synthetic"]
    pre = syn[syn.index < pd.Timestamp(cut)]
    obs = pre["observed"].to_numpy(dtype=float)
    held = pre["effect_holdout"].to_numpy(dtype=float)
    exp_rmse = float(np.sqrt(np.mean(held**2)))
    exp_r2 = 1.0 - float(np.sum(held**2)) / float(np.sum((obs - obs.mean()) ** 2))

    assert d_ho["pre_rmse"] == pytest.approx(exp_rmse, rel=1e-12)
    assert d_ho["pre_r2"] == pytest.approx(exp_r2, rel=1e-12)
    assert d_ho["pre_rmse"] > d_in["pre_rmse"]
    assert d_ho["pre_r2"] < d_in["pre_r2"]
    assert d_ho["att"] == pytest.approx(d_in["att"], rel=1e-12)

    # Partial NaN pairing & all-NaN fallback on _pre_period_fit directly.
    idx = pd.date_range("2023-01-01", periods=4, freq="D")
    cut_ts = pd.Timestamp("2023-01-05")
    partial = pd.DataFrame(
        {
            "observed": [0.0, 2.0, 4.0, 100.0],
            "synthetic": [0.0, 2.0, 4.0, 100.0],
            "effect": [0.0, 0.0, 0.0, 0.0],
            "effect_holdout": [1.0, -1.0, 2.0, np.nan],
        },
        index=idx,
    )
    fit_p = _pre_period_fit(partial, cut_ts)
    assert fit_p["pre_n"] == 3
    assert fit_p["pre_rmse"] == pytest.approx(np.sqrt((1.0 + 1.0 + 4.0) / 3.0), rel=1e-12)
    assert fit_p["pre_mae"] == pytest.approx((1.0 + 1.0 + 2.0) / 3.0, rel=1e-12)
    # Row 0 (obs=0) skipped in MAPE; rows 1 & 2 give (1/2 + 2/4)/2 = 0.5.
    assert fit_p["pre_mape"] == pytest.approx(0.5, rel=1e-12)
    # ss_tot is paired to rows 0..2 ([0, 2, 4] -> mean=2 -> ss_tot=8), not row 3 (100).
    assert fit_p["pre_r2"] == pytest.approx(1.0 - 6.0 / 8.0, rel=1e-12)

    all_nan = partial.copy()
    all_nan["effect_holdout"] = np.nan
    all_nan["synthetic"] = [1.0, 1.0, 2.0, 100.0]
    fit_fb = _pre_period_fit(all_nan, cut_ts)
    assert fit_fb["pre_n"] == 4
    assert fit_fb["pre_rmse"] == pytest.approx(np.sqrt((1.0 + 1.0 + 4.0 + 0.0) / 4.0), rel=1e-12)


def test_donut_hole_sensitivity_inherits_effect_holdout_from_diagnostics() -> None:
    df, cut = _factor_panel(n_pre=30, n_post=10, n_donors=8, true_effect=-6.0, seed=29)
    units = sorted(df["code"].unique())
    coords = {u: (51.5 + 0.05 * i, -0.1 - 0.05 * i) for i, u in enumerate(units)}
    df["lat"] = df["code"].map(lambda u: coords[u][0])
    df["lon"] = df["code"].map(lambda u: coords[u][1])

    in_df = donut_hole_sensitivity(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="T",
        cutoff_date=cut,
        radii_km=(0.0,),
        scm_backend="mcnnm",
        pre_holdout=False,
        random_state=7,
    )
    ho_df = donut_hole_sensitivity(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="T",
        cutoff_date=cut,
        radii_km=(0.0,),
        scm_backend="mcnnm",
        pre_holdout=True,
        random_state=7,
    )
    assert float(ho_df.loc[0, "pre_rmse"]) > float(in_df.loc[0, "pre_rmse"])
    assert float(ho_df.loc[0, "att"]) == pytest.approx(float(in_df.loc[0, "att"]), rel=1e-12)


def test_placebo_in_space_and_rmspe_ratio_test_symmetric_holdout() -> None:
    df, cut = _factor_panel(n_pre=32, n_post=10, n_donors=6, true_effect=-10.0, seed=31)
    pl_in = placebo_in_space(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="T",
        cutoff_date=cut,
        scm_backend="mcnnm",
        max_pre_mspe_ratio=2.0,
        n_cores=1,
        pre_holdout=False,
        random_state=7,
    )
    pl_ho = placebo_in_space(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="T",
        cutoff_date=cut,
        scm_backend="mcnnm",
        max_pre_mspe_ratio=2.0,
        n_cores=1,
        pre_holdout=True,
        random_state=7,
    )

    assert "placebo_holdout" not in pl_in
    assert "placebo_holdout" in pl_ho
    assert set(pl_ho["placebo_holdout"]) == set(pl_ho["placebos"])
    # Each placebo DataFrame remains strictly 1-column so ref_band concat is unaffected.
    for u, f in pl_ho["placebos"].items():
        assert list(f.columns) == [u]

    # Verify screening MSPE ratio matches held-out MSPE on both treated and kept donors.
    cut_ts = pd.Timestamp(cut)
    tr_ho = pl_ho["treated"].loc[pl_ho["treated"].index < cut_ts, "effect_holdout"].dropna()
    tr_mspe = float(np.mean(tr_ho.to_numpy(dtype=float) ** 2))
    for u, ho_s in pl_ho["placebo_holdout"].items():
        u_ho = ho_s.loc[ho_s.index < cut_ts].dropna()
        u_mspe = float(np.mean(u_ho.to_numpy(dtype=float) ** 2))
        assert pl_ho["pre_mspe_ratios"][u] == pytest.approx(u_mspe / tr_mspe, rel=1e-12)

    # rmspe_ratio_test uses held-out pre-RMSPE symmetrically on treated and every placebo.
    rt_ho = rmspe_ratio_test(pl_ho, cut)
    tr_post = pl_ho["treated"].loc[pl_ho["treated"].index >= cut_ts, "effect"].dropna()
    exp_tr_ratio = float(
        np.sqrt(np.mean(tr_post.to_numpy(dtype=float) ** 2))
        / np.sqrt(np.mean(tr_ho.to_numpy(dtype=float) ** 2))
    )
    assert rt_ho["treated_ratio"] == pytest.approx(exp_tr_ratio, rel=1e-12)
    for u, ho_s in pl_ho["placebo_holdout"].items():
        u_pre = ho_s.loc[ho_s.index < cut_ts].dropna().to_numpy(dtype=float)
        u_post = (
            pl_ho["placebos"][u]
            .loc[pl_ho["placebos"][u].index >= cut_ts, u]
            .dropna()
            .to_numpy(dtype=float)
        )
        assert rt_ho["placebo_ratios"][u] == pytest.approx(
            np.sqrt(np.mean(u_post**2)) / np.sqrt(np.mean(u_pre**2)), rel=1e-12
        )

    # Exchangeability guard: if placebo_holdout is missing, rmspe_ratio_test MUST fall back
    # to in-sample effect on BOTH treated and placebos (never mix holdout with in-sample).
    asymmetric = {"treated": pl_ho["treated"], "placebos": pl_ho["placebos"]}
    rt_sym_fb = rmspe_ratio_test(asymmetric, cut)
    tr_in = pl_ho["treated"].loc[pl_ho["treated"].index < cut_ts, "effect"].dropna()
    exp_tr_in_ratio = float(
        np.sqrt(np.mean(tr_post.to_numpy(dtype=float) ** 2))
        / np.sqrt(np.mean(tr_in.to_numpy(dtype=float) ** 2))
    )
    assert rt_sym_fb["treated_ratio"] == pytest.approx(exp_tr_in_ratio, rel=1e-12)


def test_rmspe_ratio_test_supports_effect_holdout_column_on_placebo_frames() -> None:
    idx = pd.date_range("2023-01-01", periods=10, freq="D")
    cut = "2023-01-06"
    tr = pd.DataFrame(
        {
            "effect": [0.5, 0.5, 0.5, 0.5, 0.5, 10.0, 10.0, 10.0, 10.0, 10.0],
            "effect_holdout": [2.0, 2.0, 2.0, 2.0, 2.0, np.nan, np.nan, np.nan, np.nan, np.nan],
        },
        index=idx,
    )
    p1 = pd.DataFrame(
        {
            "effect": [0.5, 0.5, 0.5, 0.5, 0.5, 4.0, 4.0, 4.0, 4.0, 4.0],
            "effect_holdout": [4.0, 4.0, 4.0, 4.0, 4.0, np.nan, np.nan, np.nan, np.nan, np.nan],
        },
        index=idx,
    )
    out = rmspe_ratio_test({"treated": tr, "placebos": {"D1": p1}}, cut)
    assert out["treated_ratio"] == pytest.approx(5.0, rel=1e-12)
    assert out["placebo_ratios"]["D1"] == pytest.approx(1.0, rel=1e-12)

    # Audit A1: if every placebo's effect_holdout is all-NaN, fall back symmetrically to effect.
    p_nan = p1.copy()
    p_nan["effect_holdout"] = np.nan
    out_fb = rmspe_ratio_test({"treated": tr, "placebos": {"D1": p_nan}}, cut)
    assert out_fb["treated_ratio"] == pytest.approx(20.0, rel=1e-12)
    assert out_fb["placebo_ratios"]["D1"] == pytest.approx(8.0, rel=1e-12)

    # Audit A2: placebo_holdout as 1-col DataFrame and custom effect column order (effect_holdout first).
    p_custom = pd.DataFrame(
        {
            "effect_holdout": [4.0, 4.0, 4.0, 4.0, 4.0, np.nan, np.nan, np.nan, np.nan, np.nan],
            "custom": [0.5, 0.5, 0.5, 0.5, 0.5, 4.0, 4.0, 4.0, 4.0, 4.0],
        },
        index=idx,
    )
    out_custom = rmspe_ratio_test(
        {
            "treated": tr,
            "placebos": {"D1": p_custom},
            "placebo_holdout": {"D1": p_custom[["effect_holdout"]]},
        },
        cut,
    )
    assert out_custom["treated_ratio"] == pytest.approx(5.0, rel=1e-12)
    assert out_custom["placebo_ratios"]["D1"] == pytest.approx(1.0, rel=1e-12)


def test_placebo_in_space_falls_back_to_insample_mspe_when_all_donor_holdouts_nan(
    monkeypatch,
) -> None:
    """Audit A1: screening must not drop all donors if every donor's effect_holdout is all-NaN."""
    idx = pd.date_range("2023-01-01", periods=10, freq="D")
    cut = "2023-01-06"
    df = pd.concat(
        [
            pd.DataFrame({"date": idx, "code": u, "poll": np.arange(10, dtype=float)})
            for u in ("T", "D1", "D2")
        ],
        ignore_index=True,
    )

    def _fake_run_scm(**kw):
        u = kw["treated_unit"]
        eff = np.r_[np.full(5, 1.0), np.full(5, 5.0 if u == "T" else 1.0)]
        ho = np.r_[np.full(5, 2.0), np.full(5, np.nan)] if u == "T" else np.full(10, np.nan)
        return pd.DataFrame(
            {"observed": eff, "synthetic": 0.0, "effect": eff, "effect_holdout": ho},
            index=idx,
        )

    monkeypatch.setattr(placebo_mod, "run_scm", _fake_run_scm)
    out = placebo_in_space(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="T",
        cutoff_date=cut,
        scm_backend="mcnnm",
        max_pre_mspe_ratio=2.0,
        n_cores=1,
        pre_holdout=True,
    )
    # Symmetrically falls back to in-sample MSPE (ratio = 1.0 <= 2.0), keeping both donors.
    assert set(out["placebos"]) == {"D1", "D2"}
    assert out["dropped_placebos"] == []
    assert out["pre_mspe_ratios"]["D1"] == pytest.approx(1.0, rel=1e-12)


def test_placebo_in_time_strips_pre_holdout_on_fake_cutoffs(monkeypatch) -> None:
    df, cut = _factor_panel(n_pre=32, n_post=6, n_donors=6, true_effect=-8.0, seed=41)
    seen: list[tuple[str, object]] = []
    real_run_scm = placebo_mod.run_scm

    def _spy(**kw):
        seen.append((str(kw["cutoff_date"]), kw.get("pre_holdout")))
        return real_run_scm(**kw)

    monkeypatch.setattr(placebo_mod, "run_scm", _spy)
    out = placebo_in_time(
        df,
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        treated_unit="T",
        cutoff_date=cut,
        scm_backend="mcnnm",
        min_pre_period=15,
        placebo_every=5,
        n_cores=1,
        pre_holdout=True,
        random_state=7,
    )
    assert "effect_holdout" in out["treated"].columns
    assert seen[0] == (cut, True)
    assert len(seen) > 1
    assert all(ph is None for _, ph in seen[1:])


def test_run_scm_staggered_uses_effect_holdout_strips_placebo_holdout_and_handles_nan(
    monkeypatch,
) -> None:
    df, cut = _factor_panel(n_pre=36, n_post=10, n_donors=7, true_effect=-9.0, seed=53)
    seen: list[tuple[str, object]] = []
    real_run_scm = batch_mod.run_scm

    def _spy(**kw):
        seen.append((str(kw["treated_unit"]), kw.get("pre_holdout")))
        return real_run_scm(**kw)

    monkeypatch.setattr(batch_mod, "run_scm", _spy)
    out_ho = run_scm_staggered(
        df,
        treated_units=["T"],
        cutoff_dates={"T": cut},
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        scm_backend="mcnnm",
        n_cores=1,
        pre_holdout=True,
        random_state=7,
    )
    # Only the real treated unit received pre_holdout=True; all placebo donors stripped it.
    real_flags = [ph for u, ph in seen if u == "T"]
    plc_flags = [ph for u, ph in seen if u != "T"]
    assert real_flags == [True]
    assert len(plc_flags) == 7 and all(ph is None for ph in plc_flags)

    syn_t = out_ho.attrs["unit_effects"]["T"]
    pre = syn_t[syn_t.index < pd.Timestamp(cut)]
    y = pre["observed"].to_numpy(dtype=float)
    held = pre["effect_holdout"].to_numpy(dtype=float)
    exp_r2 = 1.0 - float(np.sum(held**2)) / float(np.sum((y - y.mean()) ** 2))
    r2_ho = float(out_ho.loc[out_ho["unit"] == "T", "pre_r2"].iloc[0])
    assert r2_ho == pytest.approx(exp_r2, rel=1e-12)

    # Compare against pre_holdout=False: held-out R2 must be strictly lower than in-sample R2.
    out_in = run_scm_staggered(
        df,
        treated_units=["T"],
        cutoff_dates={"T": cut},
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        scm_backend="mcnnm",
        n_cores=1,
        pre_holdout=False,
        random_state=7,
    )
    r2_in = float(out_in.loc[out_in["unit"] == "T", "pre_r2"].iloc[0])
    assert r2_ho < r2_in

    # Missing pre-period observation (NaN) must not collapse pre_r2 to NaN.
    df_nan = df.copy()
    first_t_idx = df_nan.index[df_nan["code"] == "T"][5]
    df_nan.loc[first_t_idx, "poll"] = np.nan
    out_nan = run_scm_staggered(
        df_nan,
        treated_units=["T"],
        cutoff_dates={"T": cut},
        date_col="date",
        unit_col="code",
        outcome_col="poll",
        scm_backend="ascm",
        n_cores=1,
    )
    r2_nan = float(out_nan.loc[out_nan["unit"] == "T", "pre_r2"].iloc[0])
    assert np.isfinite(r2_nan)
