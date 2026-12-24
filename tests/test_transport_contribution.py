"""Counterexamples for the transport-contribution fixes.

Each test fails on the code before the fix: see
docs/plans/transport_contribution_methodology.md for the derivations.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import pytest

import normet.causal.deweathered as dw
from normet.analysis.transport import (
    build_footprint_matrix,
    cluster_trajectories,
    invert_source_footprints,
    wcwt,
)
from normet.io.trajectory import trajectory_endpoint_weights, trajectory_features

# --------------------------------------------------------------------------
# transport_adjusted_scm: the spillover is the change in the transport slope
# --------------------------------------------------------------------------


def _donor_panel(seed: int, *, d_emission: float, persistence: float = 0.0):
    """Donors see the treated site's air before and after the cutoff alike.

    Donor j's outcome carries ``kappa * F_jt * E_t``: transport of the treated
    site's emissions ``E_t``, which change by ``d_emission`` at the cutoff. The
    spillover per unit exposure is ``kappa * d_emission``.
    """
    rng = np.random.default_rng(seed)
    n, kappa, e0 = 240, 0.5, 10.0
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    post = np.arange(n) >= n // 2
    emission = e0 + np.where(post, d_emission, 0.0)
    shock = 3.0 * np.sin(2.0 * np.pi * np.arange(n) / 14.0)
    rows, expo = [], {}
    for j, unit in enumerate(["T", "D1", "D2", "D3", "D4", "D5", "D6"]):
        if unit == "T":
            f = np.zeros(n)
        else:
            base = rng.uniform(0.0, 1.5)
            f = persistence * base + (1.0 - persistence) * rng.uniform(0.0, 1.5, n)
        expo[unit] = f
        y = 30.0 + j + shock + kappa * f * emission + rng.normal(0.0, 0.4, n)
        rows.append(pd.DataFrame({"date": dates, "ID": unit, "value": y, "expo": f}))
    return pd.concat(rows, ignore_index=True), str(dates[n // 2].date()), dates


def _fit(panel: pd.DataFrame, cutoff: str, dates: pd.DatetimeIndex, monkeypatch) -> Any:
    def fake_fit(_panel: pd.DataFrame, **kw: Any) -> tuple[pd.DataFrame, pd.Series, None]:
        syn = pd.DataFrame({"synthetic": 30.0, "observed": 30.0, "effect": 0.0}, index=dates)
        return syn, pd.Series(1.0 / 6.0, index=list(kw["donors"])), None

    monkeypatch.setattr(dw, "_fit_scm_with_weights", fake_fit)
    return dw.transport_adjusted_scm(
        panel,
        treated_unit="T",
        cutoff_date=cutoff,
        donors=["D1", "D2", "D3", "D4", "D5", "D6"],
        spillover_exposure="expo",
    )


@pytest.mark.parametrize("persistence", [0.0, 0.7])
def test_pre_existing_transport_is_not_read_as_spillover(monkeypatch, persistence) -> None:
    # No change at the treated site, so no spillover. Regressing post-cutoff
    # donor outcomes on exposure alone gave gamma = kappa*E = +5.0 (significant
    # in every draw) with iid exposure, +0.9 with 70% persistent exposure.
    gammas, ps = [], []
    for seed in range(8):
        panel, cutoff, dates = _donor_panel(seed, d_emission=0.0, persistence=persistence)
        res = _fit(panel, cutoff, dates, monkeypatch)
        gammas.append(res.gamma)
        ps.append(res.gamma_p_value)
        assert res.pre_transport_coef == pytest.approx(5.0, abs=0.2)  # kappa * E0
    assert abs(float(np.mean(gammas))) < 0.1
    assert float(np.mean(np.asarray(ps) < 0.05)) <= 0.25


def test_spillover_is_the_slope_change(monkeypatch) -> None:
    # E drops by 10: the spillover per unit exposure is 0.5 * -10 = -5. The
    # post-cutoff-only regression returned gamma = kappa*E_post = 0 here.
    panel, cutoff, dates = _donor_panel(3, d_emission=-10.0)
    res = _fit(panel, cutoff, dates, monkeypatch)
    assert res.gamma == pytest.approx(-5.0, abs=0.2)
    assert res.gamma_p_value < 1e-6
    assert res.pre_transport_coef == pytest.approx(5.0, abs=0.2)
    # spillover_bias = gamma * mean_post(F . w), and its SE follows gamma's.
    mean_exposure = 0.75
    assert res.spillover_bias == pytest.approx(-5.0 * mean_exposure, abs=0.25)
    assert res.spillover_bias_se == pytest.approx(
        abs(res.spillover_bias / res.gamma) * res.gamma_se, rel=1e-9
    )


def test_slope_change_handles_an_unbalanced_panel(monkeypatch) -> None:
    panel, cutoff, dates = _donor_panel(5, d_emission=-10.0)
    rng = np.random.default_rng(0)
    panel.loc[(panel["ID"] != "T") & (rng.uniform(size=len(panel)) < 0.15), "value"] = np.nan
    res = _fit(panel, cutoff, dates, monkeypatch)
    assert res.gamma == pytest.approx(-5.0, abs=0.25)
    assert res.pre_transport_coef == pytest.approx(5.0, abs=0.25)


# --------------------------------------------------------------------------
# build_footprint_matrix: the footprint outside every region
# --------------------------------------------------------------------------


def _three_area_endpoints(n_traj: int, seed: int = 3) -> pd.DataFrame:
    """Back trajectories that spend a random share of 24 h over A, B and neither."""
    rng = np.random.default_rng(seed)
    centres = {"A": (53.5, -1.0), "B": (51.0, 1.5), "rest": (49.0, -4.0)}
    rows = []
    for i, ts in enumerate(pd.date_range("2023-01-01", periods=n_traj, freq="6h")):
        blh = float(np.exp(rng.normal(np.log(700.0), 0.5)))
        area = rng.choice(list(centres), size=24, p=rng.dirichlet([2.0, 2.0, 3.0]))
        for age in range(0, 25):
            la, lo = (52.0, 0.0) if age == 0 else centres[area[age - 1]]
            rows.append(
                {
                    "receptor_date": ts,
                    "traj_id": 1,
                    "age_h": -float(age),
                    "lat": la + rng.normal(0.0, 0.1),
                    "lon": lo + rng.normal(0.0, 0.1),
                    "height": 200.0,
                    "blh": blh,
                }
            )
        del i
    return pd.DataFrame(rows)


_AREAS = {"A": (-2.0, 52.8, 0.0, 54.5), "B": (0.5, 50.2, 2.5, 51.8)}


def test_inversion_from_the_matrix_includes_the_rest_of_the_domain() -> None:
    ep = _three_area_endpoints(1500)
    mat = build_footprint_matrix(ep, _AREAS)
    assert list(mat.columns) == ["A", "B", "other"]
    rng = np.random.default_rng(11)
    y = 5.0 + mat.to_numpy() @ np.array([2.0, 1.0, 0.8]) + rng.normal(0.0, 3.0, len(mat))
    series = pd.Series(y, index=mat.index)

    full_fit = invert_source_footprints(mat, series, n_bootstrap=50)
    full = full_fit.regions.set_index("region")
    assert full.loc["A", "beta"] == pytest.approx(2.0, rel=0.03)
    assert full.loc["B", "beta"] == pytest.approx(1.0, rel=0.05)

    # Without the remainder, the rest of the domain's flux loads onto A and B
    # (their footprints share the 1/BLH factor) and into the intercept.
    regions_only = invert_source_footprints(mat[["A", "B"]], series, n_bootstrap=50)
    biased = regions_only.regions.set_index("region")
    assert float(biased.loc["A", "beta_ci_low"]) > 2.0  # confidently wrong
    assert full_fit.intercept == pytest.approx(5.0, abs=1.0)
    assert regions_only.intercept > 10.0


def test_trajectory_features_report_the_remainder_footprint() -> None:
    ep = _three_area_endpoints(1)
    f = trajectory_features(ep, source_regions=_AREAS, physics=True, horizons_h=[(0.0, 12.0)])
    total = float(trajectory_endpoint_weights(ep).sum())
    parts = f["traj_footprint_A"] + f["traj_footprint_B"] + f["traj_footprint_other"]
    assert parts == pytest.approx(total, rel=1e-12)
    assert "traj_footprint_other_0_12h" in f
    assert "traj_footprint_other" not in trajectory_features(
        ep, source_regions=_AREAS, physics=True, remainder=None
    )


def test_overlapping_regions_warn(caplog: pytest.LogCaptureFixture) -> None:
    ep = _three_area_endpoints(4)
    overlapping = {"A": _AREAS["A"], "A_wide": (-3.0, 52.0, 1.0, 55.0)}
    with caplog.at_level(logging.WARNING):
        build_footprint_matrix(ep, overlapping)
    assert "overlap" in caplog.text


# --------------------------------------------------------------------------
# Ages are hours before arrival
# --------------------------------------------------------------------------


def test_positive_ages_are_rejected_not_silently_reversed() -> None:
    # Rain 2 h before arrival should scavenge only endpoints older than that.
    # With ages written as +hours, the cumulative rain ran from the far end, so
    # the endpoint 1 h back was washed out and the oldest ones were not.
    age = -np.arange(0, 13, dtype=float)
    rain = np.zeros(13)
    rain[2] = 5.0
    tr = pd.DataFrame({"age_h": age, "height": 200.0, "blh": 800.0, "rainfall": rain})
    w = trajectory_endpoint_weights(tr, scavenging_coeff=0.2)
    assert w[1] == pytest.approx(w[2]) and w[3] < 0.5 * w[2]

    flipped = tr.assign(age_h=-age)
    with pytest.raises(ValueError, match="hours before arrival"):
        trajectory_endpoint_weights(flipped, scavenging_coeff=0.2)
    with pytest.raises(ValueError, match="hours before arrival"):
        trajectory_features(flipped.assign(lat=52.0, lon=0.0))

    ep = _three_area_endpoints(6)
    ep_pos = ep.assign(age_h=-ep["age_h"])
    for call in (
        lambda: build_footprint_matrix(ep_pos, _AREAS),
        lambda: cluster_trajectories(ep_pos, n_clusters=2),
        lambda: wcwt(ep_pos, pd.Series(1.0, index=ep["receptor_date"].unique())),
    ):
        with pytest.raises(ValueError, match="hours before arrival"):
            call()


# --------------------------------------------------------------------------
# 2026-12-15 methodology recheck regressions (T1-T7)
# --------------------------------------------------------------------------


def test_nonuniform_endpoint_weights_conserve_duration_and_causal_rain_and_tile_edges() -> None:
    ep = pd.DataFrame(
        {
            "age_h": [0.0, -1.0, -3.0],
            "rainfall": 1.0,
            "blh": 1000.0,
            "height": 50.0,
            "lon": 0.0,
            "lat": 1.0,
            "date": pd.Timestamp("2022-01-01"),
        }
    )
    dry = trajectory_endpoint_weights(ep)
    wet = trajectory_endpoint_weights(ep, scavenging_coeff=1.0)
    np.testing.assert_allclose(dry, [0.0, 1.0, 2.0], atol=1e-12)
    assert float(dry.sum()) == pytest.approx(3.0)
    np.testing.assert_allclose(-np.log(wet[1:] / dry[1:]), [1.0, 3.0], atol=1e-12)

    # Tiled bboxes sharing lon=0 must partition endpoints without double-counting
    tiled = build_footprint_matrix(ep, {"L": (-1.0, 0.0, 0.0, 2.0), "R": (0.0, 0.0, 1.0, 2.0)})
    row = tiled.iloc[0]
    assert row["L"] == pytest.approx(0.0)
    assert row["R"] == pytest.approx(3.0)
    assert row["other"] == pytest.approx(0.0)


def test_constant_sum_footprints_flag_unidentifiable_and_warn() -> None:
    n = 120
    idx = pd.date_range("2022-01-01", periods=n, freq="D")
    a = (np.arange(n) % 25).astype(float)
    fp = pd.DataFrame({"A": a, "other": 24.0 - a}, index=idx)
    y = pd.Series(5.0 + 2.0 * fp["A"] + 1.0 * fp["other"], index=idx)
    with pytest.warns(UserWarning, match="rank-deficient or ill-conditioned"):
        inv = invert_source_footprints(fp, y, n_bootstrap=20)
    assert inv.effective_rank == 1
    assert inv.identifiable is False


def test_spillover_slope_change_rank_deficiency_scale_invariance_and_donor_cleaning() -> None:
    from normet.causal.ascm import scm_ascm
    from normet.causal.run_scm import run_scm

    n = 120
    idx = pd.date_range("2022-01-01", periods=n, freq="D")
    post = np.arange(n) >= n // 2

    # 1. T3: proportional exposure jump without policy effect is collinear -> skip bogus adjustment
    x_prop = np.array([1.0, 2.0, 3.0])[None, :] * (1.0 + post[:, None])
    y_prop = 10.0 + 5.0 * x_prop + np.sin(np.arange(n))[:, None]
    panel_prop = pd.concat(
        [
            pd.DataFrame({"date": idx, "ID": name, "value": y_prop[:, i], "expo": x_prop[:, i]})
            for name, i in [("T", 0), ("D1", 0), ("D2", 1), ("D3", 2)]
        ],
        ignore_index=True,
    )
    with pytest.warns(UserWarning, match="collinear"):
        res_prop = dw.transport_adjusted_scm(
            panel_prop,
            treated_unit="T",
            cutoff_date=idx[n // 2],
            spillover_exposure="expo",
            scm_backend="ascm",
            # De-meaned, the donors share one pre-period path and only the level tells them apart.
            scm_kwargs={"demean": False},
        )
    assert res_prop.gamma == 0.0
    assert abs(res_prop.att_debiased) < 1e-3

    # 2. T3 fixed F: time-invariant exposure identifies delta via unit FE without 0/0 NaNs
    xf = np.tile([1.0, 2.0, 3.0], (n, 1))
    yf = 10.0 + 5.0 * xf - 2.0 * xf * post[:, None]
    delta_f, se_f, p_f, theta_f, th_id_f, st_f = dw._spillover_slope_change(yf, xf, post)
    assert delta_f == pytest.approx(-2.0, abs=1e-10)
    assert np.isfinite(se_f) and np.isfinite(p_f)
    assert np.isnan(theta_f) and th_id_f is False and st_f == "unit_fe_absorbed_pre"

    # 3. T3 scale 1e-8: exposure rescaling preserves delta * F identically
    rng = np.random.default_rng(1)
    xr = rng.uniform(size=(n, 3))
    yr = 10.0 + 5.0 * xr - 2.0 * xr * post[:, None]
    d1, *_ = dw._spillover_slope_change(yr, xr, post)
    d_tiny, *_ = dw._spillover_slope_change(yr, xr * 1e-8, post)
    assert d1 == pytest.approx(-2.0, rel=1e-9)
    assert d_tiny * 1e-8 == pytest.approx(d1, rel=1e-9)

    # 4. T6: run_scm(scm_backend="transport") preserves intraday cutoff timestamp
    ix_h = pd.date_range("2023-03-01", periods=240, freq="h")
    cut_h = ix_h[132]  # 2023-03-06 12:00:00
    blocks = []
    for u in ["T", "A", "B", "C"]:
        ex = rng.uniform(0.1, 1.0, len(ix_h))
        yv = 40.0 + 2.0 * np.sin(np.arange(len(ix_h))) + (5.0 - 3.0 * (ix_h >= cut_h)) * ex
        blocks.append(pd.DataFrame({"ID": u, "date": ix_h, "value": yv, "expo": ex}))
    panel_h = pd.concat(blocks, ignore_index=True)
    kw_h = dict(
        df=panel_h,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        donors=["A", "B", "C"],
        cutoff_date=str(cut_h),
        spillover_exposure="expo",
    )
    direct = dw.transport_adjusted_scm(**kw_h).synthetic
    via_run = run_scm(scm_backend="transport", **kw_h)
    assert direct.index[direct["spillover_adjustment"].abs() > 1e-8][0] == cut_h
    assert via_run.index[via_run["spillover_adjustment"].abs() > 1e-8][0] == cut_h

    # 5. T7: donor cleaning before refit removes ridge-extrapolation bias outside donor hull
    factor = 1.0 + 0.5 * np.sin(np.arange(n) * np.pi / 10.0)
    hull_rows = []
    for j, name in enumerate(["A", "B", "C", "T"], start=1):
        f_j = j * factor
        shift = -3.0 * f_j * post if name != "T" else np.zeros(n)
        hull_rows.append(
            pd.DataFrame(
                {
                    "date": idx,
                    "ID": name,
                    "value": 20.0 + 5.0 * f_j + shift,
                    "expo": f_j,
                    "s": shift,
                }
            )
        )
    hull_panel = pd.concat(hull_rows, ignore_index=True)
    kw_hull = dict(
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        donors=["A", "B", "C"],
        cutoff_date=str(idx[60]),
    )
    fit_hull = dw.transport_adjusted_scm(
        hull_panel,
        **kw_hull,
        spillover_exposure="expo",
        scm_backend="ascm",
        scm_kwargs={"ridge_lambda": 1.0},
    )
    ref_clean = scm_ascm(
        hull_panel.assign(value=hull_panel["value"] - hull_panel["s"]), **kw_hull, ridge_lambda=1.0
    )["synthetic"]
    assert fit_hull.gamma == pytest.approx(-3.0, abs=1e-9)
    assert fit_hull.att_naive > 10.0
    assert fit_hull.att_debiased == pytest.approx(float(ref_clean["effect"][post].mean()), abs=1e-9)
    assert abs(fit_hull.att_debiased) < 0.05


def test_multisite_bootstrap_ci_does_not_shrink_under_duplicate_stations() -> None:
    from normet.analysis.transport import invert_multisite_footprints

    rng = np.random.default_rng(881)
    n = 160
    ix = pd.date_range("2020-01-01", periods=n, freq="D")
    f = pd.DataFrame({"A": rng.uniform(size=n)}, index=ix)
    y = pd.Series(4.0 + 2.0 * f["A"] + rng.normal(size=n), index=ix)
    widths = []
    for copies in (1, 25):
        fit = invert_multisite_footprints(
            {str(i): f for i in range(copies)},
            {str(i): y for i in range(copies)},
            n_bootstrap=200,
            alpha=0.0,
            non_negative=False,
            seed=42,
        )
        row = fit.regions.iloc[0]
        widths.append(float(row["beta_ci_high"] - row["beta_ci_low"]))
    assert widths[0] == pytest.approx(widths[1], rel=1e-9)
