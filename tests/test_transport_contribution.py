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
