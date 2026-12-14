"""Pre-trend diagnostics for synthetic-control fits.

The ``scm_panel`` fixture is the clean case: the treated unit equals
0.5*D1 + 0.5*D2 plus tiny noise before the cutoff, so the pre-period is
parallel and the test must stay quiet. Drift is then injected into the
treated unit's pre-period and the test must catch it.
"""

import numpy as np
import pandas as pd
import pytest

from normet.causal import run_scm, scm_diagnostics
from normet.causal.prediagnostics import PreTrend, pre_trend_test
from normet.causal.scm import scm

CUTOFF = "2023-05-01"
DONORS = ["D1", "D2", "D3", "D4", "D5", "D6"]


def _fit(panel: pd.DataFrame) -> pd.DataFrame:
    return scm(
        df=panel,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date=CUTOFF,
        donors=DONORS,
    )["synthetic"]


def test_pre_trend_is_quiet_on_a_parallel_pre_period(scm_panel):
    out = _fit(scm_panel)
    pt = pre_trend_test(out, CUTOFF)

    assert isinstance(pt, PreTrend)
    assert pt.n_periods == 120
    assert pt.verdict.startswith("ok")
    assert pt.p_slope >= 0.05
    assert 0.7 <= pt.rmpe_drift <= 1.3
    assert str(pt) == pt.verdict


def _drifted_panel(scm_panel: pd.DataFrame, ramp: float = 2.0) -> pd.DataFrame:
    """The toy panel with a linear pre-period ramp on the treated unit.

    The ramp starts at zero at the first day and reaches ``ramp`` at the day
    before the cutoff; the donors carry no trend, so the synthetic control
    cannot reproduce it and it survives in the pre-period residuals.
    """
    panel = scm_panel.copy()
    dates = pd.to_datetime(panel["date"])
    cutoff_ts = pd.Timestamp(CUTOFF)
    pre_days = dates < cutoff_ts
    first = dates.min()
    n_pre = int(pre_days.sum() // len(DONORS))  # one row per date per unit
    t = (dates - first).dt.days
    ramp_values = np.where(pre_days, ramp * t / max(n_pre - 1, 1), 0.0)
    is_t = panel["ID"].to_numpy() == "T"
    panel.loc[is_t, "value"] += ramp_values[is_t]
    return panel


def test_pre_trend_catches_an_injected_drift(scm_panel):
    """A slow linear ramp: the slope is decisive even though the drift ratio
    stays mild (the fit absorbs much of a monotone ramp's level)."""
    out = _fit(_drifted_panel(scm_panel))
    pt = pre_trend_test(out, CUTOFF)

    assert pt.verdict.startswith("fail")
    assert pt.p_slope < 0.01
    assert pt.rmpe_drift > 1.0
    assert pt.slope > 0


def test_pre_trend_flags_a_late_fit_breakdown_without_a_trend(scm_panel):
    """Noise that doubles in the final third of the pre-period: no trend (the
    slope stays quiet), but the drift ratio says the fit stops tracking."""
    rng = np.random.default_rng(7)
    panel = scm_panel.copy()
    dates = pd.to_datetime(panel["date"])
    cutoff_ts = pd.Timestamp(CUTOFF)
    pre_max = dates[dates < cutoff_ts].max()
    is_t = panel["ID"].to_numpy() == "T"
    is_late = ((dates > pre_max - pd.Timedelta(days=40)) & (dates < cutoff_ts)).to_numpy()
    extra = np.where(is_t & is_late, rng.normal(0, 1.25, len(panel)), 0.0)
    panel["value"] = panel["value"] + extra
    out = _fit(panel)
    pt = pre_trend_test(out, CUTOFF)

    assert pt.verdict.startswith("caution")
    assert "deteriorates" in pt.verdict
    assert pt.p_slope >= 0.01
    assert pt.rmpe_drift > 1.25


def test_pre_trend_reads_a_bare_dataframe_and_a_dict_the_same(scm_panel):
    out = _fit(scm_panel)
    pt_df = pre_trend_test(out, CUTOFF)
    pt_dict = pre_trend_test({"synthetic": out, "weights": None}, CUTOFF)

    assert pt_df.p_slope == pt_dict.p_slope
    assert pt_df.verdict == pt_dict.verdict


def test_pre_trend_is_insufficient_on_a_short_pre_period(scm_panel):
    # Four pre-period days: the counterfactual machinery still runs, but the
    # trend test refuses a p-value from two degrees of freedom.
    panel = scm_panel[pd.to_datetime(scm_panel["date"]) >= pd.Timestamp("2023-04-27")]
    out = _fit(panel)
    pt = pre_trend_test(out, CUTOFF)

    assert pt.n_periods == 4
    assert pt.verdict.startswith("insufficient")
    assert not np.isfinite(pt.slope)
    assert not np.isfinite(pt.p_slope)
    assert not np.isfinite(pt.rmpe_drift)


def test_pre_trend_rejects_a_frame_without_the_columns():
    with pytest.raises(ValueError, match="observed"):
        pre_trend_test(pd.DataFrame({"a": [1.0, 2.0]}), CUTOFF)
    with pytest.raises(ValueError, match="'synthetic' key"):
        pre_trend_test({"effect": pd.Series([1.0])}, CUTOFF)


def test_scm_diagnostics_carries_the_pre_trend(scm_panel):
    out = _fit(scm_panel)
    diag = scm_diagnostics(out, CUTOFF)
    pt = pre_trend_test(out, CUTOFF)

    expected_old = {
        "pre_n",
        "pre_rmse",
        "pre_mae",
        "pre_mape",
        "pre_r2",
        "post_n",
        "att",
        "att_cum",
        "post_rmse",
        "hhi",
        "effective_n_donors",
        "top_donors",
        "top_donor_share",
        "n_donors",
    }
    assert expected_old <= set(diag.keys())
    assert set(diag["pre_trend"]) == {"slope", "p_slope", "rmpe_drift", "n_periods", "verdict"}
    assert diag["pre_trend"]["p_slope"] == pt.p_slope
    assert diag["pre_trend"]["slope"] == pt.slope
    assert diag["pre_trend"]["verdict"] == pt.verdict


def test_pre_trend_slope_p_matches_the_textbook_ols_t_test():
    """The closed-form 2x2 inverse must reproduce the OLS t-test exactly.

    ``pre_trend_test`` builds the slope standard error without LAPACK (the
    ``np.linalg.inv`` call could SIGBUS inside a macOS GUI worker thread);
    this pins the arithmetic to scipy's independent OLS slope test.
    """
    from scipy import stats

    rng = np.random.default_rng(11)
    n = 60
    t = np.arange(n, dtype=float)
    err = 0.05 * t + rng.normal(0.0, 1.0, n)
    idx = pd.date_range("2023-01-01", periods=n + 5, freq="D")
    frame = pd.DataFrame(
        {"observed": np.r_[err, np.zeros(5)], "synthetic": 0.0},
        index=idx,
    )

    pt = pre_trend_test(frame, idx[n].strftime("%Y-%m-%d"), se_type="ols")
    ref_slope, _, _, ref_pvalue, _ = stats.linregress(t, err)

    assert pt.slope == pytest.approx(ref_slope, rel=1e-12)
    assert pt.p_slope == pytest.approx(ref_pvalue, rel=1e-10, abs=1e-15)


def test_pre_trend_test_defaults_to_the_low_frequency_se_with_ols_and_hac_opt_in():
    rng = np.random.default_rng(23)
    n = 80
    z = np.empty(n, dtype=float)
    z[0] = rng.normal()
    for t in range(1, n):
        z[t] = 0.85 * z[t - 1] + rng.normal(0.0, 0.5)
    idx = pd.date_range("2023-01-01", periods=n + 5, freq="D")
    frame = pd.DataFrame({"observed": np.r_[z, np.zeros(5)], "synthetic": 0.0}, index=idx)
    cutoff = idx[n].strftime("%Y-%m-%d")

    dflt = pre_trend_test(frame, cutoff)
    lowfreq = pre_trend_test(frame, cutoff, se_type="lowfreq")
    ols = pre_trend_test(frame, cutoff, se_type="ols")
    hac = pre_trend_test(frame, cutoff, se_type="hac")

    assert dflt.se_type == "lowfreq"
    assert dflt.p_slope == lowfreq.p_slope
    assert dflt.dof == int(0.4 * n ** (2 / 3))  # 7 cosines
    assert ols.se_type == "ols" and ols.dof == n - 2
    assert hac.se_type == "hac" and hac.hac_lags > 0
    # one slope, three standard errors; the persistent series is wider than OLS says
    assert dflt.slope == pytest.approx(ols.slope) == pytest.approx(hac.slope)
    assert dflt.se_slope > ols.se_slope
    with pytest.raises(ValueError, match="se_type"):
        pre_trend_test(frame, cutoff, se_type="bootstrap")


def test_pre_trend_test_keeps_its_size_on_persistent_residuals():
    # AR(1) gaps with phi = 0.7 and no trend, 27 points as in a monthly pre-period:
    # the classical standard error called a trend in about 0.4 of them.
    rng = np.random.default_rng(5)
    n, phi, reps = 27, 0.7, 400
    idx = pd.date_range("2017-01-31", periods=n + 1, freq="ME")
    cutoff = idx[n].strftime("%Y-%m-%d")
    rej = {"lowfreq": 0, "ols": 0}
    for _ in range(reps):
        e = np.empty(n)
        e[0] = rng.normal(0.0, 1.0 / np.sqrt(1 - phi**2))
        for t in range(1, n):
            e[t] = phi * e[t - 1] + rng.normal()
        frame = pd.DataFrame({"observed": np.r_[e, 0.0], "synthetic": 0.0}, index=idx)
        for se_type in rej:
            rej[se_type] += pre_trend_test(frame, cutoff, se_type=se_type).p_slope < 0.05
    assert rej["ols"] / reps > 0.3
    assert rej["lowfreq"] / reps < 0.12


def test_run_scm_result_feeds_the_test(scm_panel):
    res = run_scm(
        df=scm_panel,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date=CUTOFF,
        donors=DONORS,
    )
    pt = pre_trend_test(res, CUTOFF)
    assert pt.n_periods == 120
    assert pt.verdict.startswith("ok")


def test_an_sdid_fit_gets_a_note_not_a_parallel_trends_verdict(scm_panel):
    # sdid sets its level from time weights near the cutoff and does not assume a flat
    # pre-period gap, so a slope over the whole pre period does not test it.
    from normet.causal import BACKENDS

    kw = dict(
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date=CUTOFF,
        donors=DONORS,
    )
    res = BACKENDS["sdid"](df=scm_panel, **kw)
    noted = pre_trend_test(res, CUTOFF)
    assert noted.verdict.startswith("note: sdid does not assume a flat pre-period gap")
    assert "Placebo in time" in noted.verdict
    # the numbers are those of the plain test; only the reading changes
    plain = pre_trend_test(res["synthetic"], CUTOFF)
    assert not plain.verdict.startswith("note")
    assert noted.p_slope == plain.p_slope and noted.rmpe_drift == plain.rmpe_drift
    assert pre_trend_test(res["synthetic"], CUTOFF, backend="sdid").verdict == noted.verdict
    assert scm_diagnostics(res, cutoff_date=CUTOFF)["pre_trend"]["verdict"] == noted.verdict
