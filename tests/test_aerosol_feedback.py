"""Trap 3 structural truth, forward holdouts, refusal and sharp sensitivity bounds."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.core.engine import resolve_engine
from normet.core.epistemic import (
    DiagnosticSignals,
    evaluate_epistemic_audit,
    extract_diagnostic_signals,
)
from normet.core.exceptions import ConfigError, DataError
from normet.pipeline import AutopilotConfig, run_autopilot


def _coupled(n=2400, seed=1234):
    """Solve C = E - .04 (H - 1000), H = 1000 + 140 Z - 10 (C - 50) + V."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    emissions = 50 + rng.normal(scale=7, size=n) - 8 * (np.arange(n) >= n // 2)
    noise = rng.normal(scale=15, size=n)
    c = 50 + (emissions - 50 - 0.04 * (140 * z + noise)) / (1 - 0.04 * 10)
    height = 1000 + 140 * z - 10 * (c - 50) + noise
    df = pd.DataFrame(
        dict(date=pd.date_range("2022", periods=n, freq="h"), PM25=c, blh=height, z850=z)
    )
    return df, emissions


@pytest.mark.parametrize("mode", ["2sls", "control_function"])
def test_structural_intervention_recovers_emissions_step(mode):
    df, truth = _coupled()
    result = nm.normalise_exogenous_iv(df, "PM25", mode=mode)
    assert isinstance(result, nm.ExogenousIVResult)
    assert result.point_identified and not result.weak_iv_warning
    assert result.audit.severity == "high"
    assert result.audit.first_stage_f > 10 and result.audit.first_stage_r2_oof > 0.15
    assert result.audit.schema.inferred
    assert set(result.audit.tests.window) == {"day", "night"}
    assert (result.audit.tests.hac_t < -3).all()
    out = result.df
    start = len(df) // 3
    assert out.normalised.iloc[:start].isna().all()
    assert out.normalised.iloc[start:].notna().all()

    def change(x):
        return x[len(x) // 2 :].mean() - x[start : len(x) // 2].mean()

    oracle = change(truth)
    naive = abs(change(out.standard.to_numpy()) - oracle)
    error = abs(change(out.normalised.to_numpy()) - oracle)
    assert naive > 1 and error / naive <= 0.30
    np.testing.assert_allclose(result.delta_feedback, out.normalised - out.standard)
    assert result.feedback_share == pytest.approx(
        out.delta_feedback.abs().mean() / out.observed.iloc[start:].abs().mean()
    )
    json.dumps(result.to_dict(), allow_nan=False)


def test_each_projection_uses_only_past_surface_and_current_synoptic_weather():
    df, _ = _coupled(720)
    df = df.assign(NO2=df.PM25, ssrd=df.blh, temp=df.blh, hour=df.PM25)
    roles = nm.CausalMetSchema(
        exogenous_synoptic=("z850",),
        feedback_prone=("blh",),
        calendar=("hour",),
        chemical_family=("NO2",),
    )

    def audit(data):
        return nm.audit_aerosol_feedback(data, "PM25", schema=roles, embargo=8)

    a = audit(df.sample(frac=1, random_state=11))
    changed = df.assign(PM25=-df.PM25, NO2=np.nan, ssrd=np.nan, temp=0, hour=1)
    pd.testing.assert_frame_equal(a.projected, audit(changed).projected)
    assert a.projected.iloc[:120].isna().all().all()
    for row in a.folds.itertuples():
        assert row.test_start - row.train_end == pd.Timedelta(hours=9)
        modified = df.copy()
        modified.loc[df.date > row.train_end, "blh"] += 10000
        modified.loc[df.date > row.test_end, "z850"] *= -1e6
        pd.testing.assert_frame_equal(
            a.projected.loc[: row.test_end], audit(modified).projected.loc[: row.test_end]
        )
    projected = a.projected.blh + a.residuals.blh
    np.testing.assert_allclose(projected.iloc[120:], df.blh.iloc[120:])


@pytest.mark.parametrize(
    "bad", ["PM25", "NO2", "PM2.5_ugm3", "O3_lag1", "CO", "ssrd", "t2m", "pblh", "value"]
)
def test_invalid_instrument_relabeling(bad):
    df, _ = _coupled()
    df[bad] = df.PM25
    roles = nm.CausalMetSchema(exogenous_synoptic=(bad,), feedback_prone=("blh",))
    with pytest.raises(ConfigError):
        nm.normalise_exogenous_iv(df, "PM25", schema=roles)


@pytest.mark.parametrize("mode", ["2sls", "control_function"])
@pytest.mark.parametrize("failure", ["f", "r2", "rank"])
def test_weak_instruments_refuse_points_even_if_one_metric_passes(failure, mode):
    df, _ = _coupled()
    if failure == "f":
        # Clock alone predicts BLH very well. The excluded instrument adds nothing.
        df["blh"] = (
            1000
            + 200 * np.cos(2 * np.pi * df.date.dt.hour / 24)
            + np.random.default_rng(1).normal(size=len(df))
        )
    elif failure == "r2":
        df.loc[df.index >= 2000, "blh"] += 4000
    else:
        df["t2m"] = 10 + 0.02 * df.blh
    r = nm.normalise_exogenous_iv(df, "PM25", mode=mode)
    assert r.weak_iv_warning and r.audit.severity == "weak_iv"
    assert not r.point_identified and r.reason and r.feedback_share is None
    assert r.df[["normalised", "delta_feedback"]].isna().all().all()
    assert r.df.standard.notna().any()
    if failure == "r2":
        assert r.audit.first_stage_f >= 10 and r.audit.first_stage_r2_oof < 0.15
    else:
        assert r.audit.first_stage_f < 10 and r.audit.first_stage_r2_oof >= 0.15
    signals = extract_diagnostic_signals(r)
    assert "W_WEAK_EXOGENOUS_IV" in {f.code for f in evaluate_epistemic_audit(signals).findings}


def test_daylight_filter_and_joint_projection():
    df, _ = _coupled()
    day = df.date.dt.hour.between(8, 16)
    df["ssrdc"] = day * (500 + 100 * np.random.default_rng(2).normal(size=len(day)))
    df["ssrd"] = np.where(day, df.ssrdc - df.PM25, 0)
    df.loc[500:520, "ssrd"] = 0
    a = nm.audit_aerosol_feedback(df, "PM25")
    assert not a.weak_iv_warning
    tests = a.tests.set_index(["variable", "window"])
    assert ("ssrd", "night") not in tests.index
    assert tests.loc[("ssrd", "day"), "n"] == (df.ssrd.iloc[400:] > 0).sum()
    assert tests.loc[("blh", "day"), "n"] == day.iloc[400:].sum()
    assert tests.loc[("blh", "night"), "n"] == (~day.iloc[400:]).sum()
    assert tests.loc[("ssrd", "day"), "hac_t"] < -3


def test_sharp_bounds_are_nested_and_cover_all_feasible_trends():
    dates = pd.to_datetime(["2020-01-01", "2020-03-03", "2021-04-01", "2024-02-03"])
    base, med, fb = [
        pd.Series(x, index=dates) for x in ([4.0, 3.0, 6.0, 1.0], [-2, 1, -1, 2], [3, -1, 4, -3])
    ]
    small = nm.partial_identification_bounds(
        base, med, fb, gamma_med=(0.3, 0.6), gamma_fb=(0.4, 0.9)
    )
    full = nm.partial_identification_bounds(base, med, fb)
    assert (small.df.lower >= full.df.lower).all()
    assert (small.df.upper <= full.df.upper).all()
    assert full.slope_lower <= small.slope_lower <= small.slope_upper <= full.slope_upper
    grid = np.linspace(0, 1, 11)
    paths = np.array([base + m * med + f * fb for m, f in itertools.product(grid, grid)])
    years = (dates - dates[0]).days.to_numpy() / 365.25
    slopes = np.polyfit(years, paths.T, 1)[0]
    np.testing.assert_allclose(full.df.lower, paths.min(axis=0))
    np.testing.assert_allclose(full.df.upper, paths.max(axis=0))
    np.testing.assert_allclose([full.slope_lower, full.slope_upper], [slopes.min(), slopes.max()])
    with pytest.raises(DataError):
        nm.partial_identification_bounds(base, med[::-1], fb)
    with pytest.raises(ConfigError):
        nm.partial_identification_bounds(base, med, fb, gamma_fb=(1.0, 0.0))


def test_diagnostics_and_refusal_distinguish_audit_from_correction():
    df, _ = _coupled(720)
    norm = df[["date"]].assign(observed=df.PM25, normalised=df.PM25 + df.z850)

    def diagnose(met, **options):
        return nm.diagnose_normalisation(
            norm,
            met,
            met_cols=["blh"],
            nonlinear_mrf=False,
            audit_mediation=False,
            audit_eiv=False,
            **options,
        )

    diag = diagnose(df)
    assert diag.audit_status["feedback"] == "completed"
    assert "feedback_first_stage_f" in set(diag.summary().metric)
    assert "Trap3_feedback=high" in str(diag)
    signals = extract_diagnostic_signals(diag, test_r2=0.9)
    assert DiagnosticSignals.from_dict(signals.to_dict()) == signals
    uncorrected = evaluate_epistemic_audit(signals)
    assert uncorrected.verdict == "REFUSED"
    assert {f.code for f in uncorrected.findings} >= {
        "W_TRAP3_COLLIDER_RISK",
        "E_SEVERE_COLLIDER_UNCORRECTED",
    }
    result = nm.normalise_exogenous_iv(df, "PM25")
    corrected = extract_diagnostic_signals(feedback=result, test_r2=0.9)
    assert corrected.feedback_share == result.feedback_share
    assert evaluate_epistemic_audit(corrected).verdict == "CAVEATED"
    missing = diagnose(df.drop(columns="z850"), audit_feedback=True)
    assert (
        missing.audit_status["feedback"] == "unavailable"
        and missing.audit_status["feedback_reason"]
    )
    assert diagnose(df, audit_feedback=False).aerosol_feedback is None


def test_autopilot_uses_raw_upper_air_data_and_keeps_primary(monkeypatch):
    from normet.pipeline import autopilot

    df, _ = _coupled(720)

    def primary(study, backend):
        assert study.met == ["blh"]
        out = study.frame.set_index("date")[["PM25"]].rename(columns={"PM25": "normalised"})
        return out, DiagnosticSignals(backend=backend, test_r2=0.9), {}

    monkeypatch.setattr(autopilot, "_fit", primary)
    config = AutopilotConfig(backend="world_model", allow_dml_challenger=False)
    r = run_autopilot(df, "PM25", config=config)
    assert r.signals.challenger_routes == ["exogenous_iv"]
    assert r.signals.feedback_share > 0
    assert r.signals.feedback_collider_severity == "high"
    assert "exogenous_iv" in r.arbitration["estimates"]
    assert "E_SEVERE_COLLIDER_UNCORRECTED" in r.summary()
    np.testing.assert_array_equal(r.normalised.normalised, df.PM25)
    json.dumps(r.to_dict(), allow_nan=False)
    weak = run_autopilot(df.assign(z850=0), "PM25", config=config)
    assert "exogenous_iv" not in weak.arbitration["estimates"]
    assert "W_WEAK_EXOGENOUS_IV" in weak.summary()


def test_engine_and_validation():
    engine = resolve_engine("exogenous_iv")
    assert engine.capabilities().supports_exogenous_iv
    df, _ = _coupled()
    with pytest.raises(ConfigError, match="unknown"):
        engine.fit(df, "PM25", covariates=["z850", "blh"], unknown=True)
    with pytest.raises(ConfigError, match="mode"):
        nm.normalise_exogenous_iv(df, "PM25", mode="ols")
    with pytest.raises(DataError, match="unique"):
        nm.audit_aerosol_feedback(pd.concat([df, df]), "PM25")
    with pytest.raises(DataError, match="finite"):
        nm.audit_aerosol_feedback(df.assign(z850=np.nan), "PM25")


def test_perfect_first_stage_does_not_turn_roundoff_into_evidence():
    df, _ = _coupled(720)
    df["blh"] = 1000 + 100 * df.z850
    result = nm.normalise_exogenous_iv(df, "PM25", mode="control_function")
    assert result.point_identified and result.audit.severity == "low"
    assert result.audit.tests.hac_t.isna().all()
    assert (result.audit.tests.status == "no residual variation").all()
    np.testing.assert_allclose(result.delta_feedback.dropna(), 0, atol=1e-10)
    constant = nm.normalise_exogenous_iv(df.assign(blh=0), "PM25")
    assert constant.weak_iv_warning and not constant.point_identified
    np.testing.assert_allclose(constant.df.standard.dropna(), df.PM25.iloc[240:])


def test_missing_targets_and_empty_radiation_window_are_not_negative_evidence():
    df, _ = _coupled(720)
    df.loc[240:, "PM25"] = np.nan
    iv = nm.normalise_exogenous_iv(df, "PM25")
    assert not iv.point_identified and "No evaluable" in iv.reason
    assert iv.df.normalised.isna().all()
    with pytest.raises(DataError, match="window"):
        nm.audit_aerosol_feedback(df.assign(PM25=np.nan), "PM25")
    with pytest.raises(DataError, match="window"):
        nm.audit_aerosol_feedback(df.assign(ssrd=0).drop(columns="blh"), "PM25")


def test_weak_iv_does_not_hide_severe_collider_risk():
    df, _ = _coupled(720)
    rng = np.random.default_rng(77)
    # Weak first-stage OOF R2 (< 0.15 -> weak_iv_warning=True) yet non-zero
    # instrument: point identification is refused while control-function test
    # still detects strong aerosol-BLH feedback.
    weak_z = 0.35 * df.z850 + rng.normal(scale=1.0, size=len(df))
    iv = nm.normalise_exogenous_iv(df.assign(z850=weak_z), "PM25")
    assert iv.weak_iv_warning and not iv.point_identified
    assert iv.audit.first_stage_r2_oof < 0.15
    s = extract_diagnostic_signals(iv, test_r2=0.95)
    assert s.feedback_collider_severity == "high"
    verdict = evaluate_epistemic_audit(s)
    assert verdict.verdict == "REFUSED"
    assert {f.code for f in verdict.findings} >= {
        "W_WEAK_EXOGENOUS_IV",
        "W_TRAP3_COLLIDER_RISK",
        "E_SEVERE_COLLIDER_UNCORRECTED",
    }


def test_zero_feedback_valid_iv_has_low_risk_and_dead_iv_cannot_fabricate_feedback():
    rng = np.random.default_rng(42)
    n = 2400
    dates = pd.date_range("2022", periods=n, freq="h")
    z = rng.normal(size=n)
    blh = 500 + 150 * z + 100 * rng.normal(size=n)
    # Strong ordinary dispersion (M -> Y) with strictly zero aerosol feedback (Y -/-> M).
    pm25 = 40 - 0.05 * blh + rng.normal(scale=3.0, size=n)
    df = pd.DataFrame({"date": dates, "PM25": pm25, "blh": blh, "z850": z})
    audit = nm.audit_aerosol_feedback(df, "PM25")
    assert not audit.weak_iv_warning
    assert audit.first_stage_f > 100
    assert audit.severity == "low" and audit.collider_severity == "low"
    assert (audit.tests["hac_t"].abs() < 1.96).all()
    assert audit.exclusion_status == "untestable_just_identified"

    # A completely dead instrument (z850 == 0) cannot separate M -> Y from Y -> M.
    dead = nm.normalise_exogenous_iv(df.assign(z850=0.0), "PM25")
    assert dead.weak_iv_warning and not dead.point_identified
    assert dead.audit.severity == "weak_iv"
    assert (dead.audit.tests["status"] == "unidentified_weak_iv").all()
    assert dead.audit.tests["hac_t"].isna().all()


def test_overidentified_hansen_j_passes_valid_iv_and_refuses_exclusion_violation():
    rng = np.random.default_rng(123)
    n = 2400
    dates = pd.date_range("2022", periods=n, freq="h")
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    emissions = 50 + rng.normal(scale=7, size=n) - 8 * (np.arange(n) >= n // 2)
    noise = rng.normal(scale=15, size=n)

    # 1. Valid over-identified IV (both z500 and u850 excluded) with strong feedback.
    c_valid = 50 + (emissions - 50 - 0.04 * (120 * z1 + 80 * z2 + noise)) / (1 - 0.04 * 10)
    h_valid = 1000 + 120 * z1 + 80 * z2 - 10 * (c_valid - 50) + noise
    df_valid = pd.DataFrame(
        {"date": dates, "PM25": c_valid, "blh": h_valid, "z500": z1, "u850": z2}
    )
    iv_ok = nm.normalise_exogenous_iv(df_valid, "PM25")
    assert iv_ok.point_identified
    assert iv_ok.exclusion_status == "passed"
    assert iv_ok.overid_p_value is not None and iv_ok.overid_p_value >= 0.05
    assert iv_ok.audit.collider_severity == "high"

    # 2. Synoptic advection exclusion violation (u850 -> PM25 directly, zero feedback).
    h_adv = 500 + 120 * z1 + 80 * z2 + 100 * rng.normal(size=n)
    c_adv = 40 - 0.05 * h_adv + 2.5 * z2 + rng.normal(scale=3.0, size=n)
    df_adv = pd.DataFrame({"date": dates, "PM25": c_adv, "blh": h_adv, "z500": z1, "u850": z2})
    iv_bad = nm.normalise_exogenous_iv(df_adv, "PM25")
    assert not iv_bad.point_identified
    assert iv_bad.exclusion_status == "rejected"
    assert iv_bad.overid_p_value is not None and iv_bad.overid_p_value < 0.05
    assert iv_bad.reason and "exclusion" in iv_bad.reason.lower()
    assert iv_bad.df["normalised"].isna().all()
    assert iv_bad.df["standard"].notna().any()
    signals = extract_diagnostic_signals(iv_bad, test_r2=0.9)
    assert signals.feedback_exclusion_status == "rejected"
    verdict = evaluate_epistemic_audit(signals)
    assert "W_IV_EXCLUSION_VIOLATED" in {f.code for f in verdict.findings}
    assert verdict.verdict == "REFUSED"
    json.dumps(iv_bad.to_dict(), allow_nan=False)

    # 3. Over-identified weak instruments refuse Hansen J as unavailable rather than passing.
    weak_overid = df_valid.assign(z500=0.0, u850=0.0)
    iv_weak = nm.normalise_exogenous_iv(weak_overid, "PM25")
    assert iv_weak.weak_iv_warning and not iv_weak.point_identified
    assert iv_weak.exclusion_status == "unavailable"
    assert iv_weak.overid_stat is None and iv_weak.overid_p_value is None


def test_corrected_diagnostics_retain_design_and_require_matching_contrast():
    df, _ = _coupled(720)
    iv = nm.normalise_exogenous_iv(df, "PM25", n_splits=4, embargo=12)

    def checked(frame):
        diag = nm.diagnose_normalisation(
            frame, df, met_cols=["blh"], nonlinear_mrf=False, audit_mediation=False, audit_eiv=False
        )
        return extract_diagnostic_signals(diag)

    s = checked(iv.df)
    assert s.feedback_corrected and s.feedback_share == pytest.approx(iv.feedback_share)
    assert s.feedback_first_stage_f == pytest.approx(iv.audit.first_stage_f)
    assert not checked(iv.df.assign(normalised=iv.df.standard)).feedback_corrected


@pytest.mark.parametrize("mode", ["2sls", "control_function"])
def test_second_stage_training_and_reference_are_forward_only(mode):
    df, _ = _coupled(720)
    result = nm.normalise_exogenous_iv(df, "PM25", mode=mode, embargo=4)
    changed = df.copy()
    changed.loc[480:, "PM25"] += 100
    changed.loc[600:, "blh"] += 10
    updated = nm.normalise_exogenous_iv(changed, "PM25", mode=mode, embargo=4)
    pd.testing.assert_frame_equal(updated.df.iloc[:480], result.df.iloc[:480])
    # Even within the current holdout its new concentration must have unit
    # response without changing either fitted adjustment or their contrast.
    for name in ("standard", "normalised"):
        np.testing.assert_allclose(
            updated.df[name].iloc[480:600] - result.df[name].iloc[480:600], 100
        )


def test_custom_roles_are_routed_and_compared_only_on_shared_days():
    df, _ = _coupled(720)
    df = df.rename(columns={"z850": "upper_air", "blh": "mixing_depth"})
    roles = nm.CausalMetSchema(exogenous_synoptic=("upper_air",), feedback_prone=("mixing_depth",))
    cfg = AutopilotConfig(
        backend="world_model",
        n_cores=1,
        allow_dml_challenger=False,
        feedback_schema=roles,
        model_config={"met_head": "linear", "met_interactions": False},
        normalise_config={"n_samples": 12},
    )
    result = run_autopilot(df, "PM25", config=cfg)
    assert result.signals.challenger_routes == ["exogenous_iv"]
    assert result.arbitration["common_days"] == 20
    daily = result.normalised.normalised.iloc[240:].resample("D").mean()
    assert result.arbitration["estimates"]["world_model"] == pytest.approx(
        nm.theil_sen(daily).slope
    )
    assert (
        result.arbitration["full_record_estimates"]["world_model"]
        == result.facts.get("trend").value
    )
    json.dumps(result.to_dict(), allow_nan=False)
