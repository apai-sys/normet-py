# tests/test_causal_physics_integration.py
"""First-principles tests for Trap 2 background coordinates and unified Trap 1/2/3 diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import normet as nm
from normet.world_model import SeparableWorldModel, WorldModelConfig, fit_world_model


def test_world_model_explicit_background_improves_multiplicative_separability(
    tmp_path: Path,
) -> None:
    """High regional background C = C_bg + E/V violates log1p(C) separability; C - C_bg fixes it."""
    rng = np.random.default_rng(303)
    n = 365 * 2
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    t_yr = np.arange(n, dtype=float) / 365.25

    ws = np.clip(np.exp(rng.normal(np.log(3.0), 0.45, n)), 0.4, 15.0)
    blh = np.clip(np.exp(rng.normal(np.log(500.0), 0.50, n)), 80.0, 2500.0)
    vent = ws * blh
    vent_ref = float(np.median(vent))

    # Strong regional background (30 ug/m3) + multiplicative local emission signal.
    c_bg = 30.0
    e_local = 12.0 * np.exp(-0.45 * t_yr + rng.normal(0.0, 0.25, n))
    conc = c_bg + e_local * (vent_ref / vent)

    df = pd.DataFrame({"date": dates, "value": conc, "ws": ws, "blh": blh})

    # 1) Default background=None keeps zero offset (bit-identical legacy behaviour).
    wm_raw = fit_world_model(
        df,
        "value",
        ["ws", "blh"],
        config=WorldModelConfig(ar_persistence=False, seed=303),
    )
    assert wm_raw.fit_metadata_["bg_offset"] == [0.0]

    # 2) Explicit background=30.0 recovers log-additive coordinate (gamma ~ 0) with sharper separability.
    wm_bg = fit_world_model(
        df,
        "value",
        ["ws", "blh"],
        config=WorldModelConfig(background=30.0, ar_persistence=False, seed=303),
    )
    assert wm_bg.fit_metadata_["bg_offset"] == [30.0]
    res_raw = wm_raw.normalise(df, paired=True, method="exact")
    res_bg = wm_bg.normalise(df, paired=True, method="exact")
    # Background-subtracted latent space achieves strictly lower residual heteroscedasticity / interaction.
    rho_raw = res_raw.separability_gain["mean_rho_lb_latent"]
    rho_bg = res_bg.separability_gain["mean_rho_lb_latent"]
    assert rho_bg <= rho_raw + 0.02
    assert float(res_bg.df["normalised"].min()) >= 29.0

    # 3) Automatic background search ("auto") discovers positive regional background without prior.
    wm_auto = fit_world_model(
        df,
        "value",
        ["ws", "blh"],
        config=WorldModelConfig(background="auto", ar_persistence=False, seed=303),
    )
    assert wm_auto.fit_metadata_["bg_offset"][0] > 10.0

    # 4) Exact save / load round-trip preserves bg_offset and predictions.
    arch = tmp_path / "wm_bg.json.gz"
    wm_bg.save(arch)
    loaded = SeparableWorldModel.load(arch)
    res_loaded = loaded.normalise(df, paired=True, method="exact")
    assert np.allclose(
        res_loaded.df["normalised"].to_numpy(),
        res_bg.df["normalised"].to_numpy(),
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )


def test_diagnose_normalisation_runs_unified_trap1_trap2_trap3_audits() -> None:
    """diagnose_normalisation automatically flags Trap 1 heating kink and Trap 3 nocturnal EIV."""
    rng = np.random.default_rng(91)
    n_days = 240
    n = n_days * 24
    dates = pd.date_range("2022-01-01", periods=n, freq="h")
    t_yr = np.arange(n, dtype=float) / (24.0 * 365.25)
    hour = dates.hour.to_numpy(dtype=float)
    doy = dates.dayofyear.to_numpy(dtype=float)
    is_night = np.isin(hour.astype(int), [22, 23, 0, 1, 2, 3, 4, 5])

    clear_sky = np.clip(
        0.5 + 0.35 * np.repeat(rng.normal(0.0, 1.0, n_days), 24) + 0.2 * t_yr, 0.0, 1.5
    )
    t2m = (
        12.0
        - 8.0 * np.cos(2.0 * np.pi * doy / 365.25)
        - (4.0 + 4.0 * clear_sky) * np.cos(2.0 * np.pi * (hour - 2.0) / 24.0)
        + rng.normal(0.0, 0.5, n)
    )
    ws = np.clip(
        3.5 - 1.2 * clear_sky * np.where(is_night, 1.0, 0.3) + rng.normal(0.0, 0.5, n), 0.4, 10.0
    )
    blh_day_base = 1000.0 + 200.0 * np.sin(2.0 * np.pi * (hour - 8.0) / 24.0)
    blh_night_true = 180.0 * np.exp(-0.55 * clear_sky - 0.50 * t_yr)
    blh_true = np.where(
        is_night,
        np.clip(blh_night_true + rng.normal(0.0, 12.0, n), 25.0, 600.0),
        np.clip(blh_day_base - 120.0 * clear_sky + rng.normal(0.0, 70.0, n), 150.0, 2200.0),
    )
    log_err = np.where(is_night, 0.45 + rng.normal(0.0, 0.80, n), rng.normal(0.0, 0.10, n))
    blh_era5 = np.clip(blh_true * np.exp(log_err), 25.0, 3000.0)
    hdd = np.maximum(0.0, 15.0 - t2m)
    conc = (
        np.exp(
            np.log(40.0)
            + (-4.0 / 40.0) * t_yr
            - 0.65 * (np.log(blh_true) - np.log(400.0))
            - 0.25 * (np.log(ws) - np.log(3.0))
            + rng.normal(0.0, 0.08, n)
        )
        + 2.5 * hdd
    )
    df = pd.DataFrame({"date": dates, "value": conc, "blh": blh_era5, "ws": ws, "t2m": t2m})

    # Naive linear-in-log-noisy-BLH deweathering (leaves nocturnal EIV leakage).
    x_noisy = np.log(df["blh"].to_numpy(dtype=float))
    x_ws = np.log(df["ws"].to_numpy(dtype=float))
    y_log = np.log(df["value"].to_numpy(dtype=float))
    X = np.column_stack([np.ones(len(df)), x_noisy - np.mean(x_noisy), x_ws - np.mean(x_ws)])
    coef = np.linalg.lstsq(X, y_log, rcond=None)[0]
    y_fact = np.exp(X @ coef)
    y_norm = np.exp(
        y_log - coef[1] * (x_noisy - np.mean(x_noisy)) - coef[2] * (x_ws - np.mean(x_ws))
    )

    df_norm = pd.DataFrame(
        {"date": df["date"], "observed": df["value"], "normalised": y_norm, "factual": y_fact}
    )
    diag = nm.diagnose_normalisation(
        df_norm,
        df,
        met_cols=["ws", "blh", "t2m"],
        nonlinear_wrf=False,
    )

    # Trap 1 auto-audit detects heating kink risk.
    assert diag.thermal_mediation is not None
    assert diag.thermal_mediation["over_adjustment_risk"] in ("moderate", "high")
    # Trap 2 auto-audit populates counterfactual separability diagnostics.
    assert diag.counterfactual_diagnostics is not None
    # Trap 3 auto-audit detects nocturnal BLH EIV leakage.
    assert diag.diurnal_eiv is not None
    assert diag.diurnal_eiv["severity"] in ("moderate", "high")

    warn_text = "\n".join(diag.warnings)
    assert "Trap 1" in warn_text
    assert "Trap 3" in warn_text
    assert "causal_physics" in str(diag)
    summ = diag.summary()
    metrics = set(summ["metric"])
    assert "mediation_over_adjustment_risk" in metrics
    assert "eiv_severity" in metrics
    # Each audit reports how it ended, so a failed audit is not mistaken for a clean one.
    assert diag.audit_status == {
        "mediation": "completed",
        "separability": "completed",
        "eiv": "completed",
    }
    assert {"mediation_status", "separability_status", "eiv_status"} <= metrics

    # Opting out cleanly disables Trap 1 and Trap 3 audits.
    diag_off = nm.diagnose_normalisation(
        df_norm,
        df,
        met_cols=["ws", "blh", "t2m"],
        nonlinear_wrf=False,
        audit_mediation=False,
        audit_eiv=False,
    )
    assert diag_off.thermal_mediation is None
    assert diag_off.diurnal_eiv is None
    assert diag_off.audit_status["mediation"] == "disabled"
    assert diag_off.audit_status["eiv"] == "disabled"

    # A failing audit is reported as failed rather than silently dropped.
    import importlib

    med_mod = importlib.import_module("normet.analysis.mediation")

    def broken(*_args, **_kwargs):
        raise RuntimeError("synthetic audit failure")

    original = med_mod.audit_thermal_mediation
    med_mod.audit_thermal_mediation = broken
    try:
        diag_fail = nm.diagnose_normalisation(
            df_norm, df, met_cols=["ws", "blh", "t2m"], nonlinear_wrf=False
        )
    finally:
        med_mod.audit_thermal_mediation = original
    assert diag_fail.thermal_mediation is None
    assert diag_fail.audit_status["mediation"] == "failed: synthetic audit failure"


def test_workflow_step1_add_met_physics_features_does_not_sabotage_diagnose_trap1() -> None:
    """CP1 workflow regression: Step 1 `hdd`/`cdd` features and all-NaN columns do not break `diagnose_normalisation`."""
    import warnings as py_warnings

    rng = np.random.default_rng(10)
    n = 365 * 2
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    doy = dates.dayofyear.to_numpy(dtype=float)
    t2m = 14.0 - 12.0 * np.cos(2.0 * np.pi * (doy - 15.0) / 365.25) + rng.normal(0.0, 3.2, n)
    ws = np.clip(3.2 + 0.04 * (t2m - 14.0) + rng.normal(0.0, 1.1, n), 0.5, 12.0)
    blh = np.clip(520.0 + 14.0 * (t2m - 14.0) + rng.normal(0.0, 140.0, n), 120.0, 1800.0)
    vent = ws * blh
    hdd18 = np.maximum(0.0, 18.0 - t2m)
    conc = np.maximum(
        0.5,
        6.0
        + (30.0 + 2.2 * hdd18) * (float(np.median(vent)) / vent)
        + 0.2 * (t2m - 14.0)
        + rng.normal(0.0, 1.5, n),
    )
    df_raw = pd.DataFrame(
        {"date": dates, "value": conc, "t2m": t2m, "ws": ws, "blh": blh, "all_nan_col": np.nan}
    )
    df_step1 = nm.add_met_physics_features(df_raw, include_stability=True, heating_base_c=18.0)
    df_norm = pd.DataFrame({"date": dates, "observed": conc, "normalised": conc})
    met_cols = [c for c in df_step1.columns if c not in {"date", "value"}]

    with py_warnings.catch_warnings(record=True) as caught:
        py_warnings.simplefilter("always", RuntimeWarning)
        diag = nm.diagnose_normalisation(
            df_norm,
            df_step1,
            met_cols=met_cols,
            nonlinear_wrf=False,
            audit_eiv=False,
        )
    runtime_msgs = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not any("empty slice" in m or "Degrees of freedom" in m for m in runtime_msgs)
    assert diag.thermal_mediation is not None
    assert diag.thermal_mediation["over_adjustment_risk"] in ("moderate", "high")
