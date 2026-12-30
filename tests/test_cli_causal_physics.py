# tests/test_cli_causal_physics.py
"""CLI, agent Tools, and MCP wiring tests for Trap 1 (mediation) and Trap 3 (EIV)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from normet.agent.tools import Tools
from normet.app.cli import _build_cli


def _hourly_fixture(path: Path, n_days: int = 35, seed: int = 123) -> Path:
    rng = np.random.default_rng(seed)
    n = n_days * 24
    dates = pd.date_range("2023-01-01", periods=n, freq="h")
    hour = dates.hour.to_numpy(dtype=float)
    t_yr = np.arange(n, dtype=float) / (24.0 * 365.25)

    t2m = (
        10.0
        - 8.0 * np.cos(2.0 * np.pi * np.arange(n) / (24.0 * 30.0))
        - 3.0 * np.cos(2.0 * np.pi * hour / 24.0)
        + rng.normal(0.0, 1.0, n)
    )
    ws = np.clip(3.0 + rng.normal(0.0, 0.8, n), 0.5, 9.0)
    blh_true = np.clip(
        500.0 - 250.0 * np.cos(2.0 * np.pi * hour / 24.0) + rng.normal(0.0, 50.0, n), 60.0, 1500.0
    )
    blh_obs = blh_true * np.exp(rng.normal(0.0, 0.30, n))
    blh_rep2 = blh_true * np.exp(rng.normal(0.0, 0.30, n))
    sonde = np.where((dates.hour == 0) | (dates.hour == 12), blh_true, np.nan)
    hdd = np.maximum(0.0, 16.0 - t2m)
    vent = ws * blh_true
    v_ref = float(np.median(vent))
    val = 5.0 + (25.0 + 1.5 * hdd - 3.0 * t_yr) * (v_ref / vent) + rng.normal(0.0, 0.5, n)
    co = 1.0 + 10.0 * (v_ref / vent) + rng.normal(0.0, 0.1, n)

    df = pd.DataFrame(
        {
            "date": dates,
            "value": np.maximum(0.5, val),
            "CO": np.maximum(0.1, co),
            "ws": ws,
            "wd": (180.0 + 40.0 * np.sin(2.0 * np.pi * hour / 24.0)) % 360.0,
            "blh": blh_obs,
            "blh_merra2": blh_rep2,
            "blh_sonde": sonde,
            "t2m": t2m,
            "t_100m": t2m + 0.5,
            "net_lw": -40.0,
        }
    )
    df.to_csv(path, index=False)
    return path


def test_cli_met_features_stability(tmp_path: Path) -> None:
    inp = _hourly_fixture(tmp_path / "data.csv", n_days=5)
    out = tmp_path / "feat.csv"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "physics",
            "features",
            str(inp),
            "--include-stability",
            "--upper-temp",
            "t_100m",
            "--net-lw",
            "net_lw",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    df_out = pd.read_csv(out)
    for col in (
        "nocturnal_cooling_rate",
        "diurnal_temp_range",
        "hdd",
        "dtheta_dz",
        "radiative_cooling_flux",
    ):
        assert col in df_out.columns


def test_cli_mediation_and_tracer_commands(tmp_path: Path) -> None:
    inp = _hourly_fixture(tmp_path / "data.csv", n_days=25)
    runner = CliRunner()
    cli = _build_cli()

    # 1. audit mediation
    med_txt = tmp_path / "med.txt"
    med_json = tmp_path / "med.json"
    r1 = runner.invoke(
        cli,
        [
            "audit",
            "mediation",
            str(inp),
            "--target",
            "value",
            "--temp-col",
            "t2m",
            "--dispersion-vars",
            "ws,blh",
            "--log-transform",
            "--out",
            str(med_txt),
            "--json-out",
            str(med_json),
        ],
    )
    assert r1.exit_code == 0, r1.output
    assert "Thermal Mediation Audit" in med_txt.read_text(encoding="utf-8")
    payload = json.loads(med_json.read_text(encoding="utf-8"))
    assert payload["over_adjustment_risk"] in ("low", "moderate", "high")

    # 2. physics tracer
    tr_out = tmp_path / "tracer.csv"
    r2 = runner.invoke(
        cli,
        [
            "physics",
            "tracer",
            str(inp),
            "--target",
            "value",
            "--tracer",
            "CO",
            "--dispersion-vars",
            "ws,blh",
            "--out",
            str(tr_out),
        ],
    )
    assert r2.exit_code == 0, r2.output
    df_tr = pd.read_csv(tr_out)
    assert {"observed", "normalised", "ratio"} <= set(df_tr.columns)

    # 3. physics path with Estimand C decoupling
    path_out = tmp_path / "path.csv"
    r3 = runner.invoke(
        cli,
        [
            "physics",
            "path",
            str(inp),
            "--target",
            "value",
            "--dispersion-vars",
            "ws,blh",
            "--thermal-vars",
            "t2m",
            "--model-config",
            '{"n_trials": 1, "cv_folds": 2}',
            "--n-samples",
            "10",
            "--conditional-k",
            "20",
            "--decouple-direct-thermal",
            "--heating-base",
            "16.0",
            "--out",
            str(path_out),
        ],
    )
    assert r3.exit_code == 0, r3.output
    df_p = pd.read_csv(path_out)
    assert {
        "observed",
        "normalised",
        "dispersion_normalised",
        "full_normalised",
        "thermal_divergence",
        "mediated_normalised",
        "direct_thermal_effect",
        "thermal_kink_effect",
    } <= set(df_p.columns)


def test_cli_eiv_calibrate_simex_audit(tmp_path: Path) -> None:
    inp = _hourly_fixture(tmp_path / "data.csv", n_days=25)
    runner = CliRunner()
    cli = _build_cli()

    # 1. physics calibrate-met
    cal_out = tmp_path / "cal.csv"
    cal_sum = tmp_path / "cal.json"
    r1 = runner.invoke(
        cli,
        [
            "physics",
            "calibrate-met",
            str(inp),
            "--met-col",
            "blh",
            "--reference-col",
            "blh_sonde",
            "--conditioning-cols",
            "ws,t2m",
            "--summary-out",
            str(cal_sum),
            "--out",
            str(cal_out),
        ],
    )
    assert r1.exit_code == 0, r1.output
    assert "blh_calibrated" in pd.read_csv(cal_out).columns
    assert "reliability_overall" in json.loads(cal_sum.read_text(encoding="utf-8"))

    # 1b. physics fuse-blh (zero-sonde RTS Kalman fusion)
    fuse_out = tmp_path / "fused.csv"
    fuse_sum = tmp_path / "fused.json"
    r1b = runner.invoke(
        cli,
        [
            "physics",
            "fuse-blh",
            str(inp),
            "--blh-col",
            "blh",
            "--ws-col",
            "ws",
            "--temp-col",
            "t2m",
            "--kalman-tau-hours",
            "4.0",
            "--summary-out",
            str(fuse_sum),
            "--out",
            str(fuse_out),
        ],
    )
    assert r1b.exit_code == 0, r1b.output
    assert "blh_latent" in pd.read_csv(fuse_out).columns
    fuse_payload = json.loads(fuse_sum.read_text(encoding="utf-8"))
    assert "estimated_night_noise_sd" in fuse_payload
    assert "proxy_r2_oof" in fuse_payload
    assert "kalman_weight_day" in fuse_payload

    # 2. physics simex (with AR(1) autocorrelated error option)
    sim_out = tmp_path / "simex.csv"
    curve_out = tmp_path / "curve.csv"
    sim_sum = tmp_path / "simex.json"
    r2 = runner.invoke(
        cli,
        [
            "physics",
            "simex",
            str(inp),
            "--target",
            "value",
            "--covariates",
            "ws,blh",
            "--reanalysis-cols",
            '{"blh": ["blh", "blh_merra2"]}',
            "--error-autocorr",
            "0.7",
            "--lambdas",
            "0,0.5,1.0,1.5",
            "--n-sim",
            "2",
            "--method",
            "world_model",
            "--curve-out",
            str(curve_out),
            "--summary-out",
            str(sim_sum),
            "--out",
            str(sim_out),
        ],
    )
    assert r2.exit_code == 0, r2.output
    assert {"observed", "normalised", "naive_normalised"} <= set(pd.read_csv(sim_out).columns)
    assert len(pd.read_csv(curve_out)) == 4
    assert json.loads(sim_sum.read_text(encoding="utf-8"))["error_autocorr"] == pytest.approx(0.7)

    # 2b. do-all --engine world_model with explicit background subtraction (--background auto)
    wm_out = tmp_path / "wm.csv"
    wm_sum = tmp_path / "wm.json"
    r_wm = runner.invoke(
        cli,
        [
            "do-all",
            str(inp),
            "--engine",
            "world_model",
            "--target",
            "value",
            "--covariates",
            "ws,blh",
            "--background",
            "auto",
            "--bg-quantile",
            "0.05",
            "--summary",
            str(wm_sum),
            "--out",
            str(wm_out),
        ],
    )
    assert r_wm.exit_code == 0, r_wm.output
    wm_payload = json.loads(wm_sum.read_text(encoding="utf-8"))
    assert wm_payload["background"] == "auto"
    assert "value" in wm_payload["bg_offset"]
    assert wm_payload["bg_offset"]["value"] >= 0.0

    # 3. audit eiv on the simex output aligned with input meteorology
    eiv_txt = tmp_path / "eiv.txt"
    eiv_json = tmp_path / "eiv.json"
    r3 = runner.invoke(
        cli,
        [
            "audit",
            "eiv",
            str(sim_out),
            "--met",
            str(inp),
            "--out",
            str(eiv_txt),
            "--json-out",
            str(eiv_json),
        ],
    )
    assert r3.exit_code == 0, r3.output
    assert "Diurnal Well-Mixed Layer EIV Audit" in eiv_txt.read_text(encoding="utf-8")
    assert json.loads(eiv_json.read_text(encoding="utf-8"))["severity"] in (
        "low",
        "moderate",
        "high",
    )

    # 4. audit diagnose includes integrated Trap 1 & Trap 3 audits by default, and flags suppress them
    diag_txt = tmp_path / "diag.txt"
    r4 = runner.invoke(
        cli,
        [
            "audit",
            "diagnose",
            str(sim_out),
            "--met",
            str(inp),
            "--met-vars",
            "ws,blh,t2m",
            "--no-nonlinear",
            "--out",
            str(diag_txt),
        ],
    )
    assert r4.exit_code == 0, r4.output
    diag_body = diag_txt.read_text(encoding="utf-8")
    assert "Thermal mediation audit" in diag_body
    assert "Diurnal BLH EIV audit" in diag_body

    diag_off = tmp_path / "diag_off.txt"
    r4_off = runner.invoke(
        cli,
        [
            "audit",
            "diagnose",
            str(sim_out),
            "--met",
            str(inp),
            "--met-vars",
            "ws,blh,t2m",
            "--no-nonlinear",
            "--no-audit-mediation",
            "--no-audit-eiv",
            "--out",
            str(diag_off),
        ],
    )
    assert r4_off.exit_code == 0, r4_off.output
    off_body = diag_off.read_text(encoding="utf-8")
    assert "Thermal mediation audit" not in off_body
    assert "Diurnal BLH EIV audit" not in off_body

    # 5. diagnose resolves df_prep and saved resample_data provenance from --model archive
    import normet as nm

    met_frame = pd.read_csv(inp)
    wide_pool = met_frame.copy()
    wide_pool["t2m"] = np.linspace(-15.0, 45.0, len(wide_pool))
    pool_csv = tmp_path / "wide_pool.csv"
    wide_pool.to_csv(pool_csv, index=False)
    run_art = nm.save_run(
        nm.make_run(
            result=pd.read_csv(sim_out),
            df_prep=met_frame.assign(set="training"),
            kind="do_all",
            extra={"resample_data": str(pool_csv)},
        ),
        tmp_path / "norm_run",
    )["artifact"]
    diag_run_txt = tmp_path / "diag_from_run.txt"
    r5 = runner.invoke(
        cli,
        [
            "audit",
            "diagnose",
            str(sim_out),
            "--model",
            str(run_art),
            "--met-vars",
            "ws,blh,t2m",
            "--no-nonlinear",
            "--no-audit-mediation",
            "--no-audit-eiv",
            "--out",
            str(diag_run_txt),
        ],
    )
    assert r5.exit_code == 0, r5.output
    run_body = diag_run_txt.read_text(encoding="utf-8")
    assert "Pool-in-target support" in run_body
    assert "Training support (target in train)" in run_body
    assert "resampling-pool" in run_body and "vs training data" in run_body


def test_agent_tools_sync_and_argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inp = _hourly_fixture(tmp_path / "data.csv", n_days=25)
    tools = Tools(roots=[str(tmp_path)])

    # Synchronous tools run directly inside allowed roots.
    med_text = tools.audit_mediation("value", data=str(inp), dispersion_vars=["ws", "blh"])
    assert "Thermal Mediation Audit" in med_text

    cal_csv = tmp_path / "cal_agent.csv"
    cal_text = tools.calibrate_met(
        str(inp), met_col="blh", reference_col="blh_sonde", out_path=str(cal_csv)
    )
    assert "Regression Calibration" in cal_text
    assert cal_csv.exists()

    fuse_csv = tmp_path / "fuse_agent.csv"
    fuse_text = tools.fuse_blh(str(inp), blh_col="blh", out_path=str(fuse_csv))
    assert "Latent Multi-Proxy BLH Fusion" in fuse_text
    assert fuse_csv.exists()

    # Build a synthetic normalised CSV for sync audit_eiv.
    df_in = pd.read_csv(inp)
    norm_csv = tmp_path / "norm.csv"
    pd.DataFrame(
        {"date": df_in["date"], "observed": df_in["value"], "normalised": df_in["value"]}
    ).to_csv(norm_csv, index=False)
    eiv_text = tools.audit_eiv(str(norm_csv), met_path=str(inp))
    assert "Diurnal Well-Mixed Layer EIV Audit" in eiv_text

    # Job-starting tools construct exact CLI argvs.
    captured: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(
        tools, "_start", lambda kind, argv, label: captured.append((kind, argv)) or f"job:{kind}"
    )
    tools.start_normalise_path(
        "value",
        ["ws", "blh"],
        ["t2m"],
        data=str(inp),
        conditional_k=30,
        decouple_direct_thermal=True,
        heating_base_c=16.0,
    )
    tools.start_normalise_tracer("value", "CO", data=str(inp), dispersion_vars=["ws"])
    tools.start_simex_deweather(
        "value", ["ws", "blh"], noise_sd={"blh": 0.3}, error_autocorr=0.7, data=str(inp)
    )
    tools.start_do_all(
        ["value"], ["ws", "blh"], data=str(inp), engine="world_model", background="auto"
    )

    assert [k for k, _ in captured] == [
        "normalise_path",
        "normalise_tracer",
        "simex_deweather",
        "world_model",
    ]
    assert captured[0][1][:2] == ["physics", "path"]
    assert "--dispersion-vars" in captured[0][1]
    assert "--decouple-direct-thermal" in captured[0][1]
    assert "--heating-base" in captured[0][1]
    assert captured[1][1][:2] == ["physics", "tracer"]
    assert "--tracer" in captured[1][1]
    assert captured[2][1][:2] == ["physics", "simex"]
    assert "--noise-sd" in captured[2][1]
    assert "--error-autocorr" in captured[2][1]
    assert captured[3][1][0] == "do-all"
    assert "--engine" in captured[3][1] and "world_model" in captured[3][1]
    assert "--background" in captured[3][1]
