"""CLI, agent Tools, and MCP wiring tests for feedback, climate_extremes, and shock_ssm."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

import normet as nm
from normet.agent.jobs import JobStore
from normet.agent.tools import Tools
from normet.app.cli import _build_cli


def _coupled_csv(path: Path, n: int = 720, seed: int = 42, *, with_advection: bool = False) -> Path:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="h")
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    if with_advection:
        blh = 500 + 120 * z1 + 80 * z2 + 100 * rng.normal(size=n)
        pm25 = 40 - 0.05 * blh + 2.5 * z2 + rng.normal(scale=3.0, size=n)
    else:
        emissions = 50 + rng.normal(scale=7, size=n) - 8 * (np.arange(n) >= n // 2)
        noise = rng.normal(scale=15, size=n)
        pm25 = 50 + (emissions - 50 - 0.04 * (120 * z1 + 80 * z2 + noise)) / (1 - 0.04 * 10)
        blh = 1000 + 120 * z1 + 80 * z2 - 10 * (pm25 - 50) + noise
    pd.DataFrame({"date": dates, "PM25": pm25, "blh": blh, "z500": z1, "u850": z2}).to_csv(
        path, index=False
    )
    return path


def _shock_csv(path: Path, n: int = 720, *, drop_gap: bool = True) -> Path:
    rng = np.random.default_rng(7)
    t = np.arange(n)
    start, stop = n // 2, n // 2 + 7 * 24
    dates = pd.date_range("2020-02-01", periods=n, freq="h")
    ws = np.maximum(0.2, rng.normal(3.0, 1.0, n))
    temp = 10.0 + 4.0 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1.5, n)
    y = np.exp(3.4 - 0.12 * ws + 0.015 * temp + rng.normal(0, 0.04, n))
    y[start:stop] *= 0.6
    df = pd.DataFrame({"date": dates, "ws": ws, "temp": temp, "NO2": y})
    if drop_gap:
        df = df.drop(index=[25, 400]).reset_index(drop=True)
    df.to_csv(path, index=False)
    return path


def _climate_monthly_csv(path: Path, months: int = 60) -> Path:
    t = np.arange(months) / 12.0
    df = pd.DataFrame(
        {
            "date": pd.date_range("2000-01-01", periods=months, freq="MS"),
            "trend": 30.0 - 1.0 * t,
            "temp": 5.0 + 0.75 * t,
        }
    )
    df["value"] = df["trend"] + 2.0 * df["temp"]
    df.to_csv(path, index=False)
    return path


def test_cli_audit_feedback_and_normalise_iv(tmp_path: Path) -> None:
    runner = CliRunner()
    cli = _build_cli()
    inp = _coupled_csv(tmp_path / "coupled.csv")

    # 1. audit feedback (text + JSON)
    txt_out = tmp_path / "fb_audit.txt"
    json_out = tmp_path / "fb_audit.json"
    r1 = runner.invoke(
        cli,
        [
            "audit",
            "feedback",
            str(inp),
            "--target",
            "PM25",
            "--synoptic",
            "z500,u850",
            "--feedback-vars",
            "blh",
            "--out",
            str(txt_out),
            "--json-out",
            str(json_out),
        ],
    )
    assert r1.exit_code == 0, r1.output
    assert "Trap 3 Aerosol-BLH Feedback Audit" in txt_out.read_text(encoding="utf-8")
    audit_payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert audit_payload["severity"] == "high"
    assert audit_payload["exclusion_status"] == "passed"

    # Partial custom schema fails explicitly.
    r_bad = runner.invoke(
        cli,
        [
            "audit",
            "feedback",
            str(inp),
            "--target",
            "PM25",
            "--synoptic",
            "z500",
            "--out",
            str(txt_out),
        ],
    )
    assert r_bad.exit_code != 0

    # 2. do-all --engine iv (valid over-ID)
    iv_csv = tmp_path / "iv.csv"
    iv_json = tmp_path / "iv_summary.json"
    r2 = runner.invoke(
        cli,
        [
            "do-all",
            str(inp),
            "--engine",
            "iv",
            "--target",
            "PM25",
            "--iv-mode",
            "control_function",
            "--out",
            str(iv_csv),
            "--summary",
            str(iv_json),
        ],
    )
    assert r2.exit_code == 0, r2.output
    iv_summary = json.loads(iv_json.read_text(encoding="utf-8"))
    assert iv_summary["point_identified"] is True
    assert iv_summary["exclusion_status"] == "passed"
    assert {"date", "observed", "standard", "normalised", "delta_feedback"} <= set(
        pd.read_csv(iv_csv).columns
    )

    # 3. do-all --engine iv refuses exclusion-violated synoptic advection.
    adv_inp = _coupled_csv(tmp_path / "adv.csv", n=1800, with_advection=True)
    adv_json = tmp_path / "adv_summary.json"
    r3 = runner.invoke(
        cli,
        [
            "do-all",
            str(adv_inp),
            "--engine",
            "iv",
            "--target",
            "PM25",
            "--out",
            str(tmp_path / "adv_iv.csv"),
            "--summary",
            str(adv_json),
        ],
    )
    assert r3.exit_code == 0, r3.output
    adv_summary = json.loads(adv_json.read_text(encoding="utf-8"))
    assert adv_summary["point_identified"] is False
    assert adv_summary["exclusion_status"] == "rejected"


def test_cli_climate_penalty_and_tail_extremes(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    runner = CliRunner()
    cli = _build_cli()

    # 1. do-all --climate dual_penalty end-to-end
    clim_in = _climate_monthly_csv(tmp_path / "climate.csv")
    clim_out = tmp_path / "climate_penalty.csv"
    trends_out = tmp_path / "climate_trends.csv"
    summary_out = tmp_path / "climate_summary.json"
    r1 = runner.invoke(
        cli,
        [
            "do-all",
            str(clim_in),
            "--engine",
            "tree",
            "--tree-backend",
            "lightgbm",
            "--climate",
            "dual_penalty",
            "--target",
            "value",
            "--covariates",
            "temp,trend",
            "--resample-vars",
            "temp",
            "--static-start",
            "2000-01-01",
            "--static-end",
            "2000-12-31",
            "--shifting-years",
            "1",
            "--n-samples",
            "12",
            "--sampling",
            "balanced",
            "--model-config",
            '{"n_trials": 1, "nrounds": 4, "cv_folds": 2, "cv_embargo": 1}',
            "--n-cores",
            "1",
            "--out",
            str(clim_out),
            "--trends-out",
            str(trends_out),
            "--summary",
            str(summary_out),
        ],
    )
    assert r1.exit_code == 0, r1.output
    assert {"emission_static", "emission_shifting", "climate_penalty"} <= set(
        pd.read_csv(clim_out).columns
    )
    assert len(pd.read_csv(trends_out)) == 3
    cp_json = json.loads(summary_out.read_text(encoding="utf-8"))
    assert cp_json["n_months"] == 12

    # 2. analyse tails on wide CSV from real MY1 (with 63 missing hours!)
    my1 = nm.datasets.load_my1()
    draws_csv = tmp_path / "my1_draws.csv"
    pd.DataFrame(
        {
            "date": my1["date"],
            "draw_0": my1["NO2"] * 0.9,
            "draw_1": my1["NO2"],
            "draw_2": my1["NO2"] * 1.1,
        }
    ).to_csv(draws_csv, index=False)
    tail_out = tmp_path / "tails.csv"
    tail_json = tmp_path / "tails_summary.json"
    r2 = runner.invoke(
        cli,
        [
            "analyse",
            "tails",
            str(draws_csv),
            "--threshold",
            "WHO2021",
            "--pollutant",
            "NO2",
            "--out",
            str(tail_out),
            "--summary",
            str(tail_json),
        ],
    )
    assert r2.exit_code == 0, r2.output
    tj = json.loads(tail_json.read_text(encoding="utf-8"))
    assert tj["threshold"] == 25.0
    assert tj["metadata"]["n_days_retained"] == 242
    assert tj["metadata"]["n_days_dropped_incomplete"] == 2

    # 3. analyse tails on NPZ archive (strict allow_pickle=False datetime64 dates)
    days = pd.date_range("2022-01-01", periods=10, freq="D")
    npz_path = tmp_path / "draws.npz"
    np.savez(npz_path, draws=np.full((4, 10), 20.0), dates=days.to_numpy())
    r3 = runner.invoke(
        cli,
        [
            "analyse",
            "tails",
            str(npz_path),
            "--threshold",
            "15",
            "--tail-method",
            "wasserstein_barycenter",
            "--out",
            str(tmp_path / "tails_npz.csv"),
        ],
    )
    assert r3.exit_code == 0, r3.output

    # 4. analyse tails on a saved .joblib run archive from do_all (preserving variables_resample)
    df_run = pd.read_csv(clim_in)
    out_r, model_r, prep_r = nm.do_all(
        df_run,
        "value",
        covariates=["temp", "trend"],
        variables_resample=["temp"],
        backend="lightgbm",
        split_method="ts",
        train_fraction=0.7,
        n_samples=6,
        n_cores=1,
        model_config={"n_trials": 1, "nrounds": 4, "cv_folds": 2, "cv_embargo": 1},
    )
    run_art = nm.save_run(
        nm.make_run(
            result=out_r,
            model=model_r,
            df_prep=prep_r,
            kind="do_all",
            config={
                "target": "NO2",
                "covariates": ["temp", "trend"],
                "variables_resample": ["temp"],
                "log_transform": False,
            },
        ),
        tmp_path / "saved_run",
    )["artifact"]
    r4 = runner.invoke(
        cli,
        [
            "analyse",
            "tails",
            str(run_art),
            "--threshold",
            "WHO2021",
            "--n-samples",
            "6",
            "--out",
            str(tmp_path / "tails_run.csv"),
        ],
    )
    assert r4.exit_code == 0, r4.output
    assert len(pd.read_csv(tmp_path / "tails_run.csv")) >= 1

    # Non-tree saved run archive fails with a clear usage error rather than crashing.
    bad_art = nm.save_run(
        nm.make_run(
            result=out_r,
            model=object(),
            df_prep=prep_r,
            kind="world_model",
            config={"target": "NO2", "covariates": ["temp", "trend"]},
        ),
        tmp_path / "bad_run",
    )["artifact"]
    r_bad_run = runner.invoke(
        cli,
        ["analyse", "tails", str(bad_art), "--threshold", "25", "--out", str(tmp_path / "bad.csv")],
    )
    assert r_bad_run.exit_code != 0 and "single fitted tree model" in r_bad_run.output


def test_cli_shock_ssm_gam_tree_and_no_gaps(tmp_path: Path) -> None:
    runner = CliRunner()
    cli = _build_cli()
    inp = _shock_csv(tmp_path / "shock.csv", drop_gap=True)
    out_csv = tmp_path / "shock_out.csv"
    ev_csv = tmp_path / "shock_events.csv"
    st_csv = tmp_path / "shock_states.csv"
    sum_json = tmp_path / "shock_summary.json"

    r1 = runner.invoke(
        cli,
        [
            "do-all",
            str(inp),
            "--engine",
            "shock_ssm",
            "--target",
            "NO2",
            "--covariates",
            "ws,temp",
            "--met-head",
            "tree",
            "--train-size",
            "200",
            "--n-boot",
            "40",
            "--out",
            str(out_csv),
            "--events-out",
            str(ev_csv),
            "--states-out",
            str(st_csv),
            "--summary",
            str(sum_json),
        ],
    )
    assert r1.exit_code == 0, r1.output
    sj = json.loads(sum_json.read_text(encoding="utf-8"))
    assert sj["metadata"]["met_head"] == "tree"
    assert sj["metadata"]["n_missing_steps"] == 2
    assert (
        ev_csv.exists() and st_csv.exists() and len(pd.read_csv(out_csv)) == len(pd.read_csv(inp))
    )

    # --no-gaps rejects the gappy file explicitly.
    r_strict = runner.invoke(
        cli,
        [
            "do-all",
            str(inp),
            "--engine",
            "shock_ssm",
            "--target",
            "NO2",
            "--covariates",
            "ws,temp",
            "--no-gaps",
            "--out",
            str(tmp_path / "strict.csv"),
        ],
    )
    assert r_strict.exit_code != 0


def test_mcp_tools_sync_async_and_path_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    coupled_in = _coupled_csv(allowed / "coupled.csv")
    outside_in = _coupled_csv(outside / "secret.csv")
    draws_in = allowed / "draws.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=48, freq="h"),
            "draw_0": np.full(48, 30.0),
            "draw_1": np.full(48, 10.0),
        }
    ).to_csv(draws_in, index=False)

    tools = Tools(store=JobStore(home=str(allowed / "home")), roots=[str(allowed)])

    # 1. Synchronous audit_feedback and tail_extremes return strict JSON.
    fb_res = json.loads(
        tools.audit_feedback(
            "PM25", data=str(coupled_in), synoptic_cols=["z500", "u850"], feedback_cols=["blh"]
        )
    )
    assert fb_res["severity"] == "high" and fb_res["exclusion_status"] == "passed"

    tail_csv = allowed / "tail_out.csv"
    tail_res = json.loads(
        tools.tail_extremes(
            str(draws_in), threshold="WHO2021", pollutant="PM25", out_path=str(tail_csv)
        )
    )
    assert tail_res["threshold"] == 15.0 and tail_csv.exists()

    # 2. Path-boundary enforcement on read and write.
    for forbidden in (
        lambda: tools.audit_feedback("PM25", data=str(outside_in)),
        lambda: tools.tail_extremes(str(outside_in), threshold=15),
        lambda: tools.tail_extremes(
            str(draws_in), threshold=15, out_path=str(outside / "leak.csv")
        ),
        lambda: tools.start_do_all("PM25", engine="iv", data=str(outside_in)),
        lambda: tools.start_do_all(
            "PM25",
            ["blh"],
            climate="dual_penalty",
            static_start="2022-01-01",
            static_end="2022-01-10",
            data=str(outside_in),
        ),
        lambda: tools.start_do_all("PM25", ["blh"], engine="shock_ssm", data=str(outside_in)),
    ):
        with pytest.raises(PermissionError):
            forbidden()

    # 3. Job-starting tools construct exact CLI argvs via unified start_do_all.
    captured: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(
        tools, "_start", lambda kind, argv, label: captured.append((kind, argv)) or f"job:{kind}"
    )
    tools.start_do_all("PM25", engine="iv", data=str(coupled_in), iv_mode="control_function")
    tools.start_do_all(
        "PM25",
        ["blh", "z500"],
        climate="dual_penalty",
        static_start="2022-01-01",
        static_end="2022-01-10",
        data=str(coupled_in),
        shifting_years=1,
        sampling="balanced",
    )
    tools.start_do_all(
        "PM25",
        ["blh"],
        engine="shock_ssm",
        data=str(coupled_in),
        met_head="tree",
        allow_gaps=False,
        paired=False,
    )
    assert [k for k, _ in captured] == ["normalise_iv", "climate_penalty", "shock_ssm"]
    assert (
        captured[0][1][0] == "do-all"
        and "--engine" in captured[0][1]
        and "iv" in captured[0][1]
        and "--iv-mode" in captured[0][1]
    )
    assert (
        captured[1][1][0] == "do-all"
        and "--climate" in captured[1][1]
        and "dual_penalty" in captured[1][1]
        and "--static-start" in captured[1][1]
    )
    assert (
        captured[2][1][0] == "do-all"
        and "--engine" in captured[2][1]
        and "shock_ssm" in captured[2][1]
        and "--met-head" in captured[2][1]
        and "--no-gaps" in captured[2][1]
        and "--no-paired" in captured[2][1]
    )

    # 4. Live MCP server registration and invocation (if mcp SDK installed).
    pytest.importorskip("mcp")
    from normet.app.mcp_server import build_server

    server = build_server(tools, toolset="all")
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert {
        "normet_start_do_all",
        "normet_audit_feedback",
        "normet_tail_extremes",
    } <= names
    raw = asyncio.run(
        server.call_tool("normet_audit_feedback", {"target": "PM25", "data": str(coupled_in)})
    )
    assert "exclusion_status" in str(raw)
    # NormetError (ConfigError/DataError) surfaces cleanly as MCP ToolError.
    with pytest.raises(Exception, match="Missing|Unsafe|distinct|non-empty"):
        asyncio.run(
            server.call_tool(
                "normet_audit_feedback",
                {"target": "NONEXISTENT_COL", "data": str(coupled_in)},
            )
        )
