"""Regression tests for the v1.0 unified do_all API, 13-entry CLI hierarchy, and strict guards."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

import normet as nm
from normet.app.cli import _build_cli
from normet.core.exceptions import ConfigError


def _synthetic_hourly(n: int = 360, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n, freq="h")
    ws = np.clip(rng.normal(3.0, 1.0, n), 0.3, 10.0)
    t2m = 10.0 + 4.0 * np.sin(2.0 * np.pi * np.arange(n) / 24.0) + rng.normal(0, 1.0, n)
    y = np.exp(3.2 - 0.12 * ws + 0.015 * t2m + rng.normal(0, 0.05, n))
    return pd.DataFrame({"date": dates, "NO2": y, "ws": ws, "t2m": t2m})


def _coupled_iv_df(n: int = 480, seed: int = 19) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="h")
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    emissions = 45.0 + rng.normal(scale=6.0, size=n)
    noise = rng.normal(scale=12.0, size=n)
    pm25 = 45.0 + (emissions - 45.0 - 0.04 * (110 * z1 + 75 * z2 + noise)) / (1 - 0.04 * 10)
    blh = 900.0 + 110 * z1 + 75 * z2 - 10 * (pm25 - 45.0) + noise
    return pd.DataFrame({"date": dates, "PM25": pm25, "blh": blh, "z500": z1, "u850": z2})


def test_python_do_all_unified_engines_and_strict_conflicts() -> None:
    pytest.importorskip("lightgbm")
    df = _synthetic_hourly(240)
    fast_lgb = {"n_trials": 1, "nrounds": 10, "cv_folds": 2, "cv_embargo": 1}

    for eng in ("tree", "crossfit", "dml"):
        out, _, _ = nm.do_all(
            df,
            "NO2",
            engine=eng,
            tree_backend="lightgbm",
            integration="exact",
            covariates=["ws", "t2m", "hour"],
            model_config=fast_lgb,
            cv_folds=2 if eng != "tree" else None,
            n_cores=1,
        )
        assert {"observed", "normalised"} <= set(out.columns)

    out_wm, _, _ = nm.do_all(
        df,
        "NO2",
        engine="world_model",
        integration="exact",
        covariates=["ws", "t2m"],
    )
    assert {"observed", "normalised", "paired"} <= set(out_wm.columns)

    out_ssm, res_ssm, _ = nm.do_all(
        df,
        "NO2",
        engine="shock_ssm",
        covariates=["ws", "t2m"],
        model_config={"met_head": "gam", "train_size": 100, "n_boot": 20},
    )
    assert {"observed", "normalised", "paired"} <= set(out_ssm.columns)
    assert hasattr(res_ssm, "events")

    iv_df = _coupled_iv_df(480)
    out_iv, res_iv, _ = nm.do_all(
        iv_df,
        "PM25",
        engine="iv",
        cv_folds=3,
        model_config={"mode": "control_function"},
    )
    assert {"observed", "standard", "normalised"} <= set(out_iv.columns)
    assert res_iv.point_identified is True

    # Strict conflict detection (no silent fallbacks).
    with pytest.raises(ConfigError, match="Unknown `engine`"):
        nm.do_all(df, "NO2", engine="chronos-3", covariates=["ws"])
    with pytest.raises(ConfigError, match="integration"):
        nm.do_all(df, "NO2", engine="tree", integration="quantized", covariates=["ws"])
    with pytest.raises(ConfigError, match="integration"):
        nm.do_all(df, "NO2", engine="tree", integration="exact", method="mc", covariates=["ws"])
    with pytest.raises(ConfigError, match="tree_backend"):
        nm.do_all(df, "NO2", engine="world_model", tree_backend="lightgbm", covariates=["ws"])
    with pytest.raises(ConfigError, match="conflicts"):
        nm.do_all(df, "NO2", engine="dml", cross_fit=True, covariates=["ws"])
    with pytest.raises(ConfigError, match="does not support"):
        nm.do_all(df, "NO2", engine="shock_ssm", integration="exact", covariates=["ws"])
    with pytest.raises(ConfigError, match="does not support"):
        nm.do_all(iv_df, "PM25", engine="iv", covariates=["blh"])
    with pytest.raises(ConfigError, match="conflicts"):
        nm.do_all(
            df,
            "NO2",
            engine="tree",
            config=nm.SingleConfig(backend="world_model", covariates=["ws"]),
        )
    with pytest.raises(ConfigError, match="conflicts"):
        nm.do_all(
            df,
            "NO2",
            engine="world_model",
            config=nm.SingleConfig(backend="lightgbm", covariates=["ws"]),
        )


def test_cli_do_all_rejects_legacy_flags_and_cross_engine_misuse(tmp_path: Path) -> None:
    pytest.importorskip("click")
    runner = CliRunner()
    cli = _build_cli()
    src = tmp_path / "data.csv"
    _synthetic_hourly(120).to_csv(src, index=False)
    out = str(tmp_path / "out.csv")

    # Removed legacy do-all flags are explicitly rejected.
    for bad_flag in (
        ["--backend", "lightgbm"],
        ["--normalise-method", "dml"],
        ["--cross-fit"],
        ["--method", "fast"],
        ["--integration", "quantized"],
        ["--engine", "chronos-2"],
        ["--engine", "chronos-3"],
    ):
        res = runner.invoke(
            cli,
            ["do-all", str(src), "--target", "NO2", "--covariates", "ws", *bad_flag, "--out", out],
        )
        assert res.exit_code == 2, (bad_flag, res.output)

    # Cross-engine option misuse raises clean UsageError (exit 2), never silently ignored.
    misuse_cases = [
        (["--engine", "tree", "--met-head", "gam"], "--met-head"),
        (["--engine", "tree", "--dml-cutoff-days", "15"], "--dml-cutoff-days"),
        (["--engine", "tree", "--synoptic", "z500"], "--synoptic"),
        (["--engine", "tree", "--cv-folds", "3"], "--cv-folds"),
        (["--engine", "world_model", "--tree-backend", "lightgbm"], "--tree-backend"),
        (["--engine", "shock_ssm", "--integration", "exact"], "--integration"),
        (["--engine", "iv", "--covariates", "ws"], "--covariates"),
        (
            [
                "--engine",
                "dml",
                "--climate",
                "dual_penalty",
                "--static-start",
                "2023-01-01",
                "--static-end",
                "2023-01-03",
            ],
            "--climate",
        ),
        (["--engine", "tree", "--static-start", "2023-01-01"], "--climate static or dual_penalty"),
        (["--engine", "tree", "--climate", "static"], "--resample-data or both"),
        (
            ["--engine", "tree", "--climate", "static", "--static-start", "2023-01-01"],
            "both --static-start and --static-end",
        ),
        (["--engine", "chronos", "--integration", "fast"], "--integration"),
        (["--engine", "iv", "--no-paired"], "--paired"),
        (["--engine", "tree", "--no-debias"], "--debias"),
        (
            ["--engine", "tree", "--climate", "record", "--resample-data", str(src)],
            "--climate record",
        ),
    ]
    for extra, needle in misuse_cases:
        res = runner.invoke(
            cli,
            ["do-all", str(src), "--target", "NO2", "--covariates", "ws", *extra, "--out", out]
            if "--covariates" not in extra and "iv" not in extra
            else ["do-all", str(src), "--target", "NO2", *extra, "--out", out],
        )
        assert res.exit_code == 2, (extra, res.exit_code, res.output)
        assert needle in res.output, (extra, res.output)

    # Audit regression: shock_ssm honors model_config['met_head'] when --met-head is omitted,
    # and rejects conflicting --met-head vs model_config['met_head'].
    shock_summary = tmp_path / "ssm_sum.json"
    res_ssm_cfg = runner.invoke(
        cli,
        [
            "do-all",
            str(src),
            "--engine",
            "shock_ssm",
            "--target",
            "NO2",
            "--covariates",
            "ws,t2m",
            "--model-config",
            '{"met_head": "tree", "train_size": 72, "n_boot": 20}',
            "--summary",
            str(shock_summary),
            "--out",
            str(tmp_path / "ssm_cfg.csv"),
        ],
    )
    assert res_ssm_cfg.exit_code == 0, res_ssm_cfg.output
    import json

    assert json.loads(shock_summary.read_text(encoding="utf-8"))["metadata"]["met_head"] == "tree"
    res_ssm_bad_cfg = runner.invoke(
        cli,
        [
            "do-all",
            str(src),
            "--engine",
            "shock_ssm",
            "--target",
            "NO2",
            "--covariates",
            "ws,t2m",
            "--model-config",
            '{"n_boot": 10}',
            "--out",
            out,
        ],
    )
    assert res_ssm_bad_cfg.exit_code == 2 and "n_boot" in res_ssm_bad_cfg.output
    res_ssm_conflict = runner.invoke(
        cli,
        [
            "do-all",
            str(src),
            "--engine",
            "shock_ssm",
            "--target",
            "NO2",
            "--covariates",
            "ws,t2m",
            "--met-head",
            "gam",
            "--model-config",
            '{"met_head": "tree"}',
            "--out",
            out,
        ],
    )
    assert res_ssm_conflict.exit_code == 2 and "conflicts" in res_ssm_conflict.output

    # Audit regression: world_model --summary records non-null normalise_integration route.
    wm_sum = tmp_path / "wm_sum.json"
    res_wm = runner.invoke(
        cli,
        [
            "do-all",
            str(src),
            "--engine",
            "world_model",
            "--target",
            "NO2",
            "--covariates",
            "ws,t2m",
            "--summary",
            str(wm_sum),
            "--out",
            str(tmp_path / "wm_out.csv"),
        ],
    )
    assert res_wm.exit_code == 0, res_wm.output
    assert (
        json.loads(wm_sum.read_text(encoding="utf-8"))["normalise_integration"]
        == "world_quadrature"
    )


def test_native_bridge_translates_legacy_swift_commands() -> None:
    path = Path(__file__).resolve().parents[1] / "native-mac" / "bridge" / "normet_bridge.py"
    spec = importlib.util.spec_from_file_location("normet_bridge_v1_test", path)
    assert spec and spec.loader
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)

    tr = bridge._translate_cli_argv
    assert tr(["do-all", "a.csv", "--target", "NO2"]) == ["do-all", "a.csv", "--target", "NO2"]
    assert tr(
        [
            "do-all",
            "a.csv",
            "--backend",
            "lightgbm",
            "--normalise-method",
            "dml",
            "--method",
            "fast",
        ]
    ) == [
        "do-all",
        "a.csv",
        "--tree-backend",
        "lightgbm",
        "--integration",
        "fast",
        "--engine",
        "dml",
    ]
    assert tr(["deweather", "a.csv", "--target", "NO2", "--met-vars", "ws", "--method", "icn"]) == [
        "do-all",
        "--engine",
        "chronos",
        "a.csv",
        "--target",
        "NO2",
        "--covariates",
        "ws",
        "--chronos-mode",
        "icn",
    ]
    assert tr(["deweather", "--target", "NO2", "a.csv", "--met-vars", "ws"]) == [
        "do-all",
        "--engine",
        "chronos",
        "--target",
        "NO2",
        "a.csv",
        "--covariates",
        "ws",
    ]
    assert tr(["world-model", "a.csv", "--target", "NO2", "--met", "ws", "--unpaired"]) == [
        "do-all",
        "--engine",
        "world_model",
        "a.csv",
        "--target",
        "NO2",
        "--covariates",
        "ws",
        "--no-paired",
    ]
    assert tr(["normalise-ox", "a.csv", "--covariates", "ws"]) == [
        "physics",
        "ox",
        "a.csv",
        "--covariates",
        "ws",
    ]
    assert tr(["scm", "p.csv", "--treated", "T"]) == ["scm", "run", "p.csv", "--treated", "T"]
    assert tr(["scm", "run", "p.csv", "--treated", "T"]) == [
        "scm",
        "run",
        "p.csv",
        "--treated",
        "T",
    ]
    assert tr(["normalise", "run.joblib", "--method", "fast"]) == [
        "normalise",
        "run.joblib",
        "--integration",
        "fast",
    ]
