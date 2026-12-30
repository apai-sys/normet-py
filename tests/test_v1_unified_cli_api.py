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


def test_native_bridge_advertises_v1_commands_without_legacy_shim() -> None:
    path = Path(__file__).resolve().parents[1] / "native-mac" / "bridge" / "normet_bridge.py"
    spec = importlib.util.spec_from_file_location("normet_bridge_v1_test", path)
    assert spec and spec.loader
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)

    assert not hasattr(bridge, "_translate_cli_argv")
    assert not hasattr(bridge, "_LEGACY_SUBCOMMAND_MAP")
    cli = _build_cli()
    cli_paths: set[str] = set()

    def _walk(grp: object, prefix: list[str]) -> None:
        for name, cmd in getattr(grp, "commands", {}).items():
            parts = [*prefix, name]
            if hasattr(cmd, "commands"):
                _walk(cmd, parts)
            else:
                cli_paths.add(" ".join(parts))

    _walk(cli, [])
    commands = set(bridge._COMMANDS)
    assert commands == cli_paths
    for legacy in ("deweather", "world-model", "normalise-ox", "screen-aq", "cluster-trajectories"):
        assert legacy not in commands


def test_mcp_start_do_all_consolidation_and_strict_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Consolidated Tools.start_do_all rejects cross-engine, tristate, and climate misuse."""
    import importlib

    from normet import agent
    from normet.agent.tools import Tools
    from normet.core import epistemic as core_epistemic
    from normet.core import research_graph as core_rg

    # Removed PR-01 forwarding shims stay deleted; canonical symbols remain re-exported.
    for removed_mod in ("normet.agent.epistemic", "normet.agent.research_graph"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(removed_mod)
    assert agent.evaluate_epistemic_audit is core_epistemic.evaluate_epistemic_audit
    assert agent.ResearchGraph is core_rg.ResearchGraph

    tools = Tools()
    for removed_method in (
        "start_deweather",
        "start_world_model",
        "start_shock_ssm",
        "start_normalise_iv",
        "start_climate_penalty",
    ):
        assert not hasattr(tools, removed_method)

    captured: dict[str, object] = {}
    monkeypatch.setattr(tools, "_source", lambda data, example: "in.csv")
    monkeypatch.setattr(tools, "path", lambda p, must_exist=True: p)
    monkeypatch.setattr(
        tools, "_start", lambda kind, argv, label: captured.update(kind=kind, argv=argv) or "ok"
    )

    # Multi-target world_model routes cleanly; non-world_model multi-target is rejected.
    tools.start_do_all(["NO2", "O3"], ["ws", "temp"], engine="world_model")
    assert captured["kind"] == "world_model"
    argv = captured["argv"]
    assert isinstance(argv, list) and "--target" in argv
    assert argv[argv.index("--target") + 1] == "NO2,O3"

    with pytest.raises(ValueError, match="multiple targets"):
        tools.start_do_all(["NO2", "O3"], ["ws"], engine="tree")
    # Audit regression: comma-separated target strings follow the same multi-target rule.
    with pytest.raises(ValueError, match="multiple targets"):
        tools.start_do_all("NO2, O3", ["ws"], engine="tree")
    tools.start_do_all("NO2, O3", ["ws", "temp"], engine="world_model")
    argv_csv = captured["argv"]
    assert isinstance(argv_csv, list) and argv_csv[argv_csv.index("--target") + 1] == "NO2,O3"

    # Audit regression: engine='chronos' forwards resample_vars into resolve_chronos_run_spec.
    import normet.foundation as nm_foundation

    seen_spec_kwargs: dict[str, object] = {}
    orig_resolve = nm_foundation.resolve_chronos_run_spec

    def _spy_resolve(**kw: object) -> object:
        seen_spec_kwargs.update(kw)
        return orig_resolve(**kw)  # type: ignore[arg-type]

    monkeypatch.setattr(nm_foundation, "resolve_chronos_run_spec", _spy_resolve)
    tools.start_do_all("NO2", ["ws", "t2m"], engine="chronos", resample_vars=["ws"])
    assert seen_spec_kwargs["variables_resample"] == ["ws"]
    argv_ch = captured["argv"]
    assert isinstance(argv_ch, list) and argv_ch[argv_ch.index("--resample-vars") + 1] == "ws"
    monkeypatch.setattr(nm_foundation, "resolve_chronos_run_spec", orig_resolve)

    # Audit regression: shifting/dual_penalty reject non-MC integration & quadrature/block flags.
    for clim, extra_clim in (
        ("shifting", {}),
        ("dual_penalty", {"static_start": "2020-01-01", "static_end": "2021-01-01"}),
    ):
        with pytest.raises(ValueError, match="integration"):
            tools.start_do_all(
                "NO2", ["ws"], engine="tree", climate=clim, integration="exact", **extra_clim
            )
        with pytest.raises(ValueError, match="control_variates"):
            tools.start_do_all(
                "NO2", ["ws"], engine="tree", climate=clim, control_variates=True, **extra_clim
            )

    # Tristate flags (allow_gaps=False on tree, paired=False on iv) must NOT be silently ignored.
    with pytest.raises(ValueError, match="allow_gaps"):
        tools.start_do_all("NO2", ["ws"], engine="tree", allow_gaps=False)
    with pytest.raises(ValueError, match="paired"):
        tools.start_do_all("PM25", None, engine="iv", paired=False)

    # Cross-engine and climate guards match CLI parity.
    misuse_calls: list[tuple[dict[str, object], str]] = [
        ({"target": "NO2", "covariates": ["ws"], "engine": "tree", "met_head": "gam"}, "met_head"),
        (
            {"target": "NO2", "covariates": ["ws"], "engine": "tree", "chronos_mode": "icn"},
            "chronos_mode",
        ),
        ({"target": "NO2", "covariates": ["ws"], "engine": "tree", "cv_folds": 3}, "cv_folds"),
        (
            {"target": "NO2", "covariates": ["ws"], "engine": "tree", "static_start": "2023-01-01"},
            "static_start",
        ),
        (
            {"target": "NO2", "covariates": ["ws"], "engine": "tree", "shifting_years": 5},
            "shifting_years",
        ),
        (
            {"target": "NO2", "covariates": ["ws"], "engine": "tree", "climate": "static"},
            "resample_data or both",
        ),
        (
            {
                "target": "NO2",
                "covariates": ["ws"],
                "engine": "tree",
                "climate": "static",
                "static_start": "2023-01-01",
            },
            "both static_start and static_end",
        ),
        (
            {"target": "NO2", "covariates": ["ws"], "engine": "world_model", "tree_backend": "lgb"},
            "tree_backend",
        ),
        (
            {"target": "NO2", "covariates": ["ws"], "engine": "world_model", "log_transform": True},
            "log_transform",
        ),
        (
            {"target": "NO2", "covariates": ["ws"], "engine": "shock_ssm", "n_samples": 50},
            "n_samples",
        ),
        (
            {"target": "NO2", "covariates": ["ws"], "engine": "shock_ssm", "climate": "static"},
            "climate",
        ),
        (
            {"target": "NO2", "covariates": ["ws"], "engine": "chronos", "integration": "fast"},
            "integration",
        ),
        (
            {"target": "NO2", "covariates": ["ws"], "engine": "chronos", "split_method": "ts"},
            "split_method",
        ),
        (
            {
                "target": "NO2",
                "covariates": ["ws"],
                "engine": "chronos",
                "climate": "static",
                "static_start": "2023-01-01",
                "static_end": "2023-01-10",
            },
            "resample_data",
        ),
        (
            {"target": "PM25", "covariates": ["blh"], "engine": "iv"},
            "covariates",
        ),
        (
            {"target": "PM25", "covariates": None, "engine": "iv", "seed": 7},
            "seed",
        ),
        (
            {"target": "NO2", "covariates": ["ws"], "engine": "dml", "climate": "shifting"},
            "requires engine='tree'",
        ),
    ]
    for kwargs, needle in misuse_calls:
        with pytest.raises(ValueError, match=needle):
            tools.start_do_all(**kwargs)  # type: ignore[arg-type]


def test_tier3_boundaries_l5_removed_eval_split_and_headless_assistant() -> None:
    """Lock Tier-3 boundaries: L5+autopilot removed, forecast_replay in eval, headless assistant_cli."""
    import importlib
    import subprocess
    import sys
    import textwrap

    for removed_mod in (
        "normet.agent.orchestrator",
        "normet.agent.memory",
        "normet.agent.monitor",
        "normet.pipeline.autopilot",
        "normet.foundation.forecast_replay",
        "normet.gui.assistant_cli",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(removed_mod)

    # Forecast replay & vintage primitives live cleanly under normet.eval (L2).
    assert nm.evaluate_aggregate_forecast is nm.eval.evaluate_aggregate_forecast
    assert nm.eval.VintageForecastTable is nm.foundation.VintageForecastTable
    assert not hasattr(nm.foundation, "evaluate_aggregate_forecast")

    # Headless assistant_cli and reporting.commandlog import with zero PySide6 or normet.gui.
    script = textwrap.dedent("""
        import sys

        class Blocker:
            def find_module(self, name, path=None):
                if name.split(".")[0] == "PySide6" or name == "normet.gui" or name.startswith("normet.gui."):
                    raise ImportError(f"blocked: {name}")

        sys.meta_path.insert(0, Blocker())
        from normet.agent import assistant_cli
        from normet.reporting import commandlog
        assert assistant_cli.AGENTS and commandlog.SESSION_VERSION == 1
    """)
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr

    # native-mac/bridge/normet_assistant.py has zero normet.gui or PySide6 references.
    assist_src = (
        Path(__file__).resolve().parents[1] / "native-mac" / "bridge" / "normet_assistant.py"
    ).read_text(encoding="utf-8")
    assert "normet.gui" not in assist_src
    assert "PySide6" not in assist_src
