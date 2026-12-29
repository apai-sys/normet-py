"""Compatibility contracts for the command package and ICN facade."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src" / "normet"


def test_module_sizes():
    cli = ROOT / "app" / "cli"
    foundation = ROOT / "foundation"
    assert not cli.with_suffix(".py").exists()
    assert (cli / "__init__.py").is_file()
    implementations = list(foundation.glob("_icn_*.py"))
    assert implementations
    for path in [*cli.glob("*.py"), *implementations, foundation / "in_context.py"]:
        assert len(path.read_text(encoding="utf-8").splitlines()) < 950, path


def test_cli_alias_and_command_order():
    pytest.importorskip("click")
    from click.testing import CliRunner

    import normet.cli as alias
    from normet.app import cli

    assert alias is cli
    group = alias._build_cli()
    expected_top = [
        "do-all",
        "train",
        "normalise",
        "analyse",
        "audit",
        "physics",
        "scm",
        "transport",
        "chronos",
        "lab",
        "figure",
        "report",
        "info",
    ]
    assert list(group.commands) == expected_top
    expected_subgroups = {
        "analyse": [
            "decompose",
            "shapley",
            "trend",
            "trend-breaks",
            "rolling",
            "events",
            "tails",
            "pdp",
            "uncertainty",
        ],
        "audit": [
            "diagnose",
            "mediation",
            "eiv",
            "feedback",
            "screen",
            "lag",
            "cv",
            "backtest",
            "calibration",
        ],
        "physics": [
            "ox",
            "regime",
            "path",
            "tracer",
            "calibrate-met",
            "fuse-blh",
            "simex",
            "features",
            "rollout",
        ],
        "scm": [
            "run",
            "select-donors",
            "donut",
            "honest-did",
            "staggered",
            "screen",
            "prepare-panel",
        ],
        "transport": ["invert-multisite", "invert", "cluster", "footprint"],
        "chronos": ["finetune", "decompose", "impute", "pdp", "attention", "embed-sites"],
        "lab": [
            "inspect-run",
            "autopilot",
            "study",
            "monitor",
            "verify-capsule",
            "benchmark",
            "world-benchmark",
        ],
    }
    runner = CliRunner()
    for name in expected_top:
        result = runner.invoke(group, [name, "--help"], prog_name="normet")
        assert result.exit_code == 0, (name, result.exception)
        assert f"normet {name} " in result.output
    for grp_name, subs in expected_subgroups.items():
        subgrp = group.commands[grp_name]
        assert list(subgrp.commands) == subs
        for sub in subs:
            result = runner.invoke(group, [grp_name, sub, "--help"], prog_name="normet")
            assert result.exit_code == 0, (grp_name, sub, result.exception)
            assert f"normet {grp_name} {sub} " in result.output
    # Removed legacy flat commands fail cleanly.
    for removed in ("deweather", "world-model", "shock-ssm", "normalise-iv", "climate-penalty"):
        assert removed not in group.commands
        res = runner.invoke(group, [removed, "--help"], prog_name="normet")
        assert res.exit_code != 0


def test_icn_facade_exports():
    from normet import foundation
    from normet.foundation import in_context

    expected = [
        "ICLPipeline",
        "BatchICLPipeline",
        "MultivariateICLPipeline",
        "ICNDesign",
        "MetPool",
        "ICNResult",
        "ICNDrawBank",
        "ChronosICLPipeline",
        "ChronosMultivariateICLPipeline",
        "build_icn_draw_bank",
        "debias_icn_residuals",
        "decompose_icn_uncertainty",
        "icn_decompose",
        "normalise_in_context",
        "normalise_in_context_multivariate",
        "normalise_in_context_multisite",
    ]
    assert in_context.__all__ == expected
    for name in expected:
        assert getattr(foundation, name) is getattr(in_context, name)
        assert getattr(in_context, name).__module__ == in_context.__name__


def test_direct_helper_imports_still_resolve():
    from normet.app import cli
    from normet.foundation import in_context

    # The native bridge, replay checks and method tests also import private helpers.
    for name in ("_load_table", "_save_table", "_single_config", "_split_csv", "_render_figure"):
        assert callable(getattr(cli, name))
    for name in ("_aggregate", "_compute_anchor_paired", "_design_hash", "_iter_anchor_windows"):
        assert callable(getattr(in_context, name))
    assert in_context._resolve_fan_levels(None) == in_context._FAN_QUANTILES


def test_draw_bank_pickle_keeps_pre_split_class_paths():
    import pickle
    from typing import get_type_hints

    import numpy as np
    import pandas as pd

    from normet.foundation import in_context as icn

    bank = icn.ICNDrawBank(
        index=pd.date_range("2024-01-01", periods=2, freq="h"),
        observed=np.array([1.0, 2.0]),
        target="y",
        design=icn.ICNDesign(),
        forward=icn._empty_dir_result(()),
        reverse=None,
    )
    data = pickle.dumps(bank)
    assert b"normet.foundation._icn_" not in data
    restored = pickle.loads(data)
    assert type(restored.forward) is icn._DirResult
    assert get_type_hints(icn.ICNDrawBank)["design"] is icn.ICNDesign
    assert get_type_hints(icn.normalise_in_context)["return"] is icn.ICNResult


def test_uncertainty_function_does_not_redispatch_to_overrides():
    import numpy as np
    import pandas as pd

    from normet.foundation import in_context as icn

    class DelegatingBank(icn.ICNDrawBank):
        def decompose_uncertainty(self, *, direction=None):
            return icn.decompose_icn_uncertainty(self, direction=direction)

    draws = icn._empty_dir_result(())
    draws.anchor_values[0] = [2.0, 4.0]
    draws.mc_vars[0] = [4.0, 6.0]
    bank = DelegatingBank(
        index=pd.date_range("2024-01-01", periods=1, freq="h"),
        observed=np.array([3.0]),
        target="y",
        design=icn.ICNDesign(),
        forward=draws,
        reverse=None,
    )
    result = bank.decompose_uncertainty(direction="forward")
    assert result.var_total[0] == 6.0
