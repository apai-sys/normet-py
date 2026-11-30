"""Architectural boundary, shared-primitive, and stability-registry tests."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

import normet
from normet.causal import _common as causal_common
from normet.core import hac as core_hac
from normet.core.stability import (
    API_GROUPS,
    MODULE_STABILITY,
    get_api_stability,
    list_apis_by_stability,
)

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "normet"
CORE_SCIENTIFIC_PACKAGES = (
    "core",
    "analysis",
    "causal",
    "world_model",
    "foundation",
    "counterfactual",
    "physics",
    "utils",
)
FORBIDDEN_SHELL_PREFIXES = ("normet.gui", "normet.app", "normet.agent")


def test_core_scientific_packages_do_not_import_ui_or_agent_shells() -> None:
    """Core scientific packages must stay decoupled from GUI, CLI/MCP app, and agent shells."""
    violations: list[str] = []
    for pkg in CORE_SCIENTIFIC_PACKAGES:
        pkg_dir = SRC_ROOT / pkg
        if not pkg_dir.exists():
            continue
        for py_file in pkg_dir.rglob("*.py"):
            if py_file.name.startswith("._"):
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith(FORBIDDEN_SHELL_PREFIXES):
                            violations.append(
                                f"{py_file.relative_to(SRC_ROOT)} imports {alias.name}"
                            )
                elif (
                    isinstance(node, ast.ImportFrom)
                    and node.module
                    and node.module.startswith(FORBIDDEN_SHELL_PREFIXES)
                ):
                    violations.append(f"{py_file.relative_to(SRC_ROOT)} imports from {node.module}")
    assert violations == [], f"Architecture boundary violations: {violations}"


def test_hac_primitives_centralised_in_core_and_reexported() -> None:
    """HAC estimators live in normet.core.hac and are re-exported by causal._common."""
    assert causal_common.newey_west_se_mean is core_hac.newey_west_se_mean
    assert causal_common.newey_west_se_slope is core_hac.newey_west_se_slope

    rng = np.random.default_rng(42)
    n = 720
    x = np.empty(n, dtype=float)
    x[0] = rng.normal()
    for t in range(1, n):
        x[t] = 0.9 * x[t - 1] + rng.normal()

    se_nw, lags_nw = core_hac.newey_west_se_mean(x, bandwidth="newey_west")
    se_an, lags_an = core_hac.newey_west_se_mean(x, bandwidth="andrews")
    assert lags_an > lags_nw
    assert se_an > se_nw


def test_stability_registry_and_api_groups_are_consistent() -> None:
    """Stable vs experimental classification is well-formed and matches top-level exports."""
    stable = list_apis_by_stability("stable")
    experimental = list_apis_by_stability("experimental")
    assert "normet.analysis.normalise" in stable
    assert "normet.foundation.in_context" in experimental
    assert "normet.world_model.jepa" in experimental
    assert get_api_stability("normet.analysis.normalise") == "stable"
    assert get_api_stability("normet.counterfactual.harmonic") == "experimental"
    assert set(stable) | set(experimental) == set(MODULE_STABILITY)

    for group_name, symbols in API_GROUPS.items():
        for sym in symbols:
            assert hasattr(normet, sym), f"Missing top-level export {sym!r} in group {group_name!r}"
