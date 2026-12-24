"""Architectural boundary, shared-primitive, and stability-registry tests."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

import normet
from normet.causal import _common as causal_common
from normet.core import hac as core_hac
from normet.core.stability import (
    API_GROUPS,
    DEPRECATED_APIS,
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


@pytest.mark.parametrize("phi", [0.9, 0.5, -0.5])
def test_andrews_bandwidth_is_the_ar1_plug_in(phi) -> None:
    # Andrews (1991, eq. 6.4) for one AR(1) series: alpha(1) = 4 rho^2 /
    # ((1 - rho)^2 (1 + rho)^2), S_T = 1.1447 (alpha(1) n)^(1/3). The (1 + rho)^2
    # was once missing, which put the bandwidth 53% too wide at rho = 0.9 and a
    # quarter of the plug-in at rho = -0.5.
    rng = np.random.default_rng(3)
    n = 4000
    u = np.empty(n)
    u[0] = rng.normal()
    for t in range(1, n):
        u[t] = phi * u[t - 1] + rng.normal()
    u -= u.mean()
    rho = float(np.dot(u[1:], u[:-1]) / np.dot(u[:-1], u[:-1]))
    alpha1 = 4 * rho**2 / ((1 - rho) ** 2 * (1 + rho) ** 2)
    expected = int(np.floor(1.1447 * (alpha1 * n) ** (1 / 3)))
    nw = core_hac._default_hac_lags(n)
    assert core_hac._andrews_bartlett_lags(u) == min(n - 2, max(nw, n // 4), max(nw, expected))
    if phi == 0.9:
        assert expected < 100  # ~1.1447 * (89.8 * 4000)^(1/3) = 81, not 124


def test_stability_registry_and_api_groups_are_consistent() -> None:
    """Stable vs experimental classification is well-formed and matches top-level exports."""
    stable = list_apis_by_stability("stable")
    experimental = list_apis_by_stability("experimental")
    assert "normet.analysis.normalise" in stable
    assert "normet.foundation.in_context" in experimental
    assert "normet.world_model.jepa" in experimental
    assert get_api_stability("normet.analysis.normalise") == "stable"
    assert get_api_stability("normet.causal.harmonic") == "stable"
    assert get_api_stability("normet.causal.latent_scm") == "experimental"
    assert get_api_stability("normet.causal.bayesian_scm") == "experimental"
    assert set(stable) | set(experimental) == set(MODULE_STABILITY)

    assert set(normet.causal.PRIMARY_BACKENDS) == {
        "ascm",
        "sdid",
        "mcnnm",
        "did",
    }
    for dep_be in ("mlscm", "scm", "abadie"):
        assert dep_be not in normet.causal.BACKENDS

    for group_name, symbols in API_GROUPS.items():
        for sym in symbols:
            assert hasattr(normet, sym), f"Missing top-level export {sym!r} in group {group_name!r}"


def _normet_imports(path: Path, tree: ast.AST) -> dict[str, tuple[str, str]]:
    """``local name -> (module, attribute)`` for every ``from normet... import`` in *tree*."""
    rel = path.relative_to(SRC_ROOT.parent).with_suffix("").parts
    package = list(rel if path.name == "__init__.py" else rel[:-1])
    if path.name == "__init__.py":
        package = package[:-1]
    out: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            base = package[: len(package) - (node.level - 1)] if node.level > 1 else package
            module = ".".join(base + ([node.module] if node.module else []))
        else:
            module = node.module or ""
        if module.startswith("normet"):
            for alias in node.names:
                out[alias.asname or alias.name] = (module, alias.name)
    return out


def test_every_call_to_a_normet_function_binds_to_its_signature() -> None:
    """A call that cannot bind fails only when it runs, often inside a broad except.

    Two such calls once shipped: ``run_scm(df, ...)`` against a keyword-only
    signature (the Qt Chronos SCM fit always failed) and
    ``register_provider(name, url, key)`` against a keyword-only ``key_env``
    (saved LLM servers silently never registered). Every statically resolvable
    call to normet's own functions (``f(...)`` and ``module.f(...)``) must bind.
    """
    import importlib
    import inspect

    problems: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = _normet_imports(path, tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            target: object = None
            if isinstance(node.func, ast.Name) and node.func.id in imported:
                module, attr = imported[node.func.id]
                try:
                    target = getattr(importlib.import_module(module), attr)
                except Exception:
                    continue
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in imported
            ):
                module, attr = imported[node.func.value.id]
                try:
                    target = getattr(
                        importlib.import_module(f"{module}.{attr}"), node.func.attr, None
                    )
                except Exception:
                    continue
            if target is None or inspect.isclass(target) or not callable(target):
                continue
            if any(isinstance(a, ast.Starred) for a in node.args):
                continue
            try:
                sig = inspect.signature(target)
            except (TypeError, ValueError):
                continue
            named = {k.arg: None for k in node.keywords if k.arg is not None}
            bind = sig.bind_partial if any(k.arg is None for k in node.keywords) else sig.bind
            try:
                bind(*[None] * len(node.args), **named)
            except TypeError as exc:
                problems.append(f"{path.relative_to(SRC_ROOT.parent)}:{node.lineno}: {exc}")
    assert not problems, "\n".join(problems)


def test_every_deprecation_warning_names_its_removal_release() -> None:
    found = 0
    for path in Path(normet.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and node.args[1:]):
                continue
            category = node.args[1]
            if isinstance(category, ast.Name) and category.id == "DeprecationWarning":
                found += 1
                assert "removed in 1.0.0" in ast.unparse(node.args[0]), f"{path}:{node.lineno}"
    assert found >= 15


def test_tier1_scientific_deprecations_emit_deprecation_warnings() -> None:
    """Tier-1 retired scientific paths emit formal DeprecationWarning pointing to first-principles replacements."""
    import pandas as pd

    assert {
        "mlscm",
        "ml_predict_dask",
        "ChronosEstimator.deweather(intervene='past_future')",
        "ICNDesign(intervene='past_future')",
        "dml_normalise(partialling='time')",
        "normet.counterfactual",
    } <= set(DEPRECATED_APIS)
    assert get_api_stability("normet.analysis.eiv") == "stable"
    assert get_api_stability("normet.analysis.mediation") == "stable"
    assert get_api_stability("normet.analysis._eiv_simex") == "experimental"
    assert get_api_stability("normet.analysis._eiv_latent_blh") == "experimental"

    # 1. dml_normalise(..., partialling="time") warns on explicit non-orthogonal request.
    dates = pd.date_range("2024-01-01", periods=96, freq="h")
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {"date": dates, "pm": 20.0 + rng.normal(size=96), "ws": rng.uniform(1, 5, 96)}
    )
    with pytest.warns(DeprecationWarning, match="partialling='time'"):
        normet.dml_normalise(
            df,
            target="pm",
            covariates=["ws"],
            partialling="time",
            n_splits=2,
            embargo=2,
            model_config={"n_trials": 1, "cv_folds": 2, "nrounds": 10},
            compute_oof_metrics=False,
        )

    # 2. ml_predict_dask warns immediately before touching Dask partitions.
    class _DummyDdf:
        def map_partitions(self, fn, meta=None):
            return self

        def to_dask_array(self, lengths=True):
            return "ok"

    pytest.importorskip("dask.dataframe")
    with pytest.warns(DeprecationWarning, match="ml_predict_dask"):
        normet.ml_predict_dask(object(), _DummyDdf())

    # 3. ICNDesign(intervene="past_future") warns on construction.
    from normet.foundation import ICNDesign

    with pytest.warns(DeprecationWarning, match="past_future"):
        ICNDesign(intervene="past_future")

    # 4. Unified normet.causal.select_donors dispatches jepa & correlation cleanly.
    panel_rows = []
    for unit, scale, offset in (("T", 1.0, 20.0), ("D1", 1.0, 19.5), ("D2", -0.8, 30.0)):
        ws_u = rng.uniform(1.0, 6.0, 96)
        val_u = offset + scale * np.sin(np.arange(96) / 6.0) - 0.5 * ws_u
        panel_rows.append(pd.DataFrame({"date": dates, "ID": unit, "pm": val_u, "ws": ws_u}))
    panel = pd.concat(panel_rows, ignore_index=True)

    corr_tbl = normet.select_donors(
        panel,
        method="correlation",
        outcome_col="pm",
        treated_unit="T",
        cutoff_date="2024-01-04",
    )
    assert list(corr_tbl["unit"]) == ["D1", "D2"]
    assert float(corr_tbl.loc[0, "similarity"]) > float(corr_tbl.loc[1, "similarity"])

    jepa_tbl = normet.select_donors(
        panel,
        method="jepa",
        outcome_col="pm",
        met_cols=["ws"],
        treated_unit="T",
        cutoff_date="2024-01-04",
    )
    assert set(jepa_tbl["unit"]) == {"D1", "D2"}
    assert jepa_tbl.loc[0, "unit"] == "D1"
