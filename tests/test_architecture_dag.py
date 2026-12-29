"""Enforce the subpackage DAG even for imports hidden inside functions or type guards."""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src" / "normet"
LAYERS = (
    ("core",),
    ("data", "io", "utils", "backends", "model"),
    ("eval",),
    ("analysis", "world_model", "foundation", "causal"),
    ("pipeline", "viz", "reporting"),
    ("agent", "app", "gui"),
)
LEVEL = {name: i for i, layer in enumerate(LAYERS) for name in layer}
KERNELS = {"agent/assistant_kernel.py", "core/research_graph.py", "agent/research_graph.py"}


def _owners() -> dict[str, str]:
    """Resolve lazy public aliases (e.g. 'from normet import do_all') to their owners."""
    owners = {name: name for name in LEVEL}
    owners.update(cli="app", mcp_server="app", datasets="data", generate_html_report="reporting")
    tree = ast.parse((ROOT / "__init__.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id in {"_PRIMARY_MODULES", "_SECONDARY_MODULES"}
        ):
            for module, names in ast.literal_eval(node.value).items():
                for name in names:
                    owners[name] = module.lstrip(".").split(".")[0]
    return owners


def _imports(source: str, path: str) -> Iterator[tuple[int, str]]:
    """Yield fully qualified imports, including local, conditional and literal lazy loads."""
    tree = ast.parse(source, filename=path)
    package = ".".join(("normet", *Path(path).parent.parts))
    roots: set[str] = set()
    loaders = {"__import__", "import_module"}
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "normet" or (
                    alias.name.startswith("normet.") and not alias.asname
                ):
                    roots.add(alias.asname or "normet")
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            if module in {"importlib", "builtins"}:
                loaders.update(a.asname or a.name for a in node.names if a.name in loaders)
            if module in {"normet", "normet.core"}:
                for symbol in node.names:
                    yield node.lineno, f"{module}.{symbol.name}"
            else:
                yield node.lineno, module
    for node in nodes:
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in roots
        ):
            yield node.lineno, f"normet.{node.attr}"
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if (
            isinstance(fn, ast.Name)
            and fn.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in roots
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            yield node.lineno, f"normet.{node.args[1].value}"
        if (isinstance(fn, ast.Name) and fn.id in loaders) or (
            isinstance(fn, ast.Attribute) and fn.attr in loaders
        ):
            name = (
                node.args[0]
                if node.args
                else next((k.value for k in node.keywords if k.arg == "name"), None)
            )
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                anchor = (
                    node.args[1]
                    if len(node.args) > 1
                    else next((k.value for k in node.keywords if k.arg == "package"), None)
                )
                base = package
                if isinstance(anchor, ast.Constant) and isinstance(anchor.value, str):
                    base = anchor.value
                yield node.lineno, resolve_name(name.value, base)
            elif path in KERNELS:
                pytest.fail(f"{path}:{node.lineno} unverified dynamic import")


def _graph() -> tuple[dict[str, set[str]], list[str], int]:
    owners = _owners()
    graph: dict[str, set[str]] = {name: set() for name in LEVEL}
    violations = []
    paths = sorted(ROOT.rglob("*.py"))
    for file in paths:
        path = file.relative_to(ROOT).as_posix()
        source = path.split("/")[0]
        # Only the package composition root lies outside the subpackage DAG.
        # The two historical entry points belong to app.
        if "/" not in path:
            assert path in {"__init__.py", "cli.py", "mcp_server.py"}, path
            source = "app" if path != "__init__.py" else ""
        assert not source or source in LEVEL, f"Assign a layer to {source}"
        for line, module in _imports(file.read_text(encoding="utf-8"), path):
            if not module.startswith("normet.") or not source:
                continue
            symbol = module.split(".")[1]
            if symbol in {"__version__", "__file__", "__all__", "_EXPORTS"}:
                continue
            assert symbol in owners, f"{path}:{line} unclassified {module}"
            target = owners[symbol]
            if source == target:
                continue
            graph[source].add(target)
            if LEVEL[source] < LEVEL[target]:
                violations.append(
                    f"{path}:{line} {source} (L{LEVEL[source]}) -> {target} (L{LEVEL[target]})"
                )
    return graph, violations, len(paths)


def test_subpackage_dag() -> None:
    graph, violations, files = _graph()
    assert not violations, "\n".join(violations)
    # Keep the removed same-layer edges out even if their reverse also goes away.
    for lower, upper in (
        ("utils", "model"),
        ("agent", "app"),
    ):
        assert upper not in graph[lower], f"Forbidden import: {lower} -> {upper}"
    for domain in LAYERS[3]:
        assert not (peers := graph[domain].intersection(LAYERS[3])), (
            f"Forbidden L3 import: {domain} -> {peers}"
        )
    # Other same-layer dependencies are permitted only in one acyclic direction.
    order = list(TopologicalSorter(graph).static_order())
    assert len(order) == len(LEVEL)
    print(
        f"{files} files, {len(graph)} subpackages, {sum(map(len, graph.values()))} edges, 0 cycles, 0 upward imports, 0 cross-domain L3 imports"
    )
    for i, layer in enumerate(LAYERS):
        print(f"L{i}", " ".join(name for name in order if name in layer))


@pytest.mark.parametrize("path", sorted(KERNELS))
def test_stdlib_only(path: str) -> None:
    for line, module in _imports((ROOT / path).read_text(encoding="utf-8"), path):
        if path == "agent/research_graph.py" and module == "normet.core.research_graph":
            continue
        assert module.split(".")[0] in sys.stdlib_module_names, f"{path}:{line} imports {module}"


def test_claim_patterns_match_standalone_kernel() -> None:
    from normet.agent import assistant_kernel
    from normet.core import epistemic

    assert epistemic._CLAIM_METRIC_PATTERNS == assistant_kernel._CLAIM_METRIC_PATTERNS


def test_nested_import_detection() -> None:
    source = """
def hidden():
    from ... import gui
    from ...agent import tools
    import normet as nm
    from importlib import import_module as load
    if TYPE_CHECKING:
        import normet.app.cli
    load('normet.reporting.report')
    __import__('normet.pipeline')
    load('.viz', package='normet')
    getattr(nm, 'causal')
    return nm.plot_rollout()
"""
    owners = _owners()
    targets = {
        owners[m.split(".")[1]]
        for _, m in _imports(source, "core/sub/probe.py")
        if m.startswith("normet.")
    }
    assert targets == {
        "gui",
        "agent",
        "app",
        "reporting",
        "pipeline",
        "world_model",
        "viz",
        "causal",
    }
    assert list(_imports("from ..core import hac", "agent/research_graph.py")) == [
        (1, "normet.core.hac")
    ]
