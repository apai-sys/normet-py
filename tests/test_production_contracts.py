"""Regression tests for retries, integrity, and the interfaces used by local jobs."""

from __future__ import annotations

import importlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.core.exceptions import DataError
from normet.utils import provenance as archive


def test_archive_interrupted_overwrite(tmp_path, monkeypatch):
    path = tmp_path / "fit.v2.joblib"
    nm.save_run(nm.make_run(1, kind="first"), path)
    replace = archive.os.replace

    def fail(source, dest):
        if dest == path:
            raise OSError("disk full")
        replace(source, dest)

    monkeypatch.setattr(archive.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        nm.save_run(nm.make_run(2, kind="next"), path)
    assert nm.inspect_run(path)["kind"] == "first"
    assert nm.load_run(path).result == 1
    assert not list(tmp_path.glob(".normet-*"))
    # Simulate process death between the two renames.
    side = path.with_suffix(".meta.json")
    archive._pending(side).write_bytes(side.read_bytes())
    side.write_text('{"artifact_sha256":"uncommitted"}')
    assert nm.inspect_run(path)["kind"] == "first"
    assert not archive._pending(side).exists()


@pytest.mark.parametrize("damage", ["artifact", "metadata", "missing"])
def test_damage_rejected_before_deserialising(tmp_path, monkeypatch, damage):
    path = tmp_path / "fit.joblib"
    side = path.with_suffix(".meta.json")
    nm.save_run(nm.make_run(1, kind="first", seed=17), path)
    monkeypatch.setattr(joblib, "load", lambda *_: pytest.fail("unsafe load"))
    assert nm.inspect_run(path)["integrity_verified"]
    if damage == "artifact":
        payload = path.read_bytes()
        path.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
    elif damage == "metadata":
        side.write_text(json.dumps(dict(json.loads(side.read_text()), seed=18)))
    else:
        side.unlink()
    with pytest.raises(DataError, match="integrity"):
        nm.load_run(path, require_verified=True)


def test_legacy_and_concurrent_publication(tmp_path):
    path = tmp_path / "fit.joblib"
    joblib.dump(nm.make_run(-1, kind="old"), path)
    assert not nm.inspect_run(path)["integrity_verified"]
    assert nm.load_run(path).result == -1

    def write(i):
        nm.save_run(nm.make_run(i, kind="new", seed=i), path)
        read = nm.load_run(path, require_verified=True)
        assert read.result == read.metadata["seed"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(write, range(12)))
    assert nm.inspect_run(path)["seed"] == nm.load_run(path).result


def test_partial_table_write_is_never_published(tmp_path, monkeypatch):
    from normet.app.cli import _save_table

    dest = tmp_path / "out.csv"
    dest.write_text("old")

    def interrupted(self, path, **kwargs):
        Path(path).write_text("truncated")
        raise OSError("no space")

    monkeypatch.setattr(pd.DataFrame, "to_csv", interrupted)
    with pytest.raises(OSError):
        _save_table(pd.DataFrame({"x": [1]}), dest)
    assert dest.read_text() == "old"
    assert list(tmp_path.iterdir()) == [dest]


def test_resume_and_invalidation(tmp_path, monkeypatch):
    df = pd.DataFrame({"site": ["a", "b"], "x": [1, 2]})
    calls = []

    def work(df, **kw):
        x = int(df.x.iloc[0])
        calls.append(x)
        if x == 2 and calls.count(2) == 1:
            raise RuntimeError("interrupted")
        return pd.DataFrame({"normalised": [x]}), x, None

    monkeypatch.setattr(importlib.import_module("normet.pipeline.do_all"), "do_all", work)

    def run(**kw):
        return nm.do_all_multisite(
            df,
            "site",
            "x",
            n_cores=1,
            checkpoint_dir=tmp_path,
            return_models=True,
            on_error="raise",
            **kw,
        )

    with pytest.raises(RuntimeError, match="interrupted"):
        run()
    audit = json.loads(next(tmp_path.glob("attempt-*.json")).read_text())
    assert [r["status"] for r in audit["sites"]] == ["computed", "failed"]
    assert audit["sites"][1]["error"] == "interrupted"
    out, models = run()
    audit = json.loads(Path(out.attrs["attempt_log"]).read_text())
    assert [r["status"] for r in audit["sites"]] == ["reused", "computed"]
    assert calls == [1, 2, 2] and out.attrs["reused_sites"] == ["a"]
    assert models == {"a": 1, "b": 2}
    assert out.normalised.tolist() == [1, 2]
    df.loc[1, "x"] = 3
    assert run()[0].attrs["reused_sites"] == ["a"]
    assert run(seed=12)[0].attrs["reused_sites"] == []
    pool = pd.DataFrame({"x": np.arange(2000)})
    assert run(reference_pool=pool)[0].attrs["reused_sites"] == []
    assert run(reference_pool=pool)[0].attrs["reused_sites"] == ["a", "b"]
    pool.loc[800, "x"] = -1
    assert run(reference_pool=pool)[0].attrs["reused_sites"] == []
    for path in tmp_path.glob("*.joblib"):
        path.write_bytes(b"corrupt")
    assert run()[0].attrs["reused_sites"] == []
    with pytest.raises(ValueError, match="joint Chronos"):
        run(backend="chronos")


def weather():
    rng = np.random.default_rng(2)
    n = 336
    ws = rng.gamma(2, 1.5, n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2021", periods=n, freq="h"),
            "ws": ws,
            "value": 20 + np.sin(ws) + rng.normal(size=n),
        }
    )


def test_mcp_cli_python_agree_on_world_integration(tmp_path, monkeypatch):
    pytest.importorskip("click")
    from click.testing import CliRunner

    from normet.agent.jobs import JobStore
    from normet.agent.tools import Tools
    from normet.app.cli import _build_cli

    monkeypatch.chdir(tmp_path)
    frame = weather()
    data = tmp_path / "data.csv"
    frame.to_csv(data, index=False)
    tools = Tools(store=JobStore(home=str(tmp_path / "home")), roots=[str(tmp_path)])
    monkeypatch.setattr(tools, "_start", lambda kind, argv, label: argv)
    argv = tools.start_do_all(
        "value",
        ["ws"],
        data=str(data),
        engine="world_model",
        integration="fast",
        paired=False,
        split_method="blocked",
        embargo=2,
        train_fraction=0.8,
    )
    result = CliRunner().invoke(_build_cli(), argv)
    assert result.exit_code == 0, (result.output, result.exception)
    actual = nm.load_run("run", require_verified=True).result
    expected, _, _ = nm.do_all(
        pd.read_csv(data),
        "value",
        covariates=["ws"],
        engine="world_model",
        integration="fast",
        split_method="blocked",
        embargo=2,
        train_fraction=0.8,
        paired=False,
    )
    pd.testing.assert_frame_equal(actual, expected)
    meta = nm.inspect_run("run")
    table = next(path for path in tmp_path.glob("*.csv") if path != data)
    public = nm.inspect_run(table)
    assert (
        public["integrity_verified"]
        and public["normalise_integration"] == meta["normalise_integration"]
    )
    assert "host" not in public and "user" not in public and str(tmp_path) not in str(public)
    table.write_text("truncated")
    with pytest.raises(DataError, match="integrity"):
        nm.inspect_run(table)
    assert meta["seed"] == 7654321 and meta["prepared_hash"]
    assert (
        meta["normalise_integration"]
        == expected.attrs["normalise_integration"]
        == {"route": "world_quadrature", "n_quad": 64, "paired": False}
    )


def test_qt_and_python_world_defaults():
    pytest.importorskip("PySide6")
    from normet.gui._run_analyse import normalise_headline, world_model_frame

    df = weather()
    actual = world_model_frame(df, "value", ["ws"])
    expected, _, _ = nm.do_all(df, "value", covariates=["ws"], backend="world_model")
    pd.testing.assert_frame_equal(actual, expected)
    assert "quadrature" in normalise_headline(actual, 100, 1)
    assert actual.attrs["normalise_integration"]["paired"]
    level = world_model_frame(df, "value", ["ws"], paired=False)
    pd.testing.assert_frame_equal(level, actual.drop(columns="paired"))
    paired = world_model_frame(df, "value", ["ws"], method="mc", n_samples=8, paired=True)
    assert paired.attrs["normalise_integration"] == {
        "route": "monte_carlo",
        "n_samples": 8,
        "paired": True,
    }


def test_inspection_cli_never_unpickles(tmp_path, monkeypatch):
    pytest.importorskip("click")
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    path = tmp_path / "test.joblib"
    nm.save_run(nm.make_run(None, kind="test", seed=123), path)
    monkeypatch.setattr(joblib, "load", lambda *_: pytest.fail("unexpected load"))
    result = CliRunner().invoke(_build_cli(), ["lab", "inspect-run", str(path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["integrity_verified"]
    path.write_bytes(b"broken")
    result = CliRunner().invoke(_build_cli(), ["lab", "inspect-run", str(path)])
    assert result.exit_code != 0 and "integrity" in result.output


def test_benchmark_rejects_regressions_and_incompatible_runs():
    import runpy
    from copy import deepcopy

    check = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "benchmark_normalise.py"))[
        "regressions"
    ]
    baseline = {
        "settings": {"repeats": 3},
        "cases": {"exact/512": {"route": "exact", "seconds": 1.0, "peak_mib": 100, "rmse": 0.0}},
    }
    current = deepcopy(baseline)
    assert check(current, baseline) == []
    current["cases"]["exact/512"].update(
        seconds=2.0, peak_mib=200, rmse=np.nan, route="monte_carlo"
    )
    assert len(check(current, baseline)) == 4
    current["settings"]["repeats"] = 5
    with pytest.raises(ValueError, match="Incompatible"):
        check(current, baseline)


@pytest.mark.parametrize("route", ["exact", "quadrature", "monte_carlo"])
def test_analytic_benchmark(route):
    import runpy

    pytest.importorskip("resource")
    bench = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "benchmark_normalise.py"))
    case = bench["measure"](route, 512, 1)
    assert bench["regressions"]({"cases": {route + "/512": case}}) == []
    assert case["max_abs"] >= case["p99_abs"] >= 0
    assert case["max_monthly_bias"] <= case["rmse"] + 1e-12


@pytest.mark.parametrize("engine", ["crossfit", "dml"])
@pytest.mark.parametrize(
    ("options", "expected"),
    [({}, "additive"), ({"paired": False}, False), ({"paired": True}, True)],
)
def test_explicit_pairing_survives_pipeline_dispatch(monkeypatch, engine, options, expected):
    from types import SimpleNamespace

    pipeline = importlib.import_module("normet.pipeline.do_all")
    captured = {}

    def capture(df, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(normalised=df)

    monkeypatch.setattr(pipeline, engine + "_normalise", capture)
    monkeypatch.setattr(pipeline, "prepare_data", lambda df, **kw: df)
    nm.do_all(
        weather(),
        "value",
        covariates=["ws"],
        cross_fit=engine == "crossfit",
        normalise_method="dml" if engine == "dml" else "standard",
        **options,
    )
    assert captured["paired"] == expected
