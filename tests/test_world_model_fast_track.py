"""The world model as a backend of the ordinary workflow.

``train``, ``normalise``, ``do-all``, ``decompose``, ``rolling`` and ``pdp`` take
``world_model`` beside the tree backends. It fits in milliseconds and integrates
the weather deterministically, and it resamples its meteorology whole, so a
selection that holds part of it back is refused.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from normet.analysis.normalise import normalise
from normet.analysis.rolling import rolling
from normet.core.exceptions import ConfigError
from normet.pipeline.do_all import do_all
from normet.world_model import fit_world_model

needs_click = pytest.mark.skipif(
    importlib.util.find_spec("click") is None, reason="click not installed"
)

COVARIATES = ["ws", "temp", "date_unix", "hour"]


def _record(n: int = 960) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    dates = pd.date_range("2023-01-01", periods=n, freq="h")
    ws = rng.gamma(2.0, 1.5, n)
    temp = 10 + 5 * np.sin(2 * np.pi * np.arange(n) / 24) + rng.normal(0, 1, n)
    no2 = np.exp(3.4 - 0.12 * ws + 0.02 * temp + rng.normal(0, 0.08, n))
    return pd.DataFrame({"date": dates, "NO2": no2, "ws": ws, "temp": temp})


@pytest.fixture(scope="module")
def fitted():
    df = _record()
    return df, fit_world_model(df, ["NO2"], ["ws", "temp"])


def test_normalise_takes_the_whole_selection_or_none(fitted):
    df, model = fitted
    whole = normalise(df, model, variables_resample=["temp", "ws"])
    pd.testing.assert_frame_equal(whole, normalise(df, model))


@pytest.mark.parametrize("chosen", [["ws"], ["ws", "temp", "hour"], []])
def test_normalise_refuses_a_partial_selection(fitted, chosen):
    df, model = fitted
    with pytest.raises(ConfigError, match="together"):
        normalise(df, model, variables_resample=chosen)


@pytest.mark.parametrize(
    ("chosen", "match"), [(["ws"], "cannot be held"), (["ws", "temp", "hour"], "does not hold")]
)
def test_do_all_refuses_a_selection_it_would_have_dropped(chosen, match):
    with pytest.raises(ConfigError, match=match):
        do_all(
            _record(), target="NO2", covariates=COVARIATES, backend="world_model",
            variables_resample=chosen,
        )  # fmt: skip


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"model_config": {"n_trials": 3}}, "no world-model setting"),
        ({"normalise_method": "dml"}, "world_model"),
    ],
)
def test_do_all_refuses_tree_settings(settings, match):
    with pytest.raises(ConfigError, match=match):
        do_all(_record(), target="NO2", covariates=COVARIATES, backend="world_model", **settings)


def test_a_pool_needs_no_timestamps(fitted):
    df, model = fitted
    dated = normalise(df, model, resample_df=df.iloc[:300])
    bare = normalise(df, model, resample_df=df.iloc[:300].drop(columns="date"))
    pd.testing.assert_frame_equal(dated, bare)
    assert not np.allclose(dated["normalised"], normalise(df, model)["normalised"])


def test_do_all_draws_from_the_dataset_it_is_given():
    df = _record()
    own, _, _ = do_all(df, target="NO2", covariates=COVARIATES, backend="world_model")
    pooled, _, _ = do_all(
        df, target="NO2", covariates=COVARIATES, backend="world_model",
        resample_df=df[df["ws"] > df["ws"].median()],
    )  # fmt: skip
    # Windier weather only: every normalised value falls.
    assert (pooled["normalised"] < own["normalised"]).all()


def test_rolling_reads_dates_held_as_text(fitted):
    df, _ = fitted
    kwargs = {
        "target": "NO2", "covariates": COVARIATES, "backend": "world_model", "window_days": 14,
    }  # fmt: skip
    text = rolling(df.assign(date=df["date"].astype(str)), **kwargs)
    pd.testing.assert_frame_equal(text, rolling(df, **kwargs))


def test_rolling_refuses_a_partial_selection_and_reads_a_model_named_for_its_target(fitted):
    df, model = fitted
    with pytest.raises(ConfigError, match="together"):
        rolling(df, model, target="NO2", variables_resample=["ws"], window_days=14)
    out = rolling(df, model, target="NO2", window_days=14)
    assert out.filter(like="window_").notna().any().all()


# ---------- the command line ----------


def _invoke(*args):
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    logger = logging.getLogger("normet")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    try:
        return CliRunner().invoke(_build_cli(), [str(a) for a in args])
    finally:
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate


def _ok(*args):
    result = _invoke(*args)
    assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
    return result


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("world_model_cli")
    table = root / "table.csv"
    _record().to_csv(table, index=False)
    common = ["--target", "NO2", "--covariates", ",".join(COVARIATES), "--backend", "world_model"]
    _ok("train", table, *common, "--run-path", root / "model", "--out", root / "stats.csv")
    _ok(
        "do-all", table, "--target", "NO2", "--covariates", ",".join(COVARIATES),
        "--engine", "world_model", "--run-path", root / "all", "--out", root / "all.csv",
    )  # fmt: skip
    return {"root": root, "table": table, "common": common, "run": root / "model.joblib"}


@needs_click
def test_train_scores_a_fit_that_did_not_see_the_testing_rows(files):
    from normet.utils.provenance import load_run

    run = load_run(files["run"])
    assert list(run.df_prep.columns) == ["date", "value", "ws", "temp", "set"]
    assert run.model.fit_metadata_["n_train"] == len(run.df_prep)
    stats = pd.read_csv(files["root"] / "stats.csv").set_index("set")
    assert stats.loc["testing", "n"] == (run.df_prep["set"] == "testing").sum()

    rows = run.df_prep
    held_out = fit_world_model(rows[rows["set"] == "training"], ["value"], ["ws", "temp"])
    test = rows[rows["set"] == "testing"]
    error = held_out._factual(test)[:, 0] - test["value"].to_numpy()
    assert stats.loc["testing", "RMSE"] == pytest.approx(float(np.sqrt(np.mean(error**2))))


@needs_click
@pytest.mark.parametrize("run", ["model.joblib", "all.joblib"])
def test_train_then_normalise_is_do_all(files, tmp_path, run):
    _ok("normalise", files["root"] / run, "--out", tmp_path / "norm.csv")
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "norm.csv"),
        pd.read_csv(files["root"] / "all.csv"),
        check_exact=True,
    )


@needs_click
def test_the_number_of_draws_matters_only_to_monte_carlo(files, tmp_path):
    def series(name, *extra):
        _ok("normalise", files["run"], "--out", tmp_path / name, *extra)
        return pd.read_csv(tmp_path / name)["normalised"]

    pd.testing.assert_series_equal(series("a.csv"), series("b.csv", "--n-samples", "7"))
    few = series("c.csv", "--integration", "mc", "--n-samples", "7")
    assert not np.allclose(few, series("d.csv", "--integration", "mc", "--n-samples", "30"))


@needs_click
def test_the_command_line_refuses_what_the_model_cannot_do(files, tmp_path):
    held = _invoke("normalise", files["run"], "--out", tmp_path / "x.csv", "--resample-vars", "ws")
    assert held.exit_code == 2 and "temp cannot be held" in held.output
    spread = _invoke("analyse", "uncertainty", files["run"], "--out", tmp_path / "u.csv")
    assert spread.exit_code == 2 and "world model" in spread.output
    assert not (tmp_path / "u.csv").exists()


@needs_click
def test_the_other_steps_run_on_a_world_model(files, tmp_path):
    for method in ("emission", "meteorology"):
        _ok(
            "analyse", "decompose", files["table"], *files["common"], "--method", method,
            "--out", tmp_path / f"{method}.csv",
        )  # fmt: skip
    assert "emi_total" in pd.read_csv(tmp_path / "emission.csv").columns
    assert "met_total" in pd.read_csv(tmp_path / "meteorology.csv").columns
    _ok(
        "analyse", "rolling", files["table"], *files["common"], "--window-days", "14",
        "--out", tmp_path / "rolling.csv",
    )  # fmt: skip
    _ok("analyse", "pdp", files["run"], "--out", tmp_path / "pdp.csv")
    assert set(pd.read_csv(tmp_path / "pdp.csv")["variable"]) == {"ws", "temp"}


@needs_click
@pytest.mark.parametrize("run", ["model.joblib", "all.joblib"])
def test_the_app_bridge_reads_either_archive(files, run):
    path = Path(__file__).resolve().parents[1] / "native-mac" / "bridge" / "normet_bridge.py"
    spec = importlib.util.spec_from_file_location("normet_bridge", path)
    assert spec and spec.loader
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)

    def ask(method):
        params = {"run": str(files["root"] / run), "window_days": 14}
        return bridge.handle({"id": 1, "method": method, "params": params})

    rolled = ask("rolling")
    assert rolled["ok"], rolled
    assert ask("pdp")["ok"]
    refused = ask("uncertainty")
    assert not refused["ok"] and "tree models" in str(refused)
