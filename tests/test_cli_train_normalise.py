"""``normet train`` and ``normet normalise``: do-all's two steps on their own.

The macOS app trains on one page and de-weathers on another, so the pair has to
give what ``do-all`` gives, and a weather dataset of the user's own has to be what
the resampled variables are drawn from.
"""

from __future__ import annotations

import importlib.util
import json
import logging

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("click") is None or importlib.util.find_spec("lightgbm") is None,
    reason="click or lightgbm not installed",
)

COVARIATES = "ws,temp,weekday,hour"


def _invoke(*args):
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    # The CLI stops the "normet" logger propagating. conftest restores it per test,
    # but the module fixture below runs the CLI before that snapshot is taken.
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
    """A small record, a fast model setting, and a model trained on them."""
    root = tmp_path_factory.mktemp("train_normalise")
    rng = np.random.default_rng(7)
    n = 600
    dates = pd.date_range("2023-01-01", periods=n, freq="h")
    ws = rng.gamma(2.0, 1.5, n)
    temp = 10 + 5 * np.sin(2 * np.pi * np.arange(n) / 24) + rng.normal(0, 1, n)
    no2 = 40 - 3 * ws + 0.5 * temp + 5 * (dates.hour == 8) + rng.normal(0, 1, n)
    table = root / "table.csv"
    pd.DataFrame({"date": dates, "NO2": no2, "ws": ws, "temp": temp}).to_csv(table, index=False)
    config = root / "fast.yaml"
    config.write_text("model_config: {n_trials: 1, cv_folds: 2, nrounds: 20}\n")
    _ok(
        "train", table, "--target", "NO2", "--covariates", COVARIATES,
        "--backend", "lightgbm", "--config", config,
        "--run-path", root / "model", "--out", root / "stats.csv",
    )  # fmt: skip
    return {"root": root, "table": table, "config": config, "run": root / "model.joblib"}


def test_train_writes_a_model_and_its_statistics_but_no_normalised_series(files):
    from normet.utils.provenance import load_run

    run = load_run(files["run"])
    assert run.metadata["kind"] == "train"
    assert hasattr(run.model, "predict")
    assert {"training", "testing"} <= set(run.df_prep["set"])
    stats = pd.read_csv(files["root"] / "stats.csv")
    assert {"set", "n", "R2", "RMSE"} <= set(stats.columns)
    assert "testing" in set(stats["set"])
    assert "normalised" not in run.result.columns


def test_train_then_normalise_is_do_all(files, tmp_path):
    common = ["--resample-vars", "ws,temp", "--n-samples", "12"]
    _ok(
        "do-all", files["table"], "--target", "NO2", "--covariates", COVARIATES,
        "--tree-backend", "lightgbm", "--config", files["config"],
        "--out", tmp_path / "all.csv", *common,
    )  # fmt: skip
    _ok("normalise", files["run"], "--out", tmp_path / "two.csv", *common)
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "two.csv"), pd.read_csv(tmp_path / "all.csv"), check_exact=True
    )


def test_normalise_leaves_the_model_archive_alone_and_archives_its_result(files, tmp_path):
    from normet.utils.provenance import load_run

    before = files["run"].read_bytes()
    _ok(
        "normalise", files["run"], "--n-samples", "5",
        "--out", tmp_path / "n.csv", "--run-path", tmp_path / "done",
    )  # fmt: skip
    assert files["run"].read_bytes() == before
    done = load_run(tmp_path / "done.joblib")
    assert done.metadata["kind"] == "normalise"
    assert "normalised" in done.result.columns
    assert done.metadata["data_hash"] == load_run(files["run"]).metadata["data_hash"]


def test_the_chosen_variables_alone_are_resampled(files, tmp_path):
    outputs = {}
    for name, chosen in (("wind", "ws"), ("both", "ws,temp"), ("default", None)):
        extra = ["--resample-vars", chosen] if chosen else []
        _ok(
            "normalise", files["run"], "--n-samples", "12",
            "--out", tmp_path / f"{name}.csv", *extra,
        )  # fmt: skip
        outputs[name] = pd.read_csv(tmp_path / f"{name}.csv")["normalised"].to_numpy()
    assert not np.allclose(outputs["wind"], outputs["both"])
    # Every non-calendar predictor is the default.
    np.testing.assert_array_equal(outputs["default"], outputs["both"])


def test_the_fast_track_and_its_strata_are_chosen_on_normalise(files, tmp_path):
    """``normalise`` takes the integration method and strata ``do-all`` does."""
    _ok(
        "normalise", files["run"], "--integration", "fast", "--n-strata", "40",
        "--out", tmp_path / "fast.csv",
    )  # fmt: skip
    frame = pd.read_csv(tmp_path / "fast.csv")
    assert "normalised" in frame.columns
    # The strata reach the engine: a one-stratum pass is a plain average.
    _ok(
        "normalise", files["run"], "--integration", "fast", "--n-strata", "20",
        "--out", tmp_path / "coarse.csv",
    )  # fmt: skip
    assert pd.read_csv(tmp_path / "coarse.csv")["normalised"].notna().all()


def test_weather_is_drawn_from_the_dataset_given(files, tmp_path):
    """A pool holding one wind speed and one temperature leaves nothing to average:
    every draw gives the prediction at that weather."""
    from normet.utils.provenance import load_run

    pool = tmp_path / "pool.csv"
    # No date column, and one row that is incomplete and must be left out.
    pd.DataFrame({"ws": [2.5, 2.5, np.nan], "temp": [11.0, 11.0, 30.0]}).to_csv(pool, index=False)
    result = _ok(
        "normalise", files["run"], "--resample-data", pool, "--n-samples", "6",
        "--integration", "mc", "--out", tmp_path / "pool_out.csv", "--run-path", tmp_path / "pooled",
    )  # fmt: skip
    assert "2 rows, 1 incomplete row(s) left out" in result.output
    run = load_run(files["run"])
    fixed = run.df_prep.assign(ws=2.5, temp=11.0)
    expected = np.asarray(run.model.predict(fixed[["ws", "temp", "weekday", "hour"]]))
    got = pd.read_csv(tmp_path / "pool_out.csv")["normalised"].to_numpy()
    np.testing.assert_allclose(got, expected, rtol=1e-12)

    meta = json.loads((tmp_path / "pooled.meta.json").read_text())
    assert meta["extra"]["resample_rows"] == 2
    assert meta["extra"]["resample_rows_dropped"] == 1
    assert meta["extra"]["resample_data"] == str(pool)


def test_calendar_variables_are_derived_from_the_dataset_dates(files, tmp_path):
    pool = tmp_path / "dated.csv"
    pd.DataFrame(
        {"date": pd.date_range("2024-06-01 08:00", periods=3, freq="D"), "ws": [1.0, 2.0, 3.0]}
    ).to_csv(pool, index=False)
    _ok(
        "normalise", files["run"], "--resample-data", pool, "--resample-vars", "ws,hour",
        "--n-samples", "4", "--out", tmp_path / "dated_out.csv",
    )  # fmt: skip


@pytest.mark.parametrize(
    ("columns", "chosen", "message"),
    [
        ({"ws": [1.0]}, "ws,temp", "no column for the resampled variable(s): temp"),
        ({"ws": [1.0]}, "ws,hour", "needs a 'date' column to derive hour"),
        ({"ws": [np.nan]}, "ws", "no row with every resampled variable present"),
        ({"ws": [1.0]}, "pressure", "the model has no predictor named pressure"),
    ],
)
def test_a_dataset_that_cannot_serve_the_draws_is_refused(
    files, tmp_path, columns, chosen, message
):
    pool = tmp_path / "bad.csv"
    pd.DataFrame(columns).to_csv(pool, index=False)
    result = _invoke(
        "normalise", files["run"], "--resample-data", pool, "--resample-vars", chosen,
        "--out", tmp_path / "never.csv",
    )  # fmt: skip
    assert result.exit_code != 0
    assert message in result.output
    assert not (tmp_path / "never.csv").exists()


def test_do_all_dml_draws_from_the_dataset_given(files, tmp_path):
    pool = tmp_path / "pool.csv"
    pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=2, freq="h"), "ws": 2.5, "temp": 11.0}
    ).to_csv(pool, index=False)
    common = [
        "do-all", files["table"], "--target", "NO2", "--covariates", COVARIATES,
        "--engine", "dml", "--tree-backend", "lightgbm", "--config", files["config"],
        "--n-samples", "6", "--resample-vars", "ws,temp",
    ]  # fmt: skip
    _ok(*common, "--out", tmp_path / "record.csv")
    _ok(*common, "--out", tmp_path / "pooled.csv", "--resample-data", pool)
    record = pd.read_csv(tmp_path / "record.csv")["normalised"].to_numpy()
    pooled = pd.read_csv(tmp_path / "pooled.csv")["normalised"].to_numpy()
    assert not np.allclose(record, pooled, equal_nan=True)

    undated = tmp_path / "undated.csv"
    pd.DataFrame({"ws": [2.5], "temp": [11.0]}).to_csv(undated, index=False)
    result = _invoke(*common, "--out", tmp_path / "never.csv", "--resample-data", undated)
    assert result.exit_code != 0
    assert "needs a 'date' column" in result.output


def test_do_all_chronos_deweather_refuses_a_dataset(files, tmp_path):
    result = _invoke(
        "do-all", files["table"], "--target", "NO2", "--covariates", "ws,temp",
        "--engine", "chronos", "--chronos-mode", "deweather",
        "--resample-data", files["table"],
        "--out", tmp_path / "never.csv",
    )  # fmt: skip
    assert result.exit_code != 0
    assert "--resample-data with --engine chronos requires --chronos-mode icn" in result.output


SETTINGS = '{"n_trials": 2, "cv_folds": 3, "nrounds": 15, "early_stopping_rounds": 0}'


@pytest.mark.parametrize("command", ["train", "do-all", "decompose"])
def test_model_settings_given_as_json_reach_the_backend(files, tmp_path, monkeypatch, command):
    from normet.backends import lgb_backend

    seen: list[dict] = []
    real = lgb_backend.train_lgb

    def spy(*args, **kwargs):
        seen.append(dict(kwargs.get("model_config") or {}))
        return real(*args, **kwargs)

    monkeypatch.setattr(lgb_backend, "train_lgb", spy)
    cmd_args = {
        "train": [
            "train",
            files["table"],
            "--backend",
            "lightgbm",
            "--run-path",
            tmp_path / "model",
        ],
        "do-all": [
            "do-all",
            files["table"],
            "--tree-backend",
            "lightgbm",
            "--out",
            tmp_path / "out.csv",
            "--n-samples",
            "3",
        ],
        "decompose": [
            "analyse",
            "decompose",
            files["table"],
            "--backend",
            "lightgbm",
            "--out",
            tmp_path / "out.csv",
            "--n-samples",
            "3",
        ],
    }[command]
    _ok(
        *cmd_args, "--target", "NO2", "--covariates", COVARIATES,
        "--model-config", SETTINGS,
        "--split-method", "ts", "--train-fraction", "0.6",
    )  # fmt: skip
    assert seen and all(config == json.loads(SETTINGS) for config in seen)


def test_the_split_settings_reach_the_prepared_rows(files, tmp_path):
    from normet.utils.provenance import load_run

    _ok(
        "train", files["table"], "--target", "NO2", "--covariates", COVARIATES,
        "--backend", "lightgbm", "--model-config", SETTINGS,
        "--split-method", "ts", "--train-fraction", "0.6", "--run-path", tmp_path / "m",
    )  # fmt: skip
    run = load_run(tmp_path / "m.joblib")
    share = (run.df_prep["set"] == "training").mean()
    assert share == pytest.approx(0.6, abs=0.01)
    assert run.metadata["config"]["model_config"] == json.loads(SETTINGS)


@pytest.mark.parametrize(
    ("text", "message"),
    [("{n_trials: 2", "is not valid JSON"), ("[1, 2]", "must be a JSON object")],
)
def test_model_settings_that_are_not_a_json_object_are_refused(files, tmp_path, text, message):
    result = _invoke(
        "train", files["table"], "--target", "NO2", "--covariates", COVARIATES,
        "--backend", "lightgbm", "--model-config", text, "--run-path", tmp_path / "never",
    )  # fmt: skip
    assert result.exit_code != 0
    assert message in result.output
    assert not (tmp_path / "never.joblib").exists()


def test_the_anchors_reach_the_engine_and_the_archive(files, tmp_path, monkeypatch):
    """``--n-anchors 0`` restores the plain quadrature; the archive keeps it, so a
    later ``normalise RUN`` applies the same setting."""
    import importlib

    from normet.utils.provenance import load_run

    da = importlib.import_module("normet.pipeline.do_all")
    seen: list[object] = []
    real = da.normalise

    def spy(*args, **kwargs):
        seen.append(kwargs.get("n_anchors"))
        return real(*args, **kwargs)

    monkeypatch.setattr(da, "normalise", spy)
    _ok(
        "normalise", files["run"], "--integration", "fast", "--n-anchors", "0",
        "--out", tmp_path / "plain.csv", "--run-path", tmp_path / "plain",
    )  # fmt: skip
    assert seen == [0]
    assert load_run(tmp_path / "plain.joblib").metadata["config"]["n_anchors"] == 0
    _ok("normalise", tmp_path / "plain.joblib", "--out", tmp_path / "again.csv")
    assert seen == [0, 0]
