"""Every Chronos entry point runs a specification in the same way."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.core.exceptions import ConfigError
from normet.foundation import ChronosEstimator, ChronosRunner, resolve_chronos_run_spec

LEVELS = (0.1, 0.5, 0.9)
MET = ["ws", "temp"]


class _WeatherPipe:
    """Predicts the recent median plus the future weather."""

    quantiles = LEVELS

    def predict(self, inputs, prediction_length, **kwargs):
        out = []
        for item in inputs:
            med = np.full(prediction_length, float(np.nanmedian(np.asarray(item["target"]))))
            for name in MET:
                future = item.get("future_covariates", {}).get(name)
                if future is not None:
                    med = med + np.nan_to_num(np.asarray(future, dtype=float))
            out.append(np.stack([med - 1.0, med, med + 1.0])[None, ...])
        return out


def _estimator() -> ChronosEstimator:
    est = ChronosEstimator(context_length=48, prediction_length=12, device="cpu")
    est._pipeline = _WeatherPipe()
    est._quantiles = np.asarray(LEVELS, dtype=float)
    return est


def _record(seed: int = 0, n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ws, temp = rng.gamma(2.0, 1.5, n), rng.normal(10.0, 3.0, n)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="h"),
            "value": 20.0 + ws + 0.5 * temp + rng.normal(0.0, 0.5, n),
            "ws": ws,
            "temp": temp,
        }
    )
    df.loc[100:103, "ws"] = np.nan
    return df


def _sites() -> pd.DataFrame:
    return pd.concat([_record(i).assign(site=name) for i, name in enumerate("AB")])


def _options(mode: str) -> dict[str, Any]:
    config: dict[str, Any] = {"estimator": _estimator()}
    if mode == "icn":
        config.update(block_h=12, stride=12, cross_learning=False)
    return {
        "backend": "chronos",
        "chronos_mode": mode,
        "covariates": MET,
        "n_samples": 3,
        "model_config": config,
    }


@pytest.mark.parametrize("mode", ["deweather", "icn"])
def test_multisite_prepares_each_site_as_do_all_does(mode: str) -> None:
    results = {}
    for impute, max_gap in (("none", None), ("time_interp", None), ("time_interp", 1)):
        options = {**_options(mode), "impute": impute, "max_gap": max_gap}
        single, _, _ = nm.do_all(_record(0), "value", **options)
        multi = nm.do_all_multisite(_sites(), "site", "value", on_error="raise", **options)
        site = multi[multi["site"] == "A"].drop(columns="site").set_index("date")
        pd.testing.assert_frame_equal(site, single, check_freq=False)
        results[impute, max_gap] = single
    # Filling the gap has to matter here, or the comparison above would show nothing.
    assert not results["none", None].equals(results["time_interp", None])


def test_multisite_refuses_dml_as_do_all_does() -> None:
    options = {**_options("icn"), "normalise_method": "dml"}
    with pytest.raises(ConfigError):
        nm.do_all(_record(), "value", **options)
    with pytest.raises(ConfigError):
        nm.do_all_multisite(_sites(), "site", "value", **options)


def test_multisite_names_an_unknown_option_as_do_all_does() -> None:
    options = {**_options("icn"), "imputee": "none"}
    with pytest.raises(ConfigError, match="imputee"):
        nm.do_all(_record(), "value", **options)
    with pytest.raises(ConfigError, match="imputee"):
        nm.do_all_multisite(_sites(), "site", "value", **options)


def _decompose_options(**config: Any) -> dict[str, Any]:
    return {
        "method": "meteorology",
        "target": "value",
        "covariates": MET,
        "backend": "chronos",
        "n_samples": 2,
        "model_config": {"method": "icn", "block_h": 12, "stride": 12, **config},
    }


def test_decomposition_refuses_debias() -> None:
    options = _decompose_options(debias=True)
    with pytest.raises(ConfigError, match="debias"):
        nm.decompose(df=_record(), model=_estimator(), **options)
    with pytest.raises(ConfigError, match="debias"):
        nm.decompose_multisite(_sites(), "site", model=_estimator(), **options)


@pytest.mark.parametrize(
    "extra", [{}, {"surprise_tau": 0.1}, {"direction": "forward"}, {"task_mode": "origin_forecast"}]
)
def test_decompose_multisite_takes_the_icn_options(
    extra: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    loads: list[int] = []

    def load(self: ChronosEstimator) -> Any:
        if self._pipeline is None:
            loads.append(1)
            self._pipeline, self._quantiles = _WeatherPipe(), np.asarray(LEVELS, dtype=float)
        return self._pipeline

    monkeypatch.setattr(ChronosEstimator, "_load_pipeline", load)
    options = _decompose_options(context_length=48, prediction_length=12, device="cpu", **extra)
    multi = nm.decompose_multisite(_sites(), "site", on_error="raise", **options)
    assert len(loads) == 1
    single = nm.decompose(df=_record(1), **options)
    site = multi[multi["site"] == "B"].drop(columns="site").set_index("date")
    pd.testing.assert_frame_equal(site, single, check_freq=False)


@pytest.mark.parametrize("mode", ["deweather", "icn"])
def test_decomposition_splits_the_weather_between_its_variables(mode: str) -> None:
    """The base of the attribution resamples no variable; it must not fall back to all of them."""
    options = _decompose_options()
    if mode == "deweather":
        options["model_config"] = {"method": "deweather"}
    record = _record().assign(ws=lambda d: d["ws"].interpolate())
    out = nm.decompose(df=record, model=_estimator(), **options).dropna()
    assert len(out) > 100
    for name in MET:  # the stub adds each variable to its prediction
        assert np.corrcoef(out[name], record.set_index("date").loc[out.index, name])[0, 1] > 0.8


@pytest.mark.parametrize(("estimate", "column"), [("level", "normalised"), ("paired", "paired")])
def test_decomposition_attributes_the_estimate_it_is_asked_for(estimate: str, column: str) -> None:
    options = _decompose_options(estimate=estimate)
    record = _record().assign(ws=lambda d: d["ws"].interpolate())
    parts = nm.decompose(df=record, model=_estimator(), **options)
    whole, _, _ = nm.do_all(
        record,
        "value",
        backend="chronos",
        covariates=MET,
        n_samples=2,
        model_config={"estimator": _estimator(), "method": "icn", "block_h": 12, "stride": 12},
    )
    np.testing.assert_allclose(parts["emi_total"], whole[column], rtol=1e-9)
    assert not np.allclose(whole["normalised"], whole["paired"], equal_nan=True)


def test_estimate_is_an_option_of_the_decomposition_only() -> None:
    options = _options("icn")
    options["model_config"]["estimate"] = "paired"
    with pytest.raises(ConfigError, match="`paired`"):
        nm.do_all(_record(), "value", **options)
    with pytest.raises(ConfigError, match="`paired`"):
        nm.do_all_multisite(_sites(), "site", "value", **options)
    with pytest.raises(ConfigError, match="'level' or 'paired'"):
        nm.decompose(df=_record(), model=_estimator(), **_decompose_options(estimate="both"))


def test_a_weather_pool_keeps_its_gaps() -> None:
    """Two seasons must not become neighbours: a block of weather would run across the join."""
    pool = _record(3)
    winter, summer = (
        pool.iloc[:96],
        pool.iloc[96:192].assign(date=lambda d: d["date"] + pd.Timedelta(days=30)),
    )
    frame = pd.concat([winter, summer], ignore_index=True)
    spec, runtime = resolve_chronos_run_spec(
        method="icn", covariates=MET, resample_df=frame, estimator=_estimator()
    )
    opened = ChronosRunner.open(spec, runtime).pool
    assert opened is not None
    index = opened.df.index
    assert (index[1:] - index[:-1] == pd.Timedelta(hours=1)).all()
    assert opened.df["temp"].notna().sum() == len(frame)


def test_the_command_line_runs_icn_as_do_all_does(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("click")
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    def load(self: ChronosEstimator) -> Any:
        self._pipeline, self._quantiles = _WeatherPipe(), np.asarray(LEVELS, dtype=float)
        return self._pipeline

    monkeypatch.setattr(ChronosEstimator, "_load_pipeline", load)
    pool = pd.concat(
        [_record(3).iloc[:90], _record(4).assign(date=lambda d: d["date"] + pd.Timedelta(days=40))]
    )
    record = _record().assign(ws=lambda d: d["ws"].interpolate())
    record.to_csv(tmp_path / "in.csv", index=False)
    pool.dropna().to_csv(tmp_path / "pool.csv", index=False)
    args = [
        "do-all", str(tmp_path / "in.csv"), "--engine", "chronos",
        "--target", "value", "--covariates", "ws,temp",
        "--chronos-mode", "icn", "--context-length", "48", "--prediction-length", "12",
        "--n-samples", "3", "--seed", "5", "--device", "cpu",
        "--resample-data", str(tmp_path / "pool.csv"), "--out", str(tmp_path / "out.csv"),
    ]  # fmt: skip
    done = CliRunner().invoke(_build_cli(), args, catch_exceptions=False)
    assert done.exit_code == 0, done.output
    written = pd.read_csv(tmp_path / "out.csv")

    single, _, _ = nm.do_all(
        pd.read_csv(tmp_path / "in.csv", parse_dates=["date"]),
        "value",
        backend="chronos",
        chronos_mode="icn",
        covariates=MET,
        n_samples=3,
        seed=5,
        resample_df=pd.read_csv(tmp_path / "pool.csv", parse_dates=["date"]),
        model_config={"context_length": 48, "prediction_length": 12, "device": "cpu"},
    )
    for column in ("normalised", "paired", "q100", "paired_q900"):
        np.testing.assert_allclose(written[column], single[column], rtol=1e-9)
