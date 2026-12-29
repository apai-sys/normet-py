"""Offline batch monitoring and public surfaces."""

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from normet.agent import (
    ContinuousMonitor,
    EpisodicMemoryStore,
    JobStore,
    MonitorConfig,
    MonitorState,
    Tools,
    verify_scientific_capsule,
)
from normet.pipeline import AutopilotConfig


def batches():
    rng = np.random.default_rng(607)
    ws = rng.uniform(1.0, 8.0, 528)
    df = pd.DataFrame(
        dict(
            date=pd.date_range("2021", periods=len(ws), freq="h"),
            ws=ws,
            value=40 - 2 * ws + rng.normal(0, 0.1, len(ws)),
        )
    )
    return df.iloc[:480].copy(), df.iloc[480:].copy()


def kinds(report):
    return {a.kind for a in report.alerts}


def test_watermark_weather_control_and_state(tmp_path):
    base, batch = batches()
    batch["ws"] += 9
    batch["value"] -= 18
    monitor = ContinuousMonitor()
    report = monitor.evaluate_batch(base, batch.iloc[:36], "value", ["ws"])
    assert kinds(report) == {"met_ood_drift"}
    state = tmp_path / "sub" / "monitor.json"
    report.state.save(state)
    loaded = MonitorState.load(state)
    assert asdict(loaded) == asdict(report.state)
    resume = ContinuousMonitor(state=loaded)
    result = resume.evaluate_batch(base, batch.sample(frac=1, random_state=42), "value", ["ws"])
    assert result.new_rows_evaluated == 12
    duplicate = resume.evaluate_batch(base, batch, "value", ["ws"])
    assert duplicate.new_rows_evaluated == 0 and not duplicate.alerts
    assert len(duplicate.state.alert_history) == 2 and duplicate.state.batches_evaluated == 2
    json.dumps(duplicate.to_dict(), allow_nan=False)


def test_shock_investigation(tmp_path):
    base, batch = batches()
    batch["value"] += 9
    config = MonitorConfig(
        auto_investigate=True,
        output_dir=tmp_path,
        autopilot_config=AutopilotConfig(
            backend="world_model",
            model_config={"met_head": "linear", "met_interactions": False},
            allow_dml_challenger=False,
            normalise_config={"n_samples": 10},
            n_cores=1,
        ),
    )
    monitor = ContinuousMonitor(config)
    report = monitor.evaluate_batch(base, batch, "value", ["ws"])
    assert "emission_anomaly" in kinds(report)
    assert report.triggered_investigation and verify_scientific_capsule(report.capsule_path).ok
    assert not monitor.evaluate_batch(base, batch, "value", ["ws"]).triggered_investigation


def test_finite_model_residuals_and_cross_batch_streak():
    class Model:
        def predict(self, frame):
            assert np.isfinite(frame.ws).all()
            return 40 - 2 * frame.ws

    base, batch = batches()
    base.iloc[0, 1] = np.nan
    batch["value"] += 7
    monitor = ContinuousMonitor()
    first = monitor.evaluate_batch(base, batch.iloc[:2], "value", ["ws"], model=Model())
    assert kinds(first) == {"model_error_drift"} and first.drift_metrics["rmse_ratio"] > 1.35
    second = monitor.evaluate_batch(base, batch.iloc[:3], "value", ["ws"], model=Model())
    assert "emission_anomaly" in kinds(second)


def test_cli_and_tools(tmp_path, monkeypatch):
    pytest.importorskip("click")
    from click.testing import CliRunner

    from normet.app import mcp_server as m
    from normet.app.cli import _build_cli

    root = tmp_path / "safe"
    root.mkdir()
    base, batch = batches()
    a, b = str(root / "baseline.csv"), str(root / "new.csv")
    base.to_csv(a, index=False)
    batch.to_csv(b, index=False)
    db = str(root / "episodes.sqlite")
    runner = CliRunner()
    cli = _build_cli()
    result = runner.invoke(
        cli,
        [
            "lab",
            "study",
            a,
            "--question",
            "Scenario",
            "--target",
            "value",
            "--met-cols",
            "ws",
            "--met-shifts",
            '{"ws":99}',
            "--backend",
            "world_model",
            "--model-config",
            '{"met_head":"linear","met_interactions":false}',
            "--memory-db",
            db,
            "--out",
            str(root),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "REFUSED" in result.output and verify_scientific_capsule(root / "capsule.zip").ok
    command = [
        "lab",
        "monitor",
        a,
        b,
        "--target",
        "value",
        "--met-cols",
        "ws",
        "--state",
        str(root / "state.json"),
    ]
    for count in (len(batch), 0):
        run = runner.invoke(cli, command)
        assert run.exit_code == 0, run.output
        assert json.loads(run.output)["new_rows_evaluated"] == count
    monkeypatch.setenv("NORMET_MCP_ROOTS", str(root))
    tools = Tools(JobStore(str(root / "jobs")))
    monkeypatch.setattr(tools, "_start", lambda kind, argv, label: argv)
    assert tools.start_lab_study(a, "Trend")[:3] == ["lab", "study", a]
    assert json.loads(tools.memory_priors(a, db, "value", ["ws"]))[0]["advisory_only"]
    assert json.loads(tools.monitor_check(a, b, "value", ["ws"]))["new_rows_evaluated"] == len(
        batch
    )
    outside = str(tmp_path / "outside")
    (root / "link").symlink_to(tmp_path)
    for call in [
        lambda: tools.start_lab_study(outside, "Trend"),
        lambda: tools.start_lab_study(a, "Trend", memory_db=outside),
        lambda: tools.start_lab_study(a, "Trend", output_dir=str(root / "link" / "out")),
        lambda: tools.memory_priors(a, outside, "value", ["ws"]),
        lambda: tools.memory_priors(outside, db, "value", ["ws"]),
        lambda: tools.monitor_check(a, outside, "value", ["ws"]),
        lambda: tools.monitor_check(outside, b, "value", ["ws"]),
        lambda: tools.monitor_check(a, b, "value", ["ws"], state_path=outside),
        lambda: tools.monitor_check(a, b, "value", ["ws"], output_dir=outside),
    ]:
        with pytest.raises(PermissionError):
            call()
    assert len(m.CORE_TOOLS) == 14 and len(m._MCP_METHODS) + 1 == 46
    assert {"start_lab_study", "memory_priors", "monitor_check"} <= dict(m._MCP_METHODS).keys()
    bad_json = runner.invoke(
        cli,
        [
            "lab",
            "study",
            a,
            "--question",
            "Scenario",
            "--met-shifts",
            "{invalid",
            "--out",
            str(root),
        ],
    )
    assert bad_json.exit_code != 0 and bad_json.exception is not None
    assert "Traceback" not in bad_json.output


def test_monitor_handles_naive_watermark_and_nan_column_support():
    class Model:
        def predict(self, frame):
            return 40 - 2 * frame.ws

    base, batch = batches()
    state = MonitorState(last_processed_utc=base["date"].iloc[-1].strftime("%Y-%m-%dT%H:%M:%S"))
    report = ContinuousMonitor(state=state).evaluate_batch(base, batch, "value", ["ws"])
    assert report.new_rows_evaluated == len(batch)
    base["blh"] = np.linspace(200.0, 900.0, len(base))
    batch_nan = batch.assign(blh=np.nan)
    report_nan = ContinuousMonitor().evaluate_batch(
        base, batch_nan, "value", ["ws", "blh"], model=Model(), covariates=["ws"]
    )
    assert "met_ood_drift" in kinds(report_nan)
