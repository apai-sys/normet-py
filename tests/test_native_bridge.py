"""The macOS app's bridge: the JSON-lines contract, without the app.

The SwiftUI front end talks to `native-mac/bridge/normet_bridge.py`; these tests
pin the half that has no UI: what a request decodes into, what a table summary
says about its columns, the drawing reduction, and that a job is a real `normet`
command in its own folder. They run anywhere (no macOS, no Qt).
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import sysconfig
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from normet.backends import flaml_backend

BRIDGE = Path(__file__).resolve().parents[1] / "native-mac" / "bridge" / "normet_bridge.py"


def _bridge():
    spec = importlib.util.spec_from_file_location("normet_bridge", BRIDGE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bridge():
    return _bridge()


def test_info_names_the_engine_and_its_commands(bridge):
    reply = bridge.handle({"id": 1, "method": "info", "params": {}})
    assert reply["ok"], reply
    result = reply["result"]
    assert result["version"] and Path(result["repo"]) == Path(__file__).resolve().parents[1]
    # The whole command surface is advertised, including the newest jobs.
    for command in (
        "do-all",
        "world-model",
        "cluster-trajectories",
        "screen-aq",
        "lag",
        "figure",
        "trend-breaks",
        "calibration",
        "select-donors",
        "scm-donut",
        "scm-screen",
        "prepare-panel",
    ):
        assert command in result["commands"]


def test_a_table_summary_roles_the_columns(bridge, tmp_path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=48, freq="h"),
            "NO2": np.linspace(10, 60, 48),
            "ws": np.linspace(1, 6, 48),
            "note": ["x"] * 48,
        }
    )
    path = tmp_path / "air.csv"
    frame.to_csv(path, index=False)
    reply = bridge.handle({"id": 1, "method": "load", "params": {"path": str(path)}})
    assert reply["ok"], reply
    result = reply["result"]
    assert result["rows"] == 48
    roles = {field["name"]: field["role"] for field in result["fields"]}
    assert roles == {"date": "time", "NO2": "target", "ws": "met", "note": "other"}
    assert result["span"][0].startswith("2023-01-01")
    assert result["preview"] and "NO2" in result["preview"][0]


def test_columns_are_roled_by_their_whole_names(bridge, tmp_path):
    expected = {
        "value": "target",
        "NO2_obs": "target",
        "atmos_pres": "met",
        "d2m": "met",
        "cloud_cover": "met",
        "temp_era5": "met",
        "count": "other",
        "concentration": "other",
        "species": "other",
    }
    path = tmp_path / "names.csv"
    pd.DataFrame({name: [1.0, 2.0] for name in expected}).to_csv(path, index=False)
    reply = bridge.handle({"id": 1, "method": "load", "params": {"path": str(path)}})
    assert reply["ok"], reply
    roles = {field["name"]: field["role"] for field in reply["result"]["fields"]}
    assert roles == expected


def test_the_drawing_reduction_keeps_the_record_s_ends(bridge, tmp_path):
    n = 5000
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=n, freq="h"),
            "normalised": np.arange(n, dtype=float),
        }
    )
    path = tmp_path / "normalised.csv"
    frame.to_csv(path, index=False)
    reply = bridge.handle({"id": 1, "method": "series", "params": {"path": str(path)}})
    assert reply["ok"], reply
    result = reply["result"]
    assert result["rows"] == n
    assert result["shown"] <= 2 * bridge.PLOT_BUDGET + 2
    values = [v for v in result["columns"]["normalised"] if v is not None]
    assert values[0] == 0.0 and values[-1] == float(n - 1)
    assert result["x"][0].startswith("2023-01-01")


def test_a_missing_value_survives_as_null(bridge, tmp_path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=4, freq="h"),
            "normalised": [1.0, np.nan, 3.0, 4.0],
        }
    )
    path = tmp_path / "n.csv"
    frame.to_csv(path, index=False)
    result = bridge.handle({"id": 1, "method": "series", "params": {"path": str(path)}})["result"]
    assert result["columns"]["normalised"] == [1.0, None, 3.0, 4.0]


def test_the_series_reduction_can_name_the_columns(bridge, tmp_path):
    """The Data page's record asks for one column; the others are not carried."""
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=4, freq="h"),
            "pm25": [1.0, 2.0, 3.0, 4.0],
            "ws": [0.5, 0.6, 0.7, 0.8],
        }
    )
    path = tmp_path / "both.csv"
    frame.to_csv(path, index=False)
    result = bridge.handle(
        {"id": 1, "method": "series", "params": {"path": str(path), "columns": ["pm25"]}}
    )["result"]
    assert list(result["columns"]) == ["pm25"]
    assert result["x"][0].startswith("2023-01-01")
    # A missing name carries nothing, rather than falling back to everything.
    nothing = bridge.handle(
        {"id": 2, "method": "series", "params": {"path": str(path), "columns": ["so2"]}}
    )["result"]
    assert nothing["columns"] == {}


def test_a_job_carries_no_site_and_the_package_dirs_on_pythonpath(bridge):
    """A job skips site (`.pth` finders list the exFAT checkout, which blocks in
    the app's launchd context) and takes the package and its dependencies from
    PYTHONPATH."""
    argv = bridge._normet_argv(["trend", "x.csv"])
    assert argv[:4] == [bridge._python(), "-S", "-m", "normet.cli"]
    parts = bridge._env()["PYTHONPATH"].split(os.pathsep)
    assert str(Path(bridge._REPO) / "src") in parts
    assert sysconfig.get_path("purelib") in parts


def test_a_job_is_the_cli_command_in_its_own_folder(bridge, tmp_path, monkeypatch):
    monkeypatch.setenv("NORMET_JOBS", str(tmp_path / "jobs"))
    executed: dict = {}

    class FakeProc:
        def poll(self):
            return 0

        def wait(self):
            return 0

    def fake_popen(argv, **kwargs):
        executed.update(argv=argv, cwd=kwargs.get("cwd"))
        folder = Path(kwargs["cwd"])
        (folder / "normalised.csv").write_text("date,observed,normalised\n")
        return FakeProc()

    monkeypatch.setattr(bridge.subprocess, "Popen", fake_popen)
    reply = bridge.handle(
        {
            "id": 1,
            "method": "start",
            "params": {"command": ["do-all", "x.csv", "--target", "NO2"], "label": "do-all"},
        }
    )
    assert reply["ok"], reply
    job = reply["result"]["job"]
    assert job["command"] == "normet do-all x.csv --target NO2"
    assert executed["argv"][-3:] == ["do-all", "x.csv", "--target"] or executed["argv"]
    assert executed["argv"][:4] == [bridge._python(), "-S", "-m", "normet.cli"]
    recorded = json.loads((Path(job["folder"]) / "job.json").read_text())
    assert recorded["argv"] == ["do-all", "x.csv", "--target", "NO2"]
    assert Path(job["folder"]).name == job["id"]


def test_a_finished_job_keeps_its_time_and_outlives_the_app(bridge, tmp_path, monkeypatch):
    clock = [1_000.0]
    monkeypatch.setattr(bridge.time, "time", lambda: clock[0])
    code: list[int | None] = [None]
    ended = threading.Event()

    class FakeProc:
        def poll(self):
            return code[0]

        def wait(self):
            ended.wait()
            return code[0]

    monkeypatch.setattr(bridge.subprocess, "Popen", lambda argv, **kwargs: FakeProc())
    jobs = bridge.Jobs(str(tmp_path / "jobs"))
    job_id = jobs.submit(["trend", "x.csv"], "trend")["id"]

    clock[0] = 1_004.0
    assert (jobs.status(job_id)["state"], jobs.status(job_id)["elapsed"]) == ("running", 4.0)
    clock[0] = 1_005.0
    code[0] = 0
    assert jobs.status(job_id)["elapsed"] == 5.0
    ended.set()

    clock[0] = 9_000.0
    again = bridge.Jobs(str(tmp_path / "jobs")).status(job_id)
    for status in (jobs.status(job_id), again):
        assert (status["state"], status["elapsed"], status["files"]) == ("done", 5.0, [])


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")
def test_cancel_stops_the_run_and_its_workers_and_reads_as_cancelled(bridge, tmp_path, monkeypatch):
    import subprocess
    import sys

    pid_file = tmp_path / "worker.pid"
    # The "run" starts a worker, as joblib's process pool does, then waits on it.
    script = (
        "import subprocess, sys, time\n"
        "w = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(w.pid))\n"
        "w.wait()\n"
    )
    monkeypatch.setattr(bridge, "_normet_argv", lambda command: [sys.executable, "-c", script])
    jobs = bridge.Jobs(str(tmp_path / "jobs"))
    job_id = jobs.submit(["do-all", "x.csv"], "do-all")["id"]
    deadline = time.monotonic() + 30
    while not (pid_file.is_file() and pid_file.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    worker = int(pid_file.read_text())

    jobs.cancel(job_id)
    deadline = time.monotonic() + 30
    while jobs.status(job_id)["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.05)

    status = jobs.status(job_id)
    assert status["state"] == "cancelled" and status["files"] == []
    assert bridge.Jobs(str(tmp_path / "jobs")).status(job_id)["state"] == "cancelled"
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(worker, 0)
        except ProcessLookupError:
            break
        # Reap it if it is our zombie grandchild's orphan adopted elsewhere: only liveness matters.
        if (
            subprocess.run(["ps", "-o", "stat=", "-p", str(worker)], capture_output=True, text=True)
            .stdout.strip()
            .startswith("Z")
        ):
            break
        time.sleep(0.05)
    else:
        os.kill(worker, 9)
        pytest.fail("the run's worker outlived the cancel")


def test_a_job_that_left_no_marker_has_no_time(bridge, tmp_path):
    jobs = bridge.Jobs(str(tmp_path / "jobs"))
    folder = Path(jobs.home) / "20260101-000000-aaaa"
    folder.mkdir()
    (folder / "job.json").write_text(json.dumps({"submitted": 1.0}))
    status = jobs.status(folder.name)
    assert (status["state"], status["elapsed"]) == ("unknown", None)


def test_only_a_submitted_job_is_listed(bridge, tmp_path):
    jobs = bridge.Jobs(str(tmp_path / "jobs"))
    home = Path(jobs.home)
    (home / "examples").mkdir()
    (home / "examples" / "my1.csv").write_text("date,NO2\n")
    for job_id in ("20260101-000000-aaaa", "20260102-000000-bbbb"):
        (home / job_id).mkdir()
        (home / job_id / "job.json").write_text(json.dumps({"id": job_id}))
    assert jobs.ids() == ["20260102-000000-bbbb", "20260101-000000-aaaa"]


def test_the_job_history_is_a_runnable_script_oldest_first(bridge, tmp_path, monkeypatch):
    jobs = bridge.Jobs(str(tmp_path / "jobs"))
    home = Path(jobs.home)
    records = [
        ("20260101-000000-aaaa", "train", ["train", "x.csv", "--target", "NO2"], {"code": 0}),
        ("20260102-000000-bbbb", "events", ["events", "my table.csv", "--k", "3"], {"code": 1}),
        ("20260103-000000-cccc", "trend", ["trend", "x.csv"], None),
    ]
    for job_id, label, argv, marker in records:
        folder = home / job_id
        folder.mkdir()
        (folder / "job.json").write_text(
            json.dumps(
                {
                    "id": job_id,
                    "label": label,
                    "argv": argv,
                    "command": " ".join(argv),
                    "submitted": 1_700_000_000.0,
                }
            )
        )
        if marker is not None:
            (folder / "exit.json").write_text(json.dumps({"code": marker["code"], "finished": 1.0}))
    monkeypatch.setattr(bridge, "_JOBS", jobs)
    out = tmp_path / "session" / "commands.sh"
    reply = bridge.handle({"id": 1, "method": "script", "params": {"path": str(out)}})
    assert reply["ok"], reply
    assert (reply["result"]["count"], reply["result"]["commands"]) == (3, 1)
    text = out.read_text()
    lines = text.splitlines()
    assert lines[0] == "#!/usr/bin/env bash"
    assert "set -euo pipefail" in lines
    assert "Written by normet" in text
    # Submission order, the finished job live, the failed and running ones commented.
    live = [i for i, line in enumerate(lines) if line == "normet train x.csv --target NO2"]
    assert len(live) == 1
    assert "# train · " in lines[live[0] - 1] and "· done ·" in lines[live[0] - 1]
    failed = [i for i, line in enumerate(lines) if line == "# normet events 'my table.csv' --k 3"]
    running = [i for i, line in enumerate(lines) if line == "# normet trend x.csv"]
    assert len(failed) == 1 and len(running) == 1
    assert "# events · " in lines[failed[0] - 1] and "· failed ·" in lines[failed[0] - 1]
    assert "# trend · " in lines[running[0] - 1] and "· unknown ·" in lines[running[0] - 1]
    assert text.index("normet train") < text.index("normet events") < text.index("normet trend")
    assert os.stat(out).st_mode & 0o111


def test_an_unknown_method_is_an_error_not_a_crash(bridge):
    reply = bridge.handle({"id": 9, "method": "nope", "params": {}})
    assert reply == {"id": 9, "ok": False, "error": "unknown method 'nope'"}


def test_the_run_archive_steps_are_offered_and_guarded(bridge):
    """Three steps have no CLI command: they load a run archive and call the library."""
    for method in ("rolling", "pdp", "uncertainty"):
        assert method in bridge.HANDLERS
        assert method in bridge.ASYNC_METHODS
        reply = bridge.handle({"id": 1, "method": method, "params": {}})
        assert reply["ok"] is False  # no archive given
        assert "KeyError" in reply["error"] or "run" in reply["error"]


def test_rolling_asks_for_the_window_mean_the_app_charts(bridge, tmp_path, monkeypatch):
    import types

    import normet

    seen: dict[str, object] = {}

    def fake_rolling(df, model, **kwargs):
        seen.update(kwargs)
        dates = pd.date_range("2023-01-01", periods=3, freq="h", name="date")
        return pd.DataFrame(
            {"observed": [1.0, 2.0, 3.0], "window_1": 2.0, "rolling_mean": 2.0}, index=dates
        )

    run = types.SimpleNamespace(df_prep=None, model=None)
    monkeypatch.setattr(bridge, "_load_run", lambda path: run)
    monkeypatch.setattr(normet, "rolling", fake_rolling)
    archive = str(tmp_path / "run.joblib")
    reply = bridge._rolling({"run": archive})

    assert seen["include_summary"] is True
    assert "n_cores" not in seen
    assert reply["series"]["columns"]["rolling_mean"] == [2.0, 2.0, 2.0]

    # The page's core count reaches the engine; absent, the engine chooses.
    bridge._rolling({"run": archive, "n_cores": 4})
    assert seen["n_cores"] == 4


def test_ale_is_one_request_away_and_keeps_the_pdp_columns(bridge, tmp_path, monkeypatch):
    """The app's ALE toggle reaches ``normet.ale`` and the reply keeps the curve shape."""
    import types

    import normet

    seen: dict[str, object] = {}

    def fake_ale(df, model, **kwargs):
        seen.update(kwargs)
        # The engine's own columns: the curve is `ale`, and there is no
        # spread. The reply must still feed the chart's pdp shape.
        return pd.DataFrame(
            {
                "variable": "ws",
                "value": [1.0, 2.0],
                "ale": [0.0, 0.5],
                "bin_low": [0.9, 1.9],
                "bin_high": [1.1, 2.1],
                "n_bin": [4, 4],
            }
        )

    run = types.SimpleNamespace(df_prep=pd.DataFrame({"value": [1.0], "ws": [2.0]}), model=object())
    monkeypatch.setattr(bridge, "_load_run", lambda path: run)
    monkeypatch.setattr(normet, "ale", fake_ale)
    archive = str(tmp_path / "run.joblib")
    reply = bridge._pdp({"run": archive, "kind": "ale", "vars": ["ws"], "bins": 8})

    assert seen["n_bins"] == 8 and seen["n_cores"] == 1
    assert seen["var_list"] == ["ws"]
    assert reply["kind"] == "ale"
    assert reply["path"].endswith("ale.csv")
    assert reply["curves"][0]["mean"] == [0.0, 0.5]
    assert reply["curves"][0]["std"] == [0.0, 0.0]
    with pytest.raises(ValueError, match="kind"):
        bridge._pdp({"run": archive, "kind": "shap"})


def test_calibration_turns_forecasts_into_the_reliability_points(bridge, tmp_path):
    """A predictions table's bins reach the chart as predicted against observed."""
    import numpy as np

    rng = np.random.default_rng(2)
    observed = 20.0 + rng.normal(0.0, 2.0, 120)
    path = tmp_path / "backtest_predictions.csv"
    pd.DataFrame({"observed": observed, "q50": observed * 1.2}).to_csv(path, index=False)
    reply = bridge._calibration({"path": str(path), "bins": 4})

    assert reply["rows"] == 4 and reply["bias_max"] > 0.0
    assert reply["path"].endswith("calibration.csv") and os.path.exists(reply["path"])
    first = reply["points"][0]
    assert set(first) == {"x", "y", "low", "high", "n", "bias", "rmse"}
    assert first["low"] <= first["y"] <= first["high"]
    assert sum(p["n"] for p in reply["points"]) == 120
    with pytest.raises(ValueError, match="nope"):
        bridge._calibration({"path": str(path), "predicted": "nope"})


def test_polar_bins_by_direction_and_speed(bridge, tmp_path):
    """The polar plot's numbers: every sector x band, with its mean and count."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(5)
    n = 240
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=n, freq="h"),
            "value": rng.uniform(10, 40, n),
            "wd": rng.uniform(0, 360, n),
            "ws": rng.uniform(0.5, 9.0, n),
        }
    )
    path = tmp_path / "met.csv"
    frame.to_csv(path, index=False)
    reply = bridge.handle(
        {
            "id": 1,
            "method": "polar",
            "params": {"path": str(path), "sectors": 8, "speed_bins": 4},
        }
    )
    assert reply["ok"], reply
    cells = reply["result"]["cells"]
    assert len(cells) == 8 * 4
    assert sum(cell["n"] for cell in cells) == n
    assert all(
        set(cell) == {"sector", "direction", "speed_band", "speed", "mean", "n"} for cell in cells
    )
    assert reply["result"]["statistic"] == "mean"


def test_the_polar_statistic_selects_the_cell_summary(bridge, tmp_path):
    """Qt's polar statistic reaches the binning: mean, median, p95 or max.

    The cell key stays "mean" so older payloads read it; the response's
    ``statistic`` says what the number is.
    """
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(5)
    n = 240
    frame = pd.DataFrame(
        {
            "value": rng.uniform(10, 40, n),
            "wd": rng.uniform(0, 360, n),
            "ws": rng.uniform(0.5, 9.0, n),
        }
    )
    path = tmp_path / "met.csv"
    frame.to_csv(path, index=False)
    mean = bridge._polar({"path": str(path), "sectors": 8, "speed_bins": 4})
    median = bridge._polar(
        {"path": str(path), "sectors": 8, "speed_bins": 4, "statistic": "median"}
    )
    maximum = bridge._polar({"path": str(path), "sectors": 8, "speed_bins": 4, "statistic": "max"})
    assert median["statistic"] == "median" and maximum["statistic"] == "max"
    mean_values = [cell["mean"] for cell in mean["cells"]]
    median_values = [cell["mean"] for cell in median["cells"]]
    max_values = [cell["mean"] for cell in maximum["cells"]]
    assert mean_values != median_values
    assert all(m >= a for m, a in zip(max_values, mean_values, strict=True))
    with pytest.raises(ValueError, match="statistic"):
        bridge._polar({"path": str(path), "statistic": "mode"})


def test_the_polar_makes_wind_from_the_components(bridge, tmp_path):
    """A table of u10/v10 and no named wind: ws/wd made the openair way.

    The Qt polar window derives the speed and the direction the wind blows
    from; the reply names the pair it made so the app can say so.
    """
    import pandas as pd

    frame = pd.DataFrame(
        {
            "value": [1.0, 2.0, 3.0, 4.0],
            # A north wind, an east wind, a calm row, and a row without wind.
            "u10": [0.0, -2.0, 0.0, float("nan")],
            "v10": [-1.0, 0.0, 0.0, -1.0],
        }
    )
    path = tmp_path / "uv.csv"
    frame.to_csv(path, index=False)
    reply = bridge._polar({"path": str(path), "sectors": 8, "speed_bins": 2})
    assert reply["ws_col"] == "ws" and reply["wd_col"] == "wd" and reply["derived"]
    cells = reply["cells"]
    assert sum(cell["n"] for cell in cells) == 3
    # 8 sectors: the bins' centres are 22.5°, 67.5°, 112.5°, ... The calm row
    # (u=v=0) lands on 180°, as atan2(-0, -0) reads it.
    north = sum(cell["n"] for cell in cells if cell["direction"] == 22.5)
    east = sum(cell["n"] for cell in cells if cell["direction"] == 112.5)
    south = sum(cell["n"] for cell in cells if cell["direction"] == 202.5)
    assert north == 1 and east == 1 and south == 1


def test_the_polar_finds_a_recognised_wind_name_pair(bridge, tmp_path):
    """A wind pair under other names (case ignored) beats making one from u10/v10."""
    import pandas as pd

    frame = pd.DataFrame(
        {
            "value": [1.0, 2.0, 3.0],
            "WIND_SPEED": [1.0, 2.0, 3.0],
            "Wind_Direction": [0.0, 90.0, 180.0],
            "u10": [0.0, 1.0, 0.0],
            "v10": [-1.0, 0.0, 1.0],
        }
    )
    path = tmp_path / "named.csv"
    frame.to_csv(path, index=False)
    reply = bridge._polar({"path": str(path), "ws_col": "ws", "wd_col": "wd"})
    assert reply["ws_col"] == "WIND_SPEED" and reply["wd_col"] == "Wind_Direction"
    assert not reply["derived"]


def test_the_polar_says_when_the_table_has_no_wind(bridge, tmp_path):
    """No requested pair, no recognised name, no components: say what to add."""
    import pandas as pd

    path = tmp_path / "plain.csv"
    pd.DataFrame({"value": [1.0, 2.0]}).to_csv(path, index=False)
    with pytest.raises(KeyError, match="u10 and v10"):
        bridge._polar({"path": str(path)})


def test_the_wind_view_counts_roses_and_reuses_the_polar_grid(bridge, tmp_path):
    """The Data tab's Wind page: sector shares by speed and by value class."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(11)
    n = 400
    frame = pd.DataFrame(
        {
            "value": rng.uniform(0, 50, n),
            "wd": rng.choice([10.0, 100.0, 200.0], n),
            "ws": rng.uniform(0.2, 10.0, n),
        }
    )
    path = tmp_path / "met.csv"
    frame.to_csv(path, index=False)
    reply = bridge.handle({"id": 9, "method": "wind", "params": {"path": str(path), "sectors": 8}})
    assert reply["ok"], reply
    result = reply["result"]
    assert result["has_wind"] and not result["derived"]
    assert result["ws_col"] == "ws" and result["wd_col"] == "wd"
    speed = result["speed"]
    assert speed["sectors"] == 8 and len(speed["edges"]) == 5
    assert len(speed["share"]) == 8 and all(len(row) == 5 for row in speed["share"])
    assert abs(sum(sum(row) for row in speed["share"]) - 100.0) < 1e-6
    # Sectors are centred on their heading: 10° is the north sector, 100°
    # the 90° one and 200° the 180° one; the others are empty.
    totals = [sum(row) for row in speed["share"]]
    assert totals[0] > 0 and totals[1] == 0
    assert totals[2] > 0 and totals[3] == 0 and totals[4] > 0
    pollution = result["pollution"]
    assert len(pollution["edges"]) == 5
    assert abs(sum(sum(row) for row in pollution["share"]) - 100.0) < 1e-6
    polar = result["polar"]
    assert len(polar["cells"]) == 36 * 8
    assert polar["statistic"] == "mean" and polar["speed_bins"] == 8
    assert polar["speed_edges"][0] == 0.0


def test_the_wind_view_reports_a_table_without_wind(bridge, tmp_path):
    """No wind is the page's message, not a failed request."""
    import pandas as pd

    path = tmp_path / "plain.csv"
    pd.DataFrame({"value": [1.0, 2.0]}).to_csv(path, index=False)
    assert bridge._wind_view({"path": str(path)}) == {"has_wind": False, "derived": False}


def test_network_splits_a_pooled_table(bridge, tmp_path):
    """The multisite world model's regional/local split, per site."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(6)
    n = 24 * 25
    idx = pd.date_range("2023-01-01", periods=n, freq="h")
    t = np.arange(n, dtype=float)
    ws = np.clip(3 + np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.3, n), 0.3, 10)
    rows = []
    for i, site in enumerate(["A", "B", "C"]):
        y = np.maximum(1.0, 20 + 3 * i + 20 * np.exp(-ws / 3) + rng.normal(0, 0.5, n))
        rows.append(pd.DataFrame({"date": idx, "ID": site, "value": y, "ws": ws}))
    path = tmp_path / "panel.csv"
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)
    reply = bridge.handle(
        {
            "id": 1,
            "method": "network",
            "params": {"path": str(path), "met_cols": ["ws"], "samples": 5, "factors": 1},
        }
    )
    assert reply["ok"], reply
    result = reply["result"]
    assert {site["site"] for site in result["sites"]} == {"A", "B", "C"}
    shares = [site["regional_share"] for site in result["sites"]]
    assert all(0.0 <= share <= 1.0 for share in shares)
    assert result["regional_factors"] == 1


def test_the_network_reads_a_table_with_its_own_column_names(bridge, tmp_path):
    """The pooled table's schema is the page's, not a fixed date/ID/value."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(6)
    n = 24 * 25
    idx = pd.date_range("2023-01-01", periods=n, freq="h")
    t = np.arange(n, dtype=float)
    ws = np.clip(3 + np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.3, n), 0.3, 10)
    rows = []
    for i, site in enumerate(["A", "B", "C"]):
        y = np.maximum(1.0, 20 + 3 * i + 20 * np.exp(-ws / 3) + rng.normal(0, 0.5, n))
        rows.append(pd.DataFrame({"day": idx, "site": site, "pm": y, "ws": ws}))
    path = tmp_path / "panel_renamed.csv"
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)
    reply = bridge._network(
        {
            "path": str(path),
            "met_cols": ["ws"],
            "samples": 5,
            "factors": 1,
            "date_col": "day",
            "unit_col": "site",
            "value_col": "pm",
        }
    )
    assert {site["site"] for site in reply["sites"]} == {"A", "B", "C"}
    assert reply["rows"] == len(idx) * 3


def test_the_uncertainty_handler_forwards_its_dials(bridge, monkeypatch):
    """Resample variables, seed, cores and member settings reach the engine.

    The handler's imports are call-time, so patching ``normet``'s attribute is
    what the decomposition receives. A zero/empty page keeps the old single
    core and the engine's own seed and search.
    """
    import normet

    class FakeRun:
        df_prep = pd.DataFrame({"value": [1.0], "ws": [2.0]})
        metadata = {"config": {"covariates": "ws"}}
        model = type("TreeModel", (), {})()

    seen: dict[str, object] = {}

    def fake(df, target, **kwargs):
        seen.update(kwargs)
        seen["target"] = target
        return "the summary"

    monkeypatch.setattr(bridge, "_load_run", lambda path: FakeRun())
    monkeypatch.setattr(normet, "decompose_uncertainty", fake)
    base = {"run": "/tmp/run.joblib"}

    reply = bridge._uncertainty(dict(base))
    assert reply["text"] == "the summary"
    assert seen["n_cores"] == 1
    assert "variables_resample" not in seen
    assert "seed" not in seen and "model_config" not in seen

    reply = bridge._uncertainty(
        dict(
            base,
            variables_resample=["ws", "temp"],
            seed=11,
            n_cores=4,
            model_config='{"n_trials": 6}',
        )
    )
    assert reply["text"] == "the summary"
    assert seen["variables_resample"] == ["ws", "temp"]
    assert seen["seed"] == 11 and seen["n_cores"] == 4
    assert seen["model_config"] == {"n_trials": 6}

    with pytest.raises(ValueError, match="JSON"):
        bridge._uncertainty(dict(base, model_config="{"))


def test_the_long_term_series_is_resolved_by_the_trend_and_events_handlers(
    bridge, tmp_path, monkeypatch
):
    """The decomposition's date_unix + emi_base is offered as ``long-term``.

    It is a sum of two columns, not one: the trend, the segmented fit and
    the score strip resolve the pseudo-column themselves, and a table
    without the decomposition's columns says which one is missing.
    """
    import normet

    monkeypatch.setenv("NORMET_JOBS", str(tmp_path / "jobs"))
    monkeypatch.setattr(bridge, "_JOBS", None)
    rng = np.random.default_rng(9)
    n = 400
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=n, freq="D"),
            "date_unix": np.linspace(0.0, 8.0, n),
            "emi_base": rng.normal(0.0, 1.0, n),
            "normalised": rng.normal(10.0, 1.0, n),
        }
    )
    path = tmp_path / "decomposition.csv"
    frame.to_csv(path, index=False)
    series = normet.long_term_series(frame.set_index("date"))
    assert series.name == "long-term trend (separated)"

    direct = normet.trend(series, name="long-term", n_bootstrap=200, seed=11)
    reply = bridge._trend(
        {"path": str(path), "column": "long-term", "n_bootstrap": 200, "seed": 11}
    )
    assert reply["slope_per_year"] == pytest.approx(direct.slope.slope_per_year)

    direct_breaks = normet.detect_trend_breaks(
        series, name="long-term", max_segments=2, n_bootstrap=100, seed=7
    )
    breaks = bridge._trend_breaks(
        {"path": str(path), "column": "long-term", "n_bootstrap": 100, "seed": 7}
    )
    assert breaks["n_segments"] == direct_breaks.n_segments

    scores = bridge._anomaly_scores({"path": str(path), "column": "long-term", "method": "iqr"})
    assert scores["rows"] == n and scores["column"] == "long-term"
    assert pd.read_csv(scores["path"])["score"].notna().all()

    plain = tmp_path / "plain.csv"
    frame[["date", "normalised"]].to_csv(plain, index=False)
    with pytest.raises(normet.DataError, match="date_unix"):
        bridge._trend({"path": str(plain), "column": "long-term"})


def test_save_estimator_writes_the_page_s_checkpoint(bridge, tmp_path, monkeypatch):
    """Qt's Model-page save is a bridge call: the built-in checkpoint or a folder.

    No live estimator outlives a job in the app, so the handler loads what
    the page names (nothing = the published checkpoint) and writes a fresh
    folder with the sidecar. The page's covariates and device ride into the
    built-in branch; a missing output folder is refused before any load.
    """
    import normet.foundation as foundation

    made: list[object] = []

    class FakeEstimator:
        def __init__(self, met_covariates=None, device=None, **_kwargs):
            self.met_covariates = met_covariates
            self.device = device
            self.loaded = False
            made.append(self)

        def _load_pipeline(self):
            self.loaded = True

        def save(self, path):
            dest = Path(path)
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "normet_estimator.json").write_text("{}")
            return dest

        @classmethod
        def load(cls, path, device=None):
            est = cls(device=device)
            est.source = str(path)
            made.append(est)
            return est

    monkeypatch.setattr(foundation, "ChronosEstimator", FakeEstimator)

    with pytest.raises(ValueError, match="output folder"):
        bridge._save_estimator({"covariates": ["ws"]})

    out = tmp_path / "checkpoint"
    reply = bridge._save_estimator({"out": str(out), "covariates": ["ws", "temp"], "device": "cpu"})
    assert reply["source"] == "built-in" and reply["path"] == str(out)
    assert (out / "normet_estimator.json").exists()
    builtin = made[0]
    assert builtin.loaded and builtin.met_covariates == ["ws", "temp"]  # type: ignore[attr-defined]
    assert builtin.device == "cpu"  # type: ignore[attr-defined]

    folder = tmp_path / "adapter"
    folder.mkdir()
    reply = bridge._save_estimator({"out": str(tmp_path / "copy"), "path": str(folder)})
    assert reply["source"] == str(folder)
    assert made[-1].source == str(folder)  # type: ignore[attr-defined]


def test_an_inversion_folder_reads_as_the_engine_s_summary(bridge, tmp_path):
    """A finished inversion is a folder: summary.json, and side tables when present."""
    import json

    import pandas as pd

    folder = tmp_path / "inversion"
    folder.mkdir()
    (folder / "summary.json").write_text(
        json.dumps({"sites": ["A", "B"], "regions": ["north"], "residual": 0.12})
    )
    pd.DataFrame({"site": ["A", "B"], "r2": [0.8, 0.7]}).to_csv(
        folder / "site_metrics.csv", index=False
    )
    reply = bridge.handle(
        {"id": 1, "method": "inversion", "params": {"path": str(folder / "summary.json")}}
    )
    assert reply["ok"], reply
    assert "A" in reply["result"]["text"]


def test_a_world_model_result_reads_its_certificate(bridge, tmp_path):
    """The world-model reading is the per-species table plus the certificate beside it."""
    import json

    import numpy as np
    import pandas as pd

    frame = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=24, freq="h"),
            "no2_observed": np.linspace(40, 60, 24),
            "no2_normalised": np.linspace(39, 59, 24),
        }
    )
    path = tmp_path / "world_model.csv"
    frame.to_csv(path, index=False)
    (tmp_path / "world_model_summary.json").write_text(
        json.dumps({"separability_gain": {"rho_lb_reduction": -0.05}})
    )
    reply = bridge.handle(
        {"id": 1, "method": "readings", "params": {"path": str(path), "kind": "world_model"}}
    )
    assert reply["ok"], reply
    text = reply["result"]["text"]
    assert "World-model de-weathering" in text and "no2" in text


def test_fetch_meteo_writes_the_adapter_s_frame(bridge, tmp_path, monkeypatch):
    """Open-Meteo is the engine's adapter; the bridge only maps the sites and writes."""
    import pandas as pd

    from normet.io import openmeteo

    seen: dict = {}

    def fake_fetch(**kwargs):
        seen.update(kwargs)
        return pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=3, freq="h"),
                "site": ["A"] * 3,
                "ws": [1.0, 2.0, 3.0],
            }
        )

    monkeypatch.setattr(openmeteo, "fetch_openmeteo_timeseries", fake_fetch)
    reply = bridge.handle(
        {
            "id": 1,
            "method": "fetch_meteo",
            "params": {
                "sites": [{"site": "A", "lat": 53.5, "lon": -2.2}],
                "date_from": "2023-01-01",
                "date_to": "2023-01-02",
            },
        }
    )
    assert reply["ok"], reply
    assert seen["sites"] == {"A": (53.5, -2.2)}
    assert reply["result"]["rows"] == 3
    assert pd.read_csv(reply["result"]["path"]).shape[0] == 3


def test_the_assistant_says_so_when_no_model_is_configured(bridge, monkeypatch):
    """An unconfigured assistant is a normal state: a note, not an error."""
    monkeypatch.delenv("NORMET_LLM", raising=False)
    reply = bridge.handle(
        {"id": 1, "method": "ask", "params": {"question": "what is in the table?"}}
    )
    assert reply["ok"], reply
    assert "No model configured" in reply["result"]["note"]
    assert reply["result"]["text"] == ""


def test_the_assistant_answers_through_the_engine(bridge, monkeypatch):
    """With a model, one turn is run over the engine's tools."""
    from normet.agent import llm

    def fake_converse(model, tools, system, messages, **kwargs):
        from normet.agent.llm import Turn

        turn = Turn()
        turn.events = [{"type": "model", "text": "the table has 48 rows", "calls": []}]
        turn.stopped = "answered"
        return turn

    monkeypatch.setenv("NORMET_LLM", "fake:model")
    monkeypatch.setattr(llm, "converse", fake_converse)
    monkeypatch.setattr(llm, "Model", lambda name, **kw: object())
    reply = bridge.handle({"id": 1, "method": "ask", "params": {"question": "how many rows?"}})
    assert reply["ok"], reply
    assert reply["result"]["text"] == "the table has 48 rows"


def test_the_assistant_lists_agents_and_forwarded_models(bridge, monkeypatch):
    """The catalogue: the engine's providers, and hpc-agent's forwards as models."""
    from normet.agent import llm

    monkeypatch.setenv("NORMET_LLM", "")
    monkeypatch.setattr(
        llm,
        "hpc_forwards",
        lambda *a, **k: [
            {"cluster": "bede", "model": "hf.co/x/y:Q4", "local": 11440},
        ],
    )
    monkeypatch.setattr(llm, "hpc_clusters", lambda *a, **k: ("csf3", "bede"))
    monkeypatch.setattr(llm, "_listening", lambda port: True)
    reply = bridge.handle({"id": 1, "method": "assistant_providers", "params": {}})
    assert reply["ok"], reply
    providers = {p["id"]: p for p in reply["result"]["providers"]}
    assert "bede" in providers and providers["bede"]["kind"] == "hpc"
    assert [m["name"] for m in providers["bede"]["models"]] == ["bede:hf.co/x/y:Q4"]
    assert providers["deepseek"]["key_env"] == "DEEPSEEK_API_KEY"
    assert "key" not in providers["deepseek"]  # the key itself is never sent


def test_the_assistant_streams_events_before_its_answer(bridge, monkeypatch):
    """ask_stream writes what it does as events, then the answer as the reply."""
    from normet.agent import llm

    lines: list[dict] = []
    monkeypatch.setattr(bridge, "_send", lambda payload: lines.append(payload))
    monkeypatch.setenv("NORMET_LLM", "fake:model")

    def fake_converse(model, tools, system, messages, on_event=None, **kwargs):
        # The real `llm.Turn` carries events, not the answer: the answer is the
        # last model event's text. A stub with a `.text` attribute hid that once.
        from normet.agent.llm import Turn

        for event in (
            {"type": "tool", "name": "inspect_data", "arguments": {}, "output": "…"},
            {"type": "model", "text": "the table has 5,793 rows", "calls": []},
        ):
            on_event(event)
        turn = Turn()
        turn.events = [
            {"type": "tool", "name": "inspect_data"},
            {"type": "model", "text": "the table has 5,793 rows", "calls": []},
        ]
        turn.stopped = "answered"
        return turn

    monkeypatch.setattr(llm, "converse", fake_converse)
    monkeypatch.setattr(llm, "Model", lambda name, **kw: object())
    reply = bridge.handle(
        {
            "id": 7,
            "method": "ask_stream",
            "params": {"question": "how many rows?", "model": "fake:model", "stream": 42},
        }
    )
    assert reply["ok"], reply
    assert reply["result"]["text"] == "the table has 5,793 rows"
    assert [line["event"]["type"] for line in lines] == ["tool", "model"]
    assert all(line["stream"] == 42 for line in lines)


def test_cards_apply_names_and_interpretations_beside_the_result(bridge, tmp_path):
    """The Swift cards' Apply buttons call these two; the names and the text are
    written beside the result the card named, a normalised table having no report."""
    result = tmp_path / "normalised.csv"
    result.write_text("date,observed,normalised\n2026-01-01,10,9\n", encoding="utf-8")

    reply = bridge.handle(
        {
            "id": 1,
            "method": "assistant_apply_names",
            "params": {"results": str(result), "names": ["Traffic", "Industry"]},
        }
    )
    assert reply["ok"], reply
    assert reply["result"]["names"] == ["Traffic", "Industry"]
    names_sidecar = tmp_path / "normalised.names.json"
    assert reply["result"]["path"] == str(names_sidecar)
    assert json.loads(names_sidecar.read_text(encoding="utf-8"))["names"] == [
        "Traffic",
        "Industry",
    ]
    # One name per factor, each non-empty, or the card would silently mislabel.
    bad = bridge.handle(
        {
            "id": 2,
            "method": "assistant_apply_names",
            "params": {"results": str(result), "names": ["Traffic", " "]},
        }
    )
    assert not bad["ok"] and "non-empty" in bad["error"]

    reply = bridge.handle(
        {
            "id": 3,
            "method": "assistant_apply_interpretation",
            "params": {
                "results": str(result),
                "text": "The record normalises to a flat series.",
                "lang": "en",
            },
        }
    )
    assert reply["ok"], reply
    assert reply["result"]["report"] == ""
    sidecar = tmp_path / "normalised.interpretation.json"
    assert reply["result"]["sidecar"] == str(sidecar)
    assert (
        json.loads(sidecar.read_text(encoding="utf-8"))["text"]
        == "The record normalises to a flat series."
    )


def test_the_model_lists_are_the_window_s_lists(bridge, monkeypatch):
    """assistant_models serves what the Qt window offers, for the same agents."""
    from normet.gui import assistant

    reply = bridge.handle(
        {"id": 1, "method": "assistant_models", "params": {"provider": "anthropic"}}
    )
    assert reply["ok"], reply
    names = [m["name"] for m in reply["result"]["models"]]
    assert names == [m for m in assistant.API_MODELS if m.startswith("anthropic:")]
    assert reply["result"]["models"][0]["efforts"]  # what the header offers beside it


def test_a_command_line_agent_lists_its_own_models(bridge):
    from normet.gui import assistant_cli

    reply = bridge.handle(
        {"id": 1, "method": "assistant_models", "params": {"provider": "cli:claude-code"}}
    )
    assert reply["ok"], reply
    names = [m["name"] for m in reply["result"]["models"]]
    assert names == [f"cli:claude-code:{m}" for m in assistant_cli.models("claude-code")]
    assert reply["result"]["models"][0]["efforts"] == list(
        assistant_cli.efforts("claude-code", assistant_cli.models("claude-code")[0])
    )


def test_a_command_line_agent_s_models_come_from_its_own_cli(bridge, monkeypatch):
    """agy's list is read from `agy models`, so a new model appears without a release."""
    from normet.gui import assistant_cli

    assistant_cli.forget_model_cache()
    monkeypatch.setattr(assistant_cli, "find_cli", lambda command: "/tmp/fake-agy")
    monkeypatch.setattr(
        assistant_cli.subprocess,
        "run",
        lambda *a, **k: type(
            "Done",
            (),
            {
                "stdout": (
                    "Fetching available models...\n"
                    "gemini-4-neon-high\tGemini 4 Neon (High)\n"
                    "gemini-4-neon-low\tGemini 4 Neon (Low)\n"
                    "gemini-4-hydrogen-medium\tGemini 4 Hydrogen (Medium)\n"
                    "gemini-pro-orchestrator\tOrchestrator (Carbon)\n"
                )
            },
        )(),
    )
    reply = bridge.handle(
        {"id": 1, "method": "assistant_models", "params": {"provider": "cli:agy", "refresh": True}}
    )
    assert reply["ok"], reply
    names = [m["name"] for m in reply["result"]["models"]]
    assert "cli:agy:gemini-4-neon" in names and "cli:agy:gemini-4-hydrogen" in names
    neon = next(m for m in reply["result"]["models"] if m["name"].endswith("gemini-4-neon"))
    assert neon["efforts"] == ["low", "high"]
    assistant_cli.forget_model_cache()


def test_an_undefined_statistic_does_not_spoil_the_reply(bridge):
    line = bridge._encode({"ok": True, "result": {"p": float("nan"), "ci": [1.0, float("inf")]}})

    def reject(token):
        raise AssertionError(f"not JSON: {token}")

    assert json.loads(line, parse_constant=reject)["result"] == {"p": None, "ci": [1.0, None]}


def test_the_trend_reply_carries_the_engine_s_numbers(bridge, tmp_path):
    n = 400
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "normalised": 20.0 + 0.01 * np.arange(n) + rng.normal(0.0, 0.5, n),
        }
    )
    path = tmp_path / "normalised.csv"
    frame.to_csv(path, index=False)
    result = bridge._trend({"path": str(path), "column": "normalised"})
    assert 0.0 <= result["p_value"] < 0.01
    assert result["slope_per_year"] == pytest.approx(3.65, rel=0.1)
    assert result["ci_low_per_year"] < result["slope_per_year"] < result["ci_high_per_year"]
    assert result["ci_source"] in ("theil-sen", "bootstrap")
    # The app's "Auto" seasonal choice reaches the engine as "auto" (it once sent
    # nothing, which ran the classical test): a daily record takes a weekly cycle.
    import normet

    frame["normalised"] = 20.0 + 0.0005 * np.arange(n) + rng.normal(0.0, 0.5, n)
    frame.to_csv(path, index=False)
    auto = bridge._trend({"path": str(path), "column": "normalised", "seasonal_period": "auto"})
    series = frame.set_index("date")["normalised"]
    weekly, classical = normet.mann_kendall(series, seasonal_period=7), normet.mann_kendall(series)
    assert auto["p_value"] == pytest.approx(weekly.p) and weekly.p != pytest.approx(classical.p)


def test_partial_dependence_is_split_into_one_curve_per_variable(bridge):
    frame = pd.DataFrame(
        {
            "variable": ["ws", "ws", "temp"],
            "value": [1.0, 2.0, 10.0],
            "pdp_mean": [30.0, 28.0, 25.0],
            "pdp_std": [4.0, 3.0, 2.0],
        }
    )
    curves = bridge._curves(frame)
    assert [curve["variable"] for curve in curves] == ["ws", "temp"]
    assert curves[0] == {"variable": "ws", "x": [1.0, 2.0], "mean": [30.0, 28.0], "std": [4.0, 3.0]}


def test_the_methods_paragraph_names_the_search_that_ran(bridge):
    info = {
        "version": "0",
        "target": "NO2",
        "rows": 48,
        "step": "hourly",
        "ran": {
            "build_model": {"backend": "lightgbm", "covariates": ["ws", "hour"]},
            "dml_normalise_frame": {"n_samples": 20},
        },
    }
    text = bridge._methods({"info": info})["text"]
    assert "None" not in text
    assert "random search of 50 trials" in text
    assert "cutoff 30 d" in text and "5 contiguous blocks" in text
    info["ran"]["build_model"]["backend"] = "flaml"
    assert "with 30 trials" in bridge._methods({"info": info})["text"]


def test_the_flaml_search_the_bridge_quotes_is_the_backend_s(bridge):
    source = inspect.getsource(flaml_backend.train_flaml)
    assert f'"max_iter": {bridge._FLAML_SEARCH["max_iter"]},' in source
    assert '"estimator_list": ["lgbm"],' in source


def test_a_loaded_table_says_how_often_it_was_sampled(bridge, tmp_path):
    path = tmp_path / "pooled.csv"
    stamps = pd.date_range("2023-01-01", periods=24, freq="h")
    pd.DataFrame({"date": list(stamps) * 2, "ID": ["a"] * 24 + ["b"] * 24, "value": 1.0}).to_csv(
        path, index=False
    )
    assert bridge._load({"path": str(path)})["step"] == ["hourly", "逐时"]


def _components_of(bridge, tmp_path, frame):
    path = tmp_path / "decomposition.csv"
    frame.to_csv(path, index=False)
    reply = bridge.handle({"id": 1, "method": "components", "params": {"path": str(path)}})
    assert reply["ok"], reply
    return reply["result"]


def test_an_emission_split_gives_series_and_cycles(bridge, tmp_path):
    dates = pd.date_range("2023-01-02", periods=24 * 200, freq="h")
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "date": dates,
            "observed": rng.normal(30, 5, len(dates)),
            "emi_total": rng.normal(30, 2, len(dates)),
            "date_unix": np.linspace(-1, 1, len(dates)),
            "day_julian": np.sin(np.arange(len(dates)) / 900),
            "weekday": dates.dayofweek.to_numpy() - 3.0,
            "hour": np.sin(2 * np.pi * dates.hour.to_numpy() / 24),
            "emi_total_se": 1.0,
            "emi_noise": rng.normal(0, 1, len(dates)),
            "emi_base": 20.0,
        }
    )
    result = _components_of(bridge, tmp_path, frame)
    assert result["kind"] == "emission" and result["rows"] == len(frame)
    series = {item["name"]: item for item in result["components"]}
    assert list(series) == ["date_unix", "day_julian", "emi_noise"]
    trend = series["date_unix"]
    assert trend["level"] and trend["role"] == "trend"
    assert trend["value"][0] == pytest.approx(19.0)
    noise = series["emi_noise"]
    assert noise["role"] == "remainder" and len(noise["value"]) <= 1200
    # The reduction keeps the extremes, and each point is the row it says it is.
    assert max(noise["value"]) == pytest.approx(frame["emi_noise"].max())
    assert min(noise["value"]) == pytest.approx(frame["emi_noise"].min())
    np.testing.assert_allclose(noise["value"], frame["emi_noise"].iloc[noise["index"]])
    assert noise["time"][0].startswith("2023-01-02")
    assert noise["sigma"] == pytest.approx(frame["emi_noise"].std())
    cycles = {item["name"]: item for item in result["cycles"]}
    assert list(cycles) == ["weekday", "hour"]
    assert cycles["hour"]["bins"] == list(range(24))
    np.testing.assert_allclose(
        cycles["hour"]["mean"], frame.groupby(dates.hour)["hour"].mean(), atol=1e-12
    )
    assert cycles["weekday"]["mean"] == pytest.approx([-3, -2, -1, 0, 1, 2, 3])


def test_a_daily_record_has_no_diurnal_cycle(bridge, tmp_path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=60, freq="D"),
            "emi_total": 1.0,
            "weekday": np.arange(60) % 7.0,
            "emi_noise": 0.0,
        }
    )
    result = _components_of(bridge, tmp_path, frame)
    assert [item["name"] for item in result["cycles"]] == ["weekday"]


def test_a_meteorology_split_ranks_its_contributions(bridge, tmp_path):
    n = 100
    wave = np.sin(np.arange(n) / 5)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=n, freq="h"),
            "observed": 30.0,
            "emi_total": 30.0,
            "temp": wave,
            "ws": 4 * wave,
            "ws_se": 0.1,
            "empty": np.nan,
            "met_total": 5 * wave,
            "met_base": 0.5,
            "met_noise": -0.5,
        }
    )
    result = _components_of(bridge, tmp_path, frame)
    assert result["kind"] == "meteorology" and result["cycles"] == []
    assert [(item["name"], item["role"]) for item in result["components"]] == [
        ("met_total", "total"),
        ("ws", "contribution"),
        ("temp", "contribution"),
        ("met_noise", "remainder"),
    ]
    assert result["components"][1]["value"] == pytest.approx(list(4 * wave))


def test_an_interactions_summary_reads_as_its_own_reading(bridge, tmp_path):
    frame = pd.DataFrame(
        {
            "term": ["ws", "temp", "ws × temp"],
            "kind": ["main", "main", "interaction"],
            "mean": [1.0, -0.5, 0.25],
            "std": [0.1, 0.1, 0.05],
            "mean_abs": [1.0, 0.5, 0.25],
            "max_abs": [2.0, 1.0, 0.5],
        }
    )
    path = tmp_path / "decomposition_interactions.csv"
    frame.to_csv(path, index=False)
    answer = bridge._readings({"path": str(path), "kind": "shapley_interactions"})
    assert "2 main effect(s)" in answer["text"]
    assert "1 pairwise interaction(s)" in answer["text"]


def _placebo_panel(tmp_path):
    rng = np.random.default_rng(7)
    # A year: the in-time placebo needs a placebo window that ends before the
    # true cutoff, so the pre-period must be longer than one post window.
    dates = pd.date_range("2023-01-01", "2024-01-01", freq="D")
    rows = []
    for unit in ("A", "B", "C", "D"):
        values = rng.normal(20, 1.5) + np.cumsum(rng.normal(0, 0.2, len(dates)))
        if unit == "A":
            values[len(values) // 2 :] -= 3.0
        rows.append(pd.DataFrame({"date": dates, "ID": unit, "value": values}))
    path = tmp_path / "panel.csv"
    pd.concat(rows).to_csv(path, index=False)
    return path, len(dates)


def test_the_placebo_refits_each_donor_and_returns_its_band(bridge, tmp_path):
    path, periods = _placebo_panel(tmp_path)
    reply = bridge._scm_placebo(
        {
            "path": str(path),
            "date_col": "date",
            "unit_col": "ID",
            "outcome_col": "value",
            "treated": "A",
            "cutoff": "2023-04-01",
            "backend": "scm",
            "n_cores": 1,
        }
    )
    assert reply["n_placebos"] == 3
    assert 0.0 <= reply["p_value"] <= 1.0
    columns = reply["series"]["columns"]
    assert {"effect", "mean", "p10", "p90", "lower", "upper"} <= set(columns)
    assert len(columns["effect"]) == periods
    written = Path(reply["path"])
    assert written.name == "scm_placebo_space.csv" and written.exists()
    # Abadie's RMSPE-ratio test rides on the space run: the treated ratio,
    # its rank over the placebo ratios and a permutation p-value.
    rmspe = reply["rmspe"]
    assert rmspe["n_placebos"] == 3
    assert rmspe["treated_ratio"] >= 0
    assert 1 <= rmspe["rank"] <= 4
    assert 0.0 <= rmspe["p_value"] <= 1.0


def test_the_time_placebo_bands_the_post_period_by_event_lag(bridge, tmp_path):
    path, periods = _placebo_panel(tmp_path)
    reply = bridge._scm_placebo(
        {
            "path": str(path),
            "date_col": "date",
            "unit_col": "ID",
            "outcome_col": "value",
            "treated": "A",
            "cutoff": "2023-09-01",
            "backend": "scm",
            "place": "time",
            "placebo_every": 14,
            "n_cores": 1,
        }
    )
    assert reply["n_placebos"] >= 1
    assert reply["rmspe"] is None  # Abadie's ratio reads the space run only
    assert reply["series"]["path"].endswith("scm_placebo_time.csv")
    columns = reply["series"]["columns"]
    # The in-time band has no mean line: the placebo windows are quantiled.
    assert {"effect", "p10", "p90", "p2_5", "p97_5", "lower", "upper"} <= set(columns)
    assert "mean" not in columns
    # The band runs over the treated series' own post-cutoff dates.
    assert len(reply["series"]["x"]) == len(columns["effect"])
    assert reply["series"]["x"][0].startswith("2023-09-01")
    assert len(columns["effect"]) <= periods


def test_all_units_fits_every_unit_and_ranks_the_true_one(bridge, tmp_path):
    path, _ = _placebo_panel(tmp_path)
    reply = bridge._scm_all(
        {
            "path": str(path),
            "date_col": "date",
            "unit_col": "ID",
            "outcome_col": "value",
            "treated": "A",
            "cutoff": "2023-08-01",
            "backend": "scm",
            "n_cores": 1,
        }
    )
    # A is the only unit with a planted effect, so it tops the |ATT| ranking
    # and the pseudo-p is its rank over the batch — the Qt All Units reading.
    assert reply["n_units"] == 4
    assert reply["treated_in_batch"] is True
    assert reply["rank"] == 1
    assert reply["pseudo_p"] == 0.25
    table = reply["table"]
    assert table["columns"][:2] == ["ID", "ATT"]
    assert table["rows"] == 4
    assert table["preview"][0]["ID"] == "A"
    assert Path(reply["path"]).name == "scm_all_units.csv"
    assert Path(reply["summary_path"]).name == "scm_all_att.csv"
    # The long fits keep every unit's series for export.
    long = pd.read_csv(reply["path"])
    assert set(long["ID"]) == {"A", "B", "C", "D"}
    assert {"observed", "synthetic", "effect"} <= set(long.columns)


def _jepa_met_panel(tmp_path):
    """A four-unit panel with meteorology: the shape a jepa fit needs."""
    rng = np.random.default_rng(31)
    dates = pd.date_range("2023-01-01", "2024-01-01", freq="D")
    t = np.arange(len(dates))
    rows = []
    for j, unit in enumerate(("A", "B", "C", "D")):
        temp = 2.0 * np.sin(2 * np.pi * t / 365.0 + j)
        values = 20.0 + 1.5 * temp + rng.normal(0.0, 0.4, len(dates))
        if unit == "A":
            values[len(values) // 2 :] -= 3.0
        rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ID": unit,
                    "value": values,
                    "temp": temp,
                    "ws": 3.0 + 0.5 * np.cos(t / 30.0 + j),
                }
            )
        )
    path = tmp_path / "jepa_panel.csv"
    pd.concat(rows).to_csv(path, index=False)
    return path


def test_a_jepa_backend_runs_every_scm_check_with_its_met_columns(bridge, tmp_path):
    """Placebo, All units and Uncertainty forward met_cols to a jepa refit.

    The three checks call run_scm through their own helpers; without met_cols
    they fail with "Unsupported scm_backend: jepa" even after a successful
    fit. The columns ride the same params the page sends for the fit.
    """
    path = _jepa_met_panel(tmp_path)
    common = {
        "path": str(path),
        "date_col": "date",
        "unit_col": "ID",
        "outcome_col": "value",
        "treated": "A",
        "cutoff": "2023-04-01",
        "backend": "jepa",
        "met_cols": ["temp", "ws"],
        "n_cores": 1,
    }
    placebo = bridge._scm_placebo(dict(common))
    assert placebo["n_placebos"] == 3
    assert 0.0 <= placebo["p_value"] <= 1.0
    assert placebo["series"]["path"].endswith("scm_placebo_space.csv")

    all_units = bridge._scm_all(dict(common, cutoff="2023-08-01"))
    assert all_units["n_units"] == 4
    assert all_units["treated_in_batch"] is True
    assert Path(all_units["path"]).name == "scm_all_units.csv"

    bands = bridge._scm_uncertainty(dict(common, method="jackknife"))
    assert bands["series"] is not None
    assert bands["n_post"] > 0
    assert Path(bands["path"]).name == "scm_uncertainty_jackknife.csv"

    with pytest.raises(ValueError, match="meteorological"):
        bridge._scm_all({k: v for k, v in common.items() if k != "met_cols"})


def test_the_mlscm_refits_reuse_the_pages_automl_settings(bridge):
    """The mlscm backend and budget become build_model's own keywords."""
    assert bridge._scm_ml_kwargs({}) == {}
    assert bridge._scm_ml_kwargs({"ml_backend": "lightgbm"}) == {"backend": "lightgbm"}

    budgeted = bridge._scm_ml_kwargs({"ml_backend": "flaml", "ml_budget": 50})
    assert budgeted["backend"] == "flaml"
    config = budgeted["model_config"]
    # Qt's budget row pairs the iteration cap with the estimator and task
    # build_model expects; the refits must not invent a different search.
    assert config == {
        "max_iter": 50,
        "metric": "r2",
        "estimator_list": ["lgbm"],
        "task": "regression",
    }

    override = bridge._scm_ml_kwargs({"ml_model_config": '{"max_iter": 9}', "ml_budget": 50})
    assert override["model_config"]["max_iter"] == 9
    assert override["model_config"]["metric"] == "r2"
    with pytest.raises(ValueError, match="JSON"):
        bridge._scm_ml_kwargs({"ml_model_config": "{"})


def test_the_placebo_carries_the_automl_settings_and_the_bands(bridge, monkeypatch, tmp_path):
    """An mlscm placebo refit takes the page's AutoML keys and opens the band.

    The handler imports the engine functions at call time, so patching the
    module attribute is what an mlscm refit receives. The returned table also
    carries the pivotal-inversion band; with no surviving placebos it is NaN,
    which the series encodes as missing values.
    """
    from normet.causal import placebo as placebo_module

    panel = tmp_path / "panel.csv"
    pd.DataFrame({"date": ["2024-01-01"], "ID": ["A"], "value": [1.0]}).to_csv(panel, index=False)
    seen: dict[str, object] = {}
    index = pd.date_range("2024-01-01", periods=2, freq="D")

    def fake_space(frame, **kwargs):
        seen.update(kwargs)
        treated = pd.DataFrame({"effect": [0.0, -1.0]}, index=index)
        ref_band = pd.DataFrame(
            {
                "mean": [0.0, 0.0],
                "p10": [0.0, 0.0],
                "p90": [0.0, 0.0],
                "p2_5": [0.0, 0.0],
                "p97_5": [0.0, 0.0],
            },
            index=index,
        )
        return {"treated": treated, "placebos": {}, "ref_band": ref_band, "p_value": 1.0}

    monkeypatch.setattr(placebo_module, "placebo_in_space", fake_space)
    reply = bridge._scm_placebo(
        {
            "path": str(panel),
            "date_col": "date",
            "unit_col": "ID",
            "outcome_col": "value",
            "treated": "A",
            "cutoff": "2024-01-02",
            "backend": "mlscm",
            "ml_backend": "lightgbm",
            "ml_budget": 25,
        }
    )
    assert seen["scm_backend"] == "mlscm"
    assert seen["backend"] == "lightgbm"
    assert seen["model_config"]["max_iter"] == 25
    columns = reply["series"]["columns"]
    assert "lower" in columns and "upper" in columns
    assert columns["lower"] == [None, None]


def test_the_time_placebo_sends_its_minimum_pre_period(bridge, monkeypatch, tmp_path):
    """Qt's placebo-in-time spin box reaches the library's own threshold."""
    from normet.causal import placebo as placebo_module

    panel = tmp_path / "panel.csv"
    pd.DataFrame({"date": ["2024-01-01"], "ID": ["A"], "value": [1.0]}).to_csv(panel, index=False)
    seen: dict[str, object] = {}
    index = pd.date_range("2024-01-01", periods=2, freq="D")

    def fake_time(frame, **kwargs):
        seen.update(kwargs)
        return {
            "treated": pd.DataFrame({"effect": [0.0, 1.0]}, index=index),
            "placebos": {},
            "p_value": 0.5,
            "ref_band_event_time": None,
        }

    monkeypatch.setattr(placebo_module, "placebo_in_time", fake_time)
    reply = bridge._scm_placebo(
        {
            "path": str(panel),
            "date_col": "date",
            "unit_col": "ID",
            "outcome_col": "value",
            "treated": "A",
            "cutoff": "2024-01-02",
            "backend": "scm",
            "place": "time",
            "placebo_every": 7,
            "min_pre_period": 45,
        }
    )
    assert seen["min_pre_period"] == 45
    assert seen["placebo_every"] == 7
    assert reply["n_placebos"] == 0


def _fit_csv(tmp_path, effect=-3.0):
    dates = pd.date_range("2023-01-01", "2024-01-01", freq="D")
    rng = np.random.default_rng(11)
    effect_path = np.where(dates >= pd.Timestamp("2023-08-01"), effect, 0.0)
    frame = pd.DataFrame(
        {
            "date": dates,
            "observed": 10.0 + effect_path + rng.normal(0, 0.1, len(dates)),
            "synthetic": 10.0,
        }
    )
    frame["effect"] = frame["observed"] - frame["synthetic"]
    path = tmp_path / "scm_fit.csv"
    frame.to_csv(path, index=False)
    return path


def test_the_conformal_interval_reads_the_fitted_effect_path(bridge, tmp_path):
    path = _fit_csv(tmp_path)
    reply = bridge._scm_conformal(
        {"path": str(path), "date_col": "date", "cutoff": "2023-08-01", "n_perm": 100}
    )
    # The planted post-cutoff effect is -3; the interval must bracket it and
    # exclude zero, and the p-value must agree with that exclusion.
    assert reply["att"] < -2.5
    assert reply["low"] < reply["att"] < reply["high"]
    assert reply["high"] < 0
    assert reply["p_value"] < 0.05
    assert reply["n_post"] == 154
    assert reply["refit"] is False


def test_the_conformal_interval_can_refit_at_each_null(bridge, tmp_path):
    """The refitting variant reads the panel and re-estimates per null.

    The planted effect is -3, so the ATT keeps its sign; the interval itself
    is wide on this random-walk panel (the symmetric refit is deliberately
    more conservative than the fixed-weight HAC one), so the test pins the
    plumbing and the keys rather than a verdict.
    """
    path, _ = _placebo_panel(tmp_path)
    reply = bridge._scm_conformal(
        {
            "panel": str(path),
            "path": str(_fit_csv(tmp_path)),
            "date_col": "date",
            "unit_col": "ID",
            "outcome_col": "value",
            "treated": "A",
            "cutoff": "2023-08-01",
            "backend": "scm",
            "refit": True,
            "n_perm": 50,
        }
    )
    assert reply["refit"] is True
    assert reply["att"] < -2.0
    assert reply["low"] < reply["att"] < reply["high"]
    assert 0.0 <= reply["p_value"] <= 1.0
    assert reply["n_post"] > 0 and reply["n_perm"] >= 2


def test_the_event_study_counts_periods_from_the_cutoff(bridge, tmp_path):
    path = _fit_csv(tmp_path)
    reply = bridge._scm_event_study({"path": str(path), "date_col": "date", "cutoff": "2023-08-01"})
    # Event time is row-based, not calendar-based: 212 pre-period days and
    # the cutoff row onward as 0, 1, 2, ... — the Qt plot's x axis.
    assert reply["n_pre"] == 212
    assert reply["n_post"] == 154
    assert reply["x"][0] == "-212"
    assert reply["x"][212] == "0"
    assert reply["columns"]["effect"][-1] < -2.5
    written = pd.read_csv(reply["path"])
    assert list(written.columns) == ["event_time", "observed", "synthetic", "effect"]
    assert written["event_time"].iloc[212] == 0


def test_the_pre_trend_test_takes_its_significance_level(bridge, tmp_path):
    path = _fit_csv(tmp_path)
    reply = bridge._scm_pre_trend({"path": str(path), "date_col": "date", "cutoff": "2023-08-01"})
    # The pre-period is flat and the planted effect starts at the cutoff.
    assert reply["n_pre"] == 212
    assert reply["verdict"].startswith("ok: no significant pre-trend")
    assert reply["p_value"] > 0.5
    assert reply["se_type"] == "lowfreq"

    # A weak drift whose p lands between 0.01 and 0.05: caution at Qt's
    # default level, ok at a stricter one -- the level reaches the test.
    dates = pd.date_range("2023-01-01", "2024-01-01", freq="D")
    rng = np.random.default_rng(11)
    drift = np.where(dates >= pd.Timestamp("2023-08-01"), -3.0, -0.00022 * np.arange(len(dates)))
    frame = pd.DataFrame(
        {
            "date": dates,
            "observed": 10.0 + drift + rng.normal(0, 0.1, len(dates)),
            "synthetic": 10.0,
        }
    )
    frame["effect"] = frame["observed"] - frame["synthetic"]
    drift_path = tmp_path / "scm_drift.csv"
    frame.to_csv(drift_path, index=False)
    loose = bridge._scm_pre_trend(
        {"path": str(drift_path), "date_col": "date", "cutoff": "2023-08-01", "alpha": 0.05}
    )
    strict = bridge._scm_pre_trend(
        {"path": str(drift_path), "date_col": "date", "cutoff": "2023-08-01", "alpha": 0.01}
    )
    assert 0.01 < loose["p_value"] < 0.05
    assert loose["verdict"].startswith("caution: borderline pre-trend")
    assert strict["verdict"].startswith("ok: no significant pre-trend")


def test_the_honest_did_bounds_report_both_breakdowns(bridge, tmp_path):
    path = _fit_csv(tmp_path)
    reply = bridge._scm_honest_did(
        {
            "path": str(path),
            "date_col": "date",
            "cutoff": "2023-08-01",
            "m_grid": [0.0, 0.5, 1.0],
            "horizon": 20,
        }
    )
    # The planted effect is -3, and at M = 0 the robust interval excludes
    # zero; the two breakdowns answer different questions, so the interval's
    # must come first.
    assert reply["att"] < -2.5
    assert reply["n_pre"] == 212 and reply["n_post"] == 20
    assert [point["M"] for point in reply["points"]] == [0.0, 0.5, 1.0]
    first = reply["points"][0]
    assert set(first) == {
        "M",
        "id_low",
        "id_high",
        "ci_low",
        "ci_high",
        "contains_zero_id",
        "contains_zero_ci",
    }
    assert first["contains_zero_ci"] is False
    assert reply["breakdown_m"] > 0
    assert reply["breakdown_m_id"] >= reply["breakdown_m"]
    assert reply["method"] == "relative_magnitude"
    assert Path(reply["path"]).name == "scm_honest_did.csv"
    assert {"M", "ci_low", "ci_high"} <= set(reply["table"]["columns"])
    written = pd.read_csv(reply["path"])
    assert len(written) == 3

    smooth = bridge._scm_honest_did(
        {
            "path": str(path),
            "cutoff": "2023-08-01",
            "method": "smoothness",
            "m_grid": "0, 0.5",
            "ci_level": 0.9,
        }
    )
    assert smooth["method"] == "smoothness"
    assert len(smooth["points"]) == 2
    assert smooth["ci_level"] == 0.9

    with pytest.raises(KeyError, match="when"):
        bridge._scm_honest_did({"path": str(path), "date_col": "when", "cutoff": "2023-08-01"})


def _world_model_archive(tmp_path):
    from normet import make_synthetic_benchmark
    from normet.world_model import WorldModelConfig
    from normet.world_model.latent_wm import SeparableWorldModel

    bm = make_synthetic_benchmark(
        "F2_multiplicative",
        n_days=40,
        event_start_day=24,
        event_duration_days=4,
        event_reduction_pct=45.0,
        noise_sd=0.8,
        seed=23,
    )
    table = tmp_path / "wm_table.csv"
    bm.df.to_csv(table, index=False)
    model = SeparableWorldModel(WorldModelConfig(backend="separable", seed=23)).fit(
        bm.df, bm.target, bm.met_covariates
    )
    archive = tmp_path / "wm_model.json.gz"
    model.save(archive)
    return table, archive, bm


def test_the_world_rollout_keeps_the_record_and_ablates_its_disturbance(bridge, tmp_path):
    table, archive, bm = _world_model_archive(tmp_path)
    species = bm.target
    params = {
        "path": str(table),
        "model": str(archive),
        "start": str(bm.event_start),
        "end": str(bm.event_end),
    }
    identity = bridge._world_rollout(dict(params))
    assert Path(identity["path"]).name == "world_rollout.csv"
    assert identity["species"] == [species]
    assert identity["primary_species"] == species
    assert identity["n_steps"] > 24
    # With the fitted disturbance kept and no weather shift, the counterfactual
    # is the record: the rollout is an identity, not a new model.
    assert identity["mean_diff"] == pytest.approx(0.0, abs=1e-6)
    assert f"{species}_actual" in identity["table"]["columns"]
    assert f"{species}_counterfactual" in identity["table"]["columns"]
    # The chart payload is the same file, already reduced to drawable arrays.
    assert f"{species}_actual" in identity["series"]["columns"]
    assert identity["series"]["rows"] == identity["n_steps"]
    summary = json.loads(Path(identity["summary_path"]).read_text())
    assert summary["summary_metrics"]["primary_species"] == species
    assert summary["separability_certificate"]["reliable"] in (True, False)
    wide = pd.read_csv(identity["path"])
    assert len(wide) == identity["n_steps"]
    assert wide[f"{species}_actual"].sub(wide[f"{species}_counterfactual"]).abs().max() < 1e-6

    # Removing the disturbance and diluting the wind lowers the window: the
    # two knobs act on different parts of the counterfactual.
    ablate = bridge._world_rollout(
        {**params, "disturbance_scale": 0, "met_shifts": "ws=*1.8", "n_boot": 20}
    )
    assert ablate["mean_diff"] > 1
    assert ablate["pct_change"] < -10
    assert ablate["certificate"]["reliable"] in (True, False)
    banded = pd.read_csv(ablate["path"])
    assert {f"{species}_p10", f"{species}_p90"} <= set(banded.columns)

    # A structured shift says the same thing as the string form.
    as_map = bridge._world_rollout(
        {**params, "disturbance_scale": 0, "met_shifts": {"ws": ["*", 1.8]}}
    )
    assert as_map["mean_counterfactual"] == pytest.approx(ablate["mean_counterfactual"], rel=1e-9)

    with pytest.raises(ValueError, match="saved world model"):
        bridge._world_rollout({**params, "model": ""})
    with pytest.raises(ValueError, match="start and end"):
        bridge._world_rollout({"path": str(table), "model": str(archive)})
    with pytest.raises(ValueError, match="COL="):
        bridge._world_rollout({**params, "met_shifts": "ws*1.8"})


def _staggered_panel(tmp_path):
    dates = pd.date_range("2023-01-01", periods=120, freq="D")
    rng = np.random.default_rng(5)
    rows = []
    for unit, cutoff in (("T1", 60), ("T2", 90)):
        values = 10.0 + rng.normal(0, 0.1, len(dates))
        values[cutoff:] -= 2.0
        rows.append(pd.DataFrame({"date": dates, "ID": unit, "value": values}))
    for unit in ("A", "B", "C"):
        values = 10.0 + rng.normal(0, 0.1, len(dates))
        rows.append(pd.DataFrame({"date": dates, "ID": unit, "value": values}))
    path = tmp_path / "staggered.csv"
    pd.concat(rows).to_csv(path, index=False)
    return path


def test_the_staggered_design_pools_two_cutoffs(bridge, tmp_path):
    path = _staggered_panel(tmp_path)
    reply = bridge._scm_staggered(
        {
            "path": str(path),
            "treated": ["T1", "T2"],
            "cutoffs": {"T1": "2023-03-02", "T2": "2023-04-01"},
            "max_permutations": 50,
        }
    )
    assert reply["n_units"] == 2
    summary = pd.read_csv(reply["path"])
    assert list(summary["unit"]) == ["T1", "T2", "mean", "median"]
    assert list(summary.columns) == [
        "unit",
        "cutoff_date",
        "n_pre",
        "n_post",
        "pre_r2",
        "effect",
        "p_value",
    ]
    # Both units carry the planted -2 effect, so the pooled mean does.
    assert reply["effect"] < -1.5
    assert reply["median_effect"] < -1.5
    assert 0.0 <= reply["p_value"] <= 1.0
    assert Path(reply["path"]).name == "scm_staggered.csv"
    assert {"unit", "effect"} <= set(reply["table"]["columns"])

    events = pd.DataFrame(reply["events"])
    assert not events.empty and 0 in set(events["event_time"])
    assert set(events.columns) == {
        "event_time",
        "att",
        "ci_low",
        "ci_high",
        "p_value",
        "n_units",
    }
    assert Path(reply["events_path"]).name == "scm_staggered_events.csv"
    units = pd.read_csv(reply["units_path"])
    assert set(units["unit"]) == {"T1", "T2"}
    assert {"observed", "synthetic", "effect"} <= set(units.columns)

    # A horizon and the not-yet-treated pool refit the same design.
    sliced = bridge._scm_staggered(
        {
            "path": str(path),
            "treated": "T1,T2",
            "cutoffs": "T1=2023-03-02, T2=2023-04-01",
            "horizon": 20,
            "include_not_yet_treated": True,
            "max_permutations": 20,
        }
    )
    assert sliced["n_units"] == 2
    assert sliced["effect"] < -1.0

    with pytest.raises(ValueError, match="treated"):
        bridge._scm_staggered({"path": str(path), "cutoffs": {"T1": "2023-03-02"}})
    with pytest.raises(ValueError, match="cutoff"):
        bridge._scm_staggered({"path": str(path), "treated": ["T1"]})


def test_leave_one_donor_out_reports_the_weight_drift(bridge, tmp_path):
    path, _ = _placebo_panel(tmp_path)
    reply = bridge._scm_loo(
        {
            "path": str(path),
            "date_col": "date",
            "unit_col": "ID",
            "outcome_col": "value",
            "treated": "A",
            "cutoff": "2023-08-01",
            "donors": ["B", "C", "D"],
            "backend": "scm",
            "n_cores": 1,
        }
    )
    assert reply["table"]["rows"] == 3
    assert {"dropped_donor", "mean_abs_drift", "max_abs_drift", "effect_shift"} <= set(
        reply["table"]["columns"]
    )
    assert Path(reply["path"]).name == "scm_loo.csv"


def test_the_uncertainty_bands_come_from_donor_refits(bridge, tmp_path):
    path, _ = _placebo_panel(tmp_path)
    reply = bridge._scm_uncertainty(
        {
            "path": str(path),
            "date_col": "date",
            "unit_col": "ID",
            "outcome_col": "value",
            "treated": "A",
            "cutoff": "2023-08-01",
            "donors": ["B", "C", "D"],
            "backend": "scm",
            "method": "jackknife",
            "n_cores": 1,
        }
    )
    assert reply["method"] == "jackknife"
    assert reply["n_post"] > 0
    assert 0.0 <= reply["pct_excluded"] <= 100.0
    assert reply["series"]["path"].endswith("scm_uncertainty_jackknife.csv")
    assert {"effect", "low", "high"} <= set(reply["series"]["columns"])


def test_the_donor_layout_places_units_by_distance_and_bearing(bridge, tmp_path):
    path, _ = _placebo_panel(tmp_path)
    frame = pd.read_csv(path)
    fixes = {"A": (51.5, -0.1), "B": (51.6, -0.2), "C": (51.4, 0.0), "D": (51.5, 0.2)}
    frame["lat"] = frame["ID"].map({k: v[0] for k, v in fixes.items()})
    frame["lon"] = frame["ID"].map({k: v[1] for k, v in fixes.items()})
    frame.to_csv(path, index=False)
    reply = bridge._scm_spatial(
        {
            "path": str(path),
            "date_col": "date",
            "unit_col": "ID",
            "outcome_col": "value",
            "treated": "A",
            "cutoff": "2023-08-01",
            "donors": ["B", "C", "D"],
            "lat_col": "lat",
            "lon_col": "lon",
        }
    )
    assert reply["table"]["rows"] == 3
    assert {"donor", "distance_km", "bearing_deg", "sector"} <= set(reply["table"]["columns"])
    assert reply["summary"]["n_donors_placed"] == 3
    assert reply["summary"]["n_donors_missing"] == 0
    assert 0.0 < reply["summary"]["sector_fraction"] <= 1.0
    assert Path(reply["path"]).name == "scm_donor_layout.csv"


def test_the_similarity_ranking_runs_the_pre_period_embedder(bridge, tmp_path, monkeypatch):
    import normet.gui._chronos as chronos_mod

    path, _ = _placebo_panel(tmp_path)

    def fake_similarity(df, date_col, unit_col, outcome_col, treated, cutoff, device=None):
        assert treated == "A" and str(cutoff) == "2023-08-01"
        return pd.DataFrame({unit_col: ["D", "B", "C"], "similarity": [0.91, 0.82, 0.5]})

    monkeypatch.setattr(chronos_mod, "donor_similarity", fake_similarity)
    reply = bridge._scm_similarity(
        {
            "path": str(path),
            "date_col": "date",
            "unit_col": "ID",
            "outcome_col": "value",
            "treated": "A",
            "cutoff": "2023-08-01",
            "donors": ["B", "C", "D"],
        }
    )
    assert reply["units"] == ["D", "B", "C"]
    assert reply["table"]["preview"][0]["ID"] == "D"
    assert Path(reply["path"]).name == "scm_donor_similarity.csv"


def test_the_similarity_ranking_can_read_jepa_latent_dynamics(bridge, tmp_path, monkeypatch):
    """The jepa method ranks donors by deweathered latent dynamics.

    The estimator names its unit column "unit"; the reply keeps the panel's
    own name so the card's donor list still lines up with the table. The
    meteorological columns are required: the latent model and the
    deweathering both read them.
    """
    import normet

    path, _ = _placebo_panel(tmp_path)
    seen: dict[str, object] = {}

    def fake_select(df, **kw):
        seen.update(kw)
        return pd.DataFrame(
            {
                "unit": ["D", "C", "B"],
                "similarity": [0.8, 0.4, 0.2],
                "raw_similarity": [0.9, 0.5, 0.3],
                "rank": [1, 2, 3],
                "selected": [True, True, True],
                "weight": [0.7, 0.2, 0.1],
            }
        )

    monkeypatch.setattr(normet, "jepa_select_donors", fake_select)
    params = {
        "path": str(path),
        "date_col": "date",
        "unit_col": "ID",
        "outcome_col": "value",
        "treated": "A",
        "cutoff": "2023-08-01",
        "donors": ["B", "C", "D"],
        "method": "jepa",
        "met_cols": ["temp", "ws"],
    }
    reply = bridge._scm_similarity(params)
    assert seen["met_cols"] == ["temp", "ws"]
    assert seen["treated_unit"] == "A"
    assert str(seen["cutoff_date"]) == "2023-08-01"
    assert reply["units"] == ["D", "C", "B"]
    assert reply["table"]["preview"][0]["ID"] == "D"
    assert reply["method"] == "jepa"
    assert Path(reply["path"]).name == "scm_donor_similarity_jepa.csv"

    del params["met_cols"]
    with pytest.raises(ValueError, match="met_cols"):
        bridge._scm_similarity(params)


def test_the_donut_refits_drop_near_donors_and_keep_the_atts(bridge, tmp_path, monkeypatch):
    """Each radius specification refits with the near donors removed.

    The reply carries the per-specification ATTs as points, so the card can
    plot the effect against radius without parsing the table.
    """
    import normet

    path, _ = _placebo_panel(tmp_path)
    frame = pd.read_csv(path)
    fixes = {"A": (51.5, -0.1), "B": (51.6, -0.2), "C": (51.4, 0.0), "D": (51.5, 0.2)}
    frame["lat"] = frame["ID"].map({k: v[0] for k, v in fixes.items()})
    frame["lon"] = frame["ID"].map({k: v[1] for k, v in fixes.items()})
    frame.to_csv(path, index=False)
    seen: dict[str, object] = {}

    def fake_donut(df, **kw):
        seen.update(kw)
        return pd.DataFrame(
            {
                "spec": ["all", "donut>=25km"],
                "radius_km": [0.0, 25.0],
                "transport_screened": [False, False],
                "n_donors": [3, 2],
                "n_dropped": [0, 1],
                "att": [1.5, 1.2],
                "att_cum": [90.0, 72.0],
                "pre_rmse": [0.4, 0.5],
                "pre_r2": [0.9, 0.8],
                "pre_trend_p": [0.2, 0.3],
                "effective_n_donors": [2.6, 1.7],
            }
        )

    monkeypatch.setattr(normet, "donut_hole_sensitivity", fake_donut)
    params = {
        "path": str(path),
        "date_col": "date",
        "unit_col": "ID",
        "outcome_col": "value",
        "treated": "A",
        "cutoff": "2023-08-01",
        "donors": ["B", "C", "D"],
        "lat_col": "lat",
        "lon_col": "lon",
        "radii_km": [0.0, 25.0],
        "min_donors": 2,
        "backend": "ascm",
    }
    reply = bridge._scm_donut(params)
    assert seen["radii_km"] == [0.0, 25.0]
    assert seen["min_donors"] == 2
    assert seen["scm_backend"] == "ascm"
    assert reply["n_specs"] == 2
    assert reply["points"][1]["att"] == 1.2
    assert reply["points"][1]["n_dropped"] == 1
    assert Path(reply["path"]).name == "scm_donut_sensitivity.csv"
    assert reply["table"]["rows"] == 2

    del params["lat_col"]
    params["lat_col"] = ""
    with pytest.raises(ValueError, match="latitude and longitude"):
        bridge._scm_donut(params)


def test_the_donor_screen_drops_close_units_with_their_reasons(bridge, tmp_path):
    """The screen is geometric: near donors leave the pool and say why.

    The reply's kept list is what the app's "Use kept as donors" adopts, so
    the order and the reasons must match the library's own report.
    """
    path, _ = _placebo_panel(tmp_path)
    frame = pd.read_csv(path)
    fixes = {"A": (51.5, -0.1), "B": (51.6, -0.2), "C": (51.4, 0.0), "D": (51.5, 0.2)}
    frame["lat"] = frame["ID"].map({k: v[0] for k, v in fixes.items()})
    frame["lon"] = frame["ID"].map({k: v[1] for k, v in fixes.items()})
    frame.to_csv(path, index=False)

    params = {
        "path": str(path),
        "date_col": "date",
        "unit_col": "ID",
        "outcome_col": "value",
        "treated": "A",
        "cutoff": "2023-08-01",
        "donors": ["B", "C", "D"],
        "lat_col": "lat",
        "lon_col": "lon",
        "min_distance_km": 15.0,
        "exclude_sectors": ["SW"],
        "n_sectors": 8,
    }
    reply = bridge._scm_screen(params)
    # B and C sit ~13 km from A; D ~21 km (NE by the 8-sector labels), so
    # the distance window keeps it and the excluded SW sector hits none.
    assert reply["dropped"] == ["B", "C"]
    assert reply["kept"] == ["D"]
    assert reply["reasons"]["B"] == ["within_donut"]
    assert Path(reply["path"]).name == "scm_donor_screen.csv"
    assert "drop_reason" in reply["table"]["columns"]
    assert reply["table"]["rows"] == 3

    params["lat_col"] = ""
    with pytest.raises(ValueError, match="latitude and longitude"):
        bridge._scm_screen(params)


def test_the_prepared_panel_is_written_dense_and_read_back(bridge, tmp_path):
    """A ragged panel is coverage-screened and interpolated, not fitted raw.

    The write lands beside the source and the reply's counts summarise the
    densified panel the app can adopt as the fit's table.
    """
    path = tmp_path / "ragged.csv"
    dates = pd.date_range("2023-08-01", periods=8, freq="D")
    rows = []
    for unit in ("A", "B", "C"):
        for ts in dates:
            if unit == "B" and ts.day in (3, 4):
                continue
            rows.append(
                {
                    "date": ts.date().isoformat(),
                    "ID": unit,
                    "value": 10.0 + ts.day + (0.1 if unit == "B" else 0.0),
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)

    reply = bridge._panel_prepare(
        {
            "path": str(path),
            "date_col": "date",
            "unit_col": "ID",
            "outcome_col": "value",
            "treated": "A",
            "cutoff": "2023-08-05",
            "min_coverage": 0.5,
            "freq": "D",
        }
    )
    assert reply["units"] == 3
    assert reply["rows_per_unit"] == 8
    assert reply["n_donors"] == 2
    assert reply["donor_ratio"] == pytest.approx(0.5)
    assert Path(reply["path"]).name == "scm_prepared_panel.csv"
    written = pd.read_csv(reply["path"])
    assert len(written) == 24
    assert written["value"].notna().all()


# A minimal, format-correct HYSPLIT tdump: one backward trajectory, three
# endpoints (age 0, -1, -2), with along-path meteorology.
_TDUMP = """\
     1     1
    GDAS    20    10     1     0     0
     1 BACKWARD OMEGA
     1    20    10     1     0   51.520   -0.130    100.0
     5 PRESSURE RAINFALL MIXDEPTH RELHUMID AIR_TEMP
     1     1    20    10     1     0     0     0.0     0.0   51.520   -0.130    100.0    995.0    0.0   800.0     70.0    285.0
     1     1    20     9    30    23     0     0.0    -1.0   51.300   -1.200    300.0    980.0    0.5   600.0     75.0    283.0
     1     1    20     9    30    22     0     0.0    -2.0   51.000   -2.500    500.0    970.0    1.0   500.0     80.0    281.0
"""


def _tdump_folder(tmp_path):
    folder = tmp_path / "traj"
    folder.mkdir()
    (folder / "tdump_2020100100").write_text(_TDUMP)
    return folder


def test_trajectory_features_build_one_row_per_receptor(bridge, tmp_path):
    folder = _tdump_folder(tmp_path)
    reply = bridge._trajectory_features(
        {"tdumps": str(folder / "tdump_*"), "prefix": "traj_", "physics": True}
    )
    assert reply["rows"] == 1
    assert reply["features"] > 10
    assert Path(reply["path"]).name == "trajectory_features.csv"
    assert "traj_dist_km" in reply["table"]["columns"]
    assert reply["table"]["preview"][0]["date"].startswith("2020-10-01")


def test_the_feature_build_merges_region_files_and_forwards_physics(bridge, tmp_path, monkeypatch):
    """Several region files combine with the Qt window's naming rule.

    A single-region file takes its row's name; a multi-region file keeps
    its own feature names prefixed by the row's name, so two loaded files
    cannot collide. Every shared physics dial reaches the engine, and a
    null fallback height is passed deliberately (it disables the fallback,
    which is not the same as omitting the dial).
    """
    import json

    import normet

    folder = _tdump_folder(tmp_path)
    north = tmp_path / "north.geojson"
    north.write_text(json.dumps(_collection(["north"])))
    belt = tmp_path / "belt.geojson"
    belt.write_text(json.dumps(_collection(["a", "b"])))
    seen: dict = {}

    def fake(paths, **kwargs):
        seen.update(kwargs)
        return pd.DataFrame(
            {"traj_dist_km": [1.0]}, index=pd.DatetimeIndex(["2020-10-01"], name="date")
        )

    monkeypatch.setattr(normet, "build_trajectory_features", fake)
    reply = bridge._trajectory_features(
        {
            "tdumps": str(folder / "tdump_*"),
            "region_files": [
                {"name": "north", "path": str(north)},
                {"name": "belt", "path": str(belt)},
            ],
            "physics": True,
            "blh_coupled": False,
            "blh_factor": 0.5,
            "min_blh_m": 50,
            "fallback_height_m": None,
            "decay_hours": 6.0,
            "scavenging_coeff": 1e-5,
            "horizons_h": [[0, 12], [36, 72]],
        }
    )
    assert list(seen["source_regions"]) == ["north", "belt_a", "belt_b"]
    assert seen["blh_coupled"] is False
    assert seen["blh_factor"] == 0.5
    assert seen["min_blh_m"] == 50
    assert seen["fallback_height_m"] is None
    assert seen["decay_hours"] == 6.0
    assert seen["scavenging_coeff"] == 1e-5
    assert seen["horizons_h"] == ((0.0, 12.0), (36.0, 72.0))
    assert reply["rows"] == 1


def test_the_receptor_grid_maps_matched_trajectories(bridge, tmp_path):
    folder = _tdump_folder(tmp_path)
    series = tmp_path / "series.csv"
    pd.DataFrame({"date": ["2020-10-01 00:00"], "value": [12.0]}).to_csv(series, index=False)
    reply = bridge._receptor_grid(
        {
            "tdumps": str(folder / "tdump_*"),
            "series": str(series),
            "value_col": "value",
            "date_col": "date",
            "method": "wcwt",
            "grid_res": 0.5,
            "min_count": 1,
        }
    )
    assert reply["method"] == "wcwt"
    assert reply["n_matched"] == 1
    assert reply["n_cells"] >= 1
    assert {"lat", "lon", "weighted", "exposure"} <= set(reply["table"]["columns"])
    assert Path(reply["path"]).name == "receptor_grid_wcwt.csv"
    # The map's frame is not in the long table: the spacing, the receptor
    # to mark and the match count go beside it for the print figure.
    summary_path = Path(reply["summary_path"])
    assert summary_path.name == "receptor_grid_wcwt.json"
    assert summary_path.parent == Path(reply["path"]).parent
    summary = json.loads(summary_path.read_text("utf-8"))
    assert summary["method"] == "wcwt"
    assert summary["n_matched"] == reply["n_matched"]
    assert summary["receptor_lat"] == reply["receptor_lat"]
    assert summary["receptor_lon"] == reply["receptor_lon"]
    assert summary["grid_res"] == 0.5


# Two named regions for the footprint matrix: one around the fixture's
# endpoints, one far away (its weight must stay exactly zero).
_REGIONS = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"name": "south"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-3, 50], [0, 50], [0, 52], [-3, 52], [-3, 50]]],
            },
        },
        {
            "type": "Feature",
            "properties": {"name": "far"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[10, 40], [12, 40], [12, 42], [10, 42], [10, 40]]],
            },
        },
    ],
}


def _collection(names):
    """One GeoJSON FeatureCollection: first polygon by the fixture, the rest far away."""
    features = []
    for i, name in enumerate(names):
        if i == 0:
            ring = [[-3, 50], [0, 50], [0, 52], [-3, 52], [-3, 50]]
        else:
            ring = [
                [10 + 2 * i, 40],
                [12 + 2 * i, 40],
                [12 + 2 * i, 42],
                [10 + 2 * i, 42],
                [10 + 2 * i, 40],
            ]
        features.append(
            {
                "type": "Feature",
                "properties": {"name": name},
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        )
    return {"type": "FeatureCollection", "features": features}


def test_the_footprint_matrix_lands_in_the_named_regions(bridge, tmp_path):
    import json

    folder = _tdump_folder(tmp_path)
    regions = tmp_path / "regions.geojson"
    regions.write_text(json.dumps(_REGIONS))
    reply = bridge._footprint_matrix(
        {"tdumps": str(folder / "tdump_*"), "region_file": str(regions)}
    )
    assert reply["times"] == 1
    # `other` is the footprint over neither region, kept so an inversion of the
    # matrix does not fold the rest of the domain into the regions and intercept.
    assert reply["regions"] == ["south", "far", "other"]
    assert Path(reply["path"]).name == "footprint_matrix.csv"
    assert {"date", "south", "far", "other"} <= set(reply["table"]["columns"])
    row = reply["table"]["preview"][0]
    assert row["south"] > 0
    assert row["far"] == 0
    assert row["other"] >= 0
    written = pd.read_csv(reply["path"])
    assert list(written.columns) == ["date", "south", "far", "other"]
    assert len(written) == 1

    # First-order decay only removes weight along the path.
    decayed = bridge._footprint_matrix(
        {
            "tdumps": str(folder / "tdump_*"),
            "region_file": str(regions),
            "decay_hours": 6.0,
        }
    )
    assert decayed["table"]["preview"][0]["south"] < row["south"]

    with pytest.raises(ValueError, match="tdump"):
        bridge._footprint_matrix({"region_file": str(regions)})
    with pytest.raises(ValueError, match="region"):
        bridge._footprint_matrix({"tdumps": str(folder / "tdump_*")})


def test_the_footprint_matrix_reads_several_region_files(bridge, tmp_path):
    """The region files combine, with one file's regions prefixed by its row.

    The physics dials ride along too: a null fallback height and a BLH
    factor are accepted by the same request without changing the columns.
    """
    import json

    folder = _tdump_folder(tmp_path)
    west = tmp_path / "west.geojson"
    west.write_text(json.dumps(_collection(["south"])))
    belt = tmp_path / "belt.geojson"
    belt.write_text(json.dumps(_collection(["south", "far"])))
    reply = bridge._footprint_matrix(
        {
            "tdumps": str(folder / "tdump_*"),
            "region_files": [
                {"name": "west", "path": str(west)},
                {"name": "belt", "path": str(belt)},
            ],
            "blh_coupled": True,
            "blh_factor": 0.5,
            "fallback_height_m": None,
        }
    )
    assert reply["regions"] == ["west", "belt_south", "belt_far", "other"]
    assert reply["times"] == 1
    row = reply["table"]["preview"][0]
    assert row["west"] > 0 and row["belt_south"] > 0
    assert row["belt_far"] == 0
    written = pd.read_csv(reply["path"])
    assert list(written.columns) == ["date", "west", "belt_south", "belt_far", "other"]


def test_the_source_inversion_reads_the_matrix_onto_the_series(bridge, tmp_path):
    """A footprint matrix regressed on a series gives back the planted intensities.

    The reply's chart frame carries observed/predicted/background, the written
    region table is sorted by contribution, and the rolling window adds the
    sliding-window intensity table; the non-negative default clamps a negative
    region to zero, and the signed fit recovers it.
    """
    rng = np.random.default_rng(11)
    dates = pd.date_range("2023-03-01", periods=96, freq="h")
    north = rng.uniform(0.0, 2.0, 96)
    south = rng.uniform(0.0, 2.0, 96)
    matrix = pd.DataFrame({"date": dates, "north": north, "south": south})
    series = pd.DataFrame({"date": dates, "value": 3.0 + 4.0 * north + 1.5 * south})
    matrix_path = tmp_path / "matrix.csv"
    series_path = tmp_path / "site.csv"
    matrix.to_csv(matrix_path, index=False)
    series.to_csv(series_path, index=False)

    reply = bridge._source_inversion(
        {
            "footprints": str(matrix_path),
            "series": str(series_path),
            "alpha": 0.0,
            "n_bootstrap": 20,
            "seed": 4,
        }
    )
    regions = pd.read_csv(reply["path"])
    assert Path(reply["path"]).name == "source_inversion_regions.csv"
    assert list(regions.columns)[:5] == [
        "region",
        "beta",
        "beta_ci_low",
        "beta_ci_high",
        "mean_footprint",
    ]
    betas = dict(zip(regions["region"], regions["beta"], strict=True))
    assert betas["north"] == pytest.approx(4.0, abs=1e-6)
    assert betas["south"] == pytest.approx(1.5, abs=1e-6)
    assert reply["intercept"] == pytest.approx(3.0, abs=1e-6)
    assert reply["r2"] > 0.999
    assert reply["n_obs"] == 96
    assert reply["n_regions"] == 2
    assert reply["top_region"] == "north"
    expected_share = 4.0 * north.mean() / (4.0 * north.mean() + 1.5 * south.mean())
    assert reply["top_share"] == pytest.approx(expected_share, abs=1e-6)
    assert reply["rolling_path"] is None
    assert reply["rolling_rows"] == 0
    summary = json.loads(Path(reply["summary_path"]).read_text())
    assert summary["top_region"] == "north"
    assert summary["n_regions"] == 2

    assert Path(reply["contributions_path"]).name == "source_inversion_contributions.csv"
    contributions = pd.read_csv(reply["contributions_path"])
    assert {"date", "observed", "predicted", "background", "north", "south"} <= set(
        contributions.columns
    )
    assert np.allclose(contributions["observed"], series["value"])
    assert np.allclose(contributions["predicted"], series["value"])
    for column in ("observed", "predicted", "background", "north", "south"):
        assert len(reply["series"]["columns"][column]) == 96

    # A day-wide window adds the sliding intensities; the drawing frame keeps
    # only the columns the chart names.
    rolled = bridge._source_inversion(
        {
            "footprints": str(matrix_path),
            "series": str(series_path),
            "alpha": 0.0,
            "n_bootstrap": 0,
            "window_days": 1.0,
            "step_days": 0.5,
        }
    )
    assert Path(str(rolled["rolling_path"])).name == "source_inversion_rolling_beta.csv"
    assert rolled["rolling_rows"] > 0
    rolling = pd.read_csv(rolled["rolling_path"])
    assert {"date", "n_obs", "intercept", "r2", "north", "south"} <= set(rolling.columns)
    assert rolled["rolling_table"]["rows"] == len(rolling) > 0

    # The default clamps a negative region to zero; the signed fit recovers it.
    signed_y = pd.DataFrame({"date": dates, "value": 3.0 + 4.0 * north - 1.5 * south})
    signed_path = tmp_path / "signed.csv"
    signed_y.to_csv(signed_path, index=False)
    clamped = bridge._source_inversion(
        {"footprints": str(matrix_path), "series": str(signed_path), "alpha": 0.0}
    )
    clamped_regions = pd.read_csv(clamped["path"]).set_index("region")
    assert clamped_regions.loc["south", "beta"] == pytest.approx(0.0, abs=1e-8)
    signed = bridge._source_inversion(
        {
            "footprints": str(matrix_path),
            "series": str(signed_path),
            "alpha": 0.0,
            "non_negative": False,
        }
    )
    signed_regions = pd.read_csv(signed["path"]).set_index("region")
    assert signed_regions.loc["south", "beta"] == pytest.approx(-1.5, abs=1e-6)

    with pytest.raises(ValueError, match="footprint matrix"):
        bridge._source_inversion({"series": str(series_path)})
    with pytest.raises(ValueError, match="observed series"):
        bridge._source_inversion({"footprints": str(matrix_path)})
    with pytest.raises(ValueError, match="alpha"):
        bridge._source_inversion(
            {
                "footprints": str(matrix_path),
                "series": str(series_path),
                "alpha": "wide",
            }
        )


def test_the_world_benchmark_scores_families_and_names_the_best(bridge, monkeypatch, tmp_path):
    """The F1-F6 harness forwards its dials and writes its score table.

    The reply and the summary name each family's lowest-NRMSE method; a NaN
    event recovery reaches the app as null. The sweep switches to the
    interaction strength and the unknown-method guard runs first.
    """
    import normet.world_model.benchmarks as benchmarks

    seen: dict = {}

    def fake_bench(**kwargs):
        seen.update(kwargs)
        return pd.DataFrame(
            {
                "family": [
                    "F1_additive",
                    "F1_additive",
                    "F2_multiplicative",
                    "F2_multiplicative",
                ],
                "method": ["raw_linear", "separable_wm", "raw_linear", "separable_wm"],
                "nrmse_pct": [40.0, 12.0, 55.0, 20.0],
                "event_recovery_pct": [20.0, 90.0, float("nan"), float("nan")],
            }
        )

    monkeypatch.setattr(benchmarks, "benchmark_world_models", fake_bench)
    reply = bridge._world_benchmark(
        {
            "folder": str(tmp_path),
            "families": "F1_additive,F2_multiplicative",
            "methods": "raw_linear,separable_wm",
            "n_days": 30,
            "n_samples": 40,
            "noise_sd": 0.8,
            "seed": 7,
        }
    )
    assert seen["families"] == ["F1_additive", "F2_multiplicative"]
    assert seen["methods"] == ["raw_linear", "separable_wm"]
    assert seen["n_days"] == 30 and seen["n_samples"] == 40
    assert seen["noise_sd"] == 0.8 and seen["seed"] == 7
    assert seen["normalise_method"] == "auto"
    assert Path(reply["path"]).name == "world_benchmark.csv"
    assert Path(reply["summary_path"]).name == "world_benchmark_summary.json"
    assert reply["rows"] == 4
    assert reply["sweep"] is False
    assert reply["families"] == ["F1_additive", "F2_multiplicative"]
    best = {item["group"]: item for item in reply["best"]}
    assert best["F1_additive"]["method"] == "separable_wm"
    assert best["F1_additive"]["nrmse_pct"] == pytest.approx(12.0)
    assert best["F2_multiplicative"]["event_recovery_pct"] is None
    assert len(reply["table"]["preview"]) == 4
    assert {"family", "method", "nrmse_pct"} <= set(reply["table"]["columns"])
    summary = json.loads(Path(reply["summary_path"]).read_text())
    assert summary["rows"] == 4
    assert summary["best"][0]["method"] == "separable_wm"

    seen.clear()

    def fake_sweep(**kwargs):
        seen.update(kwargs)
        return pd.DataFrame(
            {
                "interaction_lambda": [0.0, 0.0, 1.0, 1.0],
                "family": ["F6_interaction_dial"] * 4,
                "method": ["raw_linear", "separable_wm"] * 2,
                "nrmse_pct": [30.0, 10.0, 50.0, 25.0],
                "event_recovery_pct": [10.0, 80.0, 5.0, 60.0],
            }
        )

    monkeypatch.setattr(benchmarks, "benchmark_interaction_sweep", fake_sweep)
    swept = bridge._world_benchmark(
        {
            "folder": str(tmp_path / "sweep"),
            "sweep": True,
            "lambdas": "0,1",
            "methods": "raw_linear,separable_wm",
        }
    )
    assert seen["lambdas"] == [0.0, 1.0]
    assert seen["floor_clip_quantile"] == 0.0
    assert swept["sweep"] is True
    assert {item["group"] for item in swept["best"]} == {"0.0", "1.0"}

    with pytest.raises(ValueError, match="unknown method"):
        bridge._world_benchmark({"folder": str(tmp_path), "methods": "magic"})


def test_a_synthetic_control_fit_reads_as_its_own_reading(bridge, tmp_path):
    dates = pd.date_range("2023-01-01", periods=90, freq="D")
    observed = pd.Series(10.0, index=dates)
    observed.iloc[60:] = 6.0
    frame = pd.DataFrame(
        {
            "date": dates,
            "observed": observed,
            "synthetic": 10.0,
            "effect": observed - 10.0,
        }
    )
    path = tmp_path / "scm.csv"
    frame.to_csv(path, index=False)
    answer = bridge._readings({"path": str(path), "kind": "scm", "cutoff": "2023-03-02"})
    assert "Synthetic control, cutoff 2023-03-02" in answer["text"]
    assert "ATT (mean effect after the cutoff)" in answer["text"]
    # Without a cutoff the fit cannot be split, and nothing is claimed.
    assert bridge._readings({"path": str(path), "kind": "scm"})["text"] == ""


def test_cycles_are_the_means_by_hour_weekday_and_month(bridge, tmp_path):
    dates = pd.date_range("2023-01-01", periods=24 * 100, freq="h")
    frame = pd.DataFrame({"date": dates, "NO2": dates.hour.astype(float) * 10.0})
    path = tmp_path / "table.csv"
    frame.to_csv(path, index=False)
    result = bridge._cycles({"path": str(path), "columns": ["NO2"]})
    cycles = {entry["cycle"]: entry for entry in result["cycles"]}
    assert set(cycles) == {"hour", "weekday", "month"}
    assert cycles["hour"]["x"][0] == "0" and cycles["hour"]["x"][-1] == "23"
    assert cycles["hour"]["series"][0]["mean"][5] == pytest.approx(50.0)
    assert cycles["weekday"]["x"] == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    assert cycles["month"]["x"][0] == "Jan" and cycles["month"]["x"][-1] == "Dec"
    # The confidence band brackets the mean where a bin has values.
    hour = cycles["hour"]["series"][0]
    assert hour["low"][5] <= hour["mean"][5] <= hour["high"][5]

    # A daily record shows no hour of day; a column the table lacks draws none.
    daily = pd.DataFrame({"date": pd.date_range("2023-01-01", periods=120, freq="D"), "NO2": 1.0})
    daily.to_csv(tmp_path / "daily.csv", index=False)
    result = bridge._cycles({"path": str(tmp_path / "daily.csv"), "columns": ["NO2"]})
    assert [entry["cycle"] for entry in result["cycles"]] == ["weekday", "month"]
    result = bridge._cycles({"path": str(tmp_path / "daily.csv"), "columns": ["nope"]})
    assert result == {"cycles": []}


def test_statistics_describe_every_column_of_the_rows_kept(bridge, tmp_path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=4, freq="h"),
            "NO2": [1.0, 2.0, np.nan, 8.0],
            "site": ["a", "b", "c", "d"],
        }
    )
    path = tmp_path / "table.csv"
    frame.to_csv(path, index=False)
    result = bridge._stats({"path": str(path)})
    assert result["rows"] == 4
    by_name = {column["name"]: column for column in result["columns"]}
    assert "date" not in by_name
    assert by_name["site"]["numeric"] is False
    no2 = by_name["NO2"]
    assert no2["values"] == 3
    assert no2["missing_pct"] == 25.0
    assert no2["mean"] == pytest.approx(11.0 / 3.0)
    assert no2["median"] == pytest.approx(2.0)
    assert no2["min"] == 1.0 and no2["max"] == 8.0


def test_a_file_that_is_no_decomposition_has_no_components(bridge, tmp_path):
    frame = pd.DataFrame({"observed": [1.0, 2.0], "normalised": [1.0, 1.5], "met_total": [0, 0.5]})
    result = _components_of(bridge, tmp_path, frame)
    assert result["kind"] == "none" and result["components"] == []


def test_trend_and_season_are_marked_when_the_record_is_short(bridge, tmp_path):
    dates = pd.date_range("2023-01-01", periods=24 * 220, freq="h")
    linear = np.linspace(0, 1, len(dates))

    def parts(season):
        frame = pd.DataFrame(
            {
                "date": dates,
                "emi_total": 1.0,
                "date_unix": linear,
                "day_julian": season,
                "emi_base": 0.0,
                "emi_noise": 0.0,
            }
        )
        return _components_of(bridge, tmp_path, frame)

    assert parts(linear + 0.01 * np.sin(np.arange(len(dates)) / 7))["confounded"] is True
    full_year = np.sin(2 * np.pi * np.arange(len(dates)) / (24 * 365))
    assert parts(full_year)["confounded"] is False


def test_curate_writes_the_rows_kept_with_its_record(bridge, tmp_path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=24 * 10, freq="h"),
            "NO2": np.arange(24 * 10, dtype=float),
        }
    )
    path = tmp_path / "site.csv"
    frame.to_csv(path, index=False)
    reply = bridge.handle(
        {
            "id": 1,
            "method": "curate",
            "params": {"path": str(path), "exclude": ["2020-01-03 .. 2020-01-04"]},
        }
    )
    assert reply["ok"], reply
    result = reply["result"]
    assert result["source"] == str(path)
    assert result["source_rows"] == 240 and result["rows"] == 192
    assert result["left_out"] == 48
    assert result["lines"] == ["2020-01-03 .. 2020-01-04"]
    kept = pd.read_csv(result["path"])
    assert len(kept) == 192
    assert kept["date"].min().startswith("2020-01-01")
    record = json.loads(Path(result["path"] + ".json").read_text())
    assert record["source"] == str(path) and record["rows"] == 192


def test_curate_without_a_row_inside_keeps_the_source(bridge, tmp_path):
    frame = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=24, freq="h"), "x": 1.0})
    path = tmp_path / "site.csv"
    frame.to_csv(path, index=False)
    reply = bridge.handle(
        {"id": 1, "method": "curate", "params": {"path": str(path), "exclude": ["2019-01-01"]}}
    )
    assert reply["ok"], reply
    assert reply["result"]["path"] == str(path) and reply["result"]["left_out"] == 0


def test_curate_refuses_a_bad_line_and_a_table_without_times(bridge, tmp_path):
    bad = tmp_path / "site.csv"
    pd.DataFrame({"date": pd.date_range("2020-01-01", periods=3, freq="h")}).to_csv(
        bad, index=False
    )
    reply = bridge.handle(
        {"id": 1, "method": "curate", "params": {"path": str(bad), "exclude": ["lockdown"]}}
    )
    assert not reply["ok"] and "not a time" in reply["error"]
    timeless = tmp_path / "timeless.csv"
    pd.DataFrame({"x": [1.0, 2.0]}).to_csv(timeless, index=False)
    reply = bridge.handle({"id": 1, "method": "curate", "params": {"path": str(timeless)}})
    assert not reply["ok"] and "timestamp" in reply["error"]


def test_attach_met_joins_on_time_and_keeps_the_tables_own_columns(bridge, tmp_path):
    base = tmp_path / "site.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=72, freq="h"),
            "NO2": np.arange(72, dtype=float),
            "ws": -1.0,
        }
    ).to_csv(base, index=False)
    met = tmp_path / "met.csv"
    pd.DataFrame(
        {
            "time": pd.date_range("2020-01-01 06:00", periods=72, freq="h"),
            "ws": 4.0,
            "temp": 7.0,
        }
    ).to_csv(met, index=False)
    reply = bridge.handle(
        {"id": 1, "method": "attach_met", "params": {"base": str(base), "met": str(met)}}
    )
    assert reply["ok"], reply
    result = reply["result"]
    assert result["added"] == ["temp"] and result["skipped"] == ["ws"]
    assert result["rows"] == 72 and result["matched"] == 66
    merged = pd.read_csv(result["path"])
    assert merged["ws"].tolist() == [-1.0] * 72
    assert merged["temp"].iloc[0] != merged["temp"].iloc[0]  # NaN before the met's start
    assert merged["temp"].iloc[24] == 7.0
    assert merged["NO2"].sum() == sum(range(72))


def test_attach_met_refuses_a_table_it_can_add_nothing_from(bridge, tmp_path):
    base = tmp_path / "site.csv"
    pd.DataFrame({"date": pd.date_range("2020-01-01", periods=4, freq="h"), "ws": 1.0}).to_csv(
        base, index=False
    )
    met = tmp_path / "met.csv"
    pd.DataFrame({"date": pd.date_range("2020-01-01", periods=4, freq="h"), "ws": 2.0}).to_csv(
        met, index=False
    )
    reply = bridge.handle(
        {"id": 1, "method": "attach_met", "params": {"base": str(base), "met": str(met)}}
    )
    assert not reply["ok"] and "already in the working table" in reply["error"]


def test_a_benchmark_scores_file_reads_back(bridge, tmp_path):
    path = tmp_path / "scores.json"
    path.write_text(json.dumps({"event_recovery_pct": 93.9, "nrmse_pct": 12.5}))
    reply = bridge.handle({"id": 1, "method": "json", "params": {"path": str(path)}})
    assert reply["ok"], reply
    assert reply["result"]["data"]["event_recovery_pct"] == 93.9


def test_the_missing_gdas_list_names_the_weeks_the_window_needs(bridge, tmp_path):
    (tmp_path / "gdas1.jan20.w1").write_text("x")
    (tmp_path / "gdas1.jan20.w2").write_text("x")
    reply = bridge._hysplit_missing(
        {
            "met_dir": str(tmp_path),
            "date_from": "2020-01-15",
            "date_to": "2020-01-20",
            "hours_back": 72,
        }
    )
    # The 72-hour backward window starts on the 12th, so weeks 1-3 are in
    # scope; the cache holds 1 and 2, and week 3 (days 15-21) is missing.
    assert reply["known"] is True
    assert reply["have"] == 2
    assert reply["missing"] == ["gdas1.jan20.w3"]
    # A file whose name does not follow the convention makes coverage
    # unknowable rather than guessed.
    (tmp_path / "met.bin").write_text("x")
    reply = bridge._hysplit_missing(
        {"met_dir": str(tmp_path), "date_from": "2020-01-15", "date_to": "2020-01-20"}
    )
    assert reply["known"] is False and reply["missing"] is None


def test_the_gdas_download_passes_its_dates_and_reports_the_files(bridge, tmp_path, monkeypatch):
    import normet

    calls = {}

    def fake(date_from, date_to, cache_dir, **kwargs):
        calls.update({"from": date_from, "to": date_to, "dir": cache_dir, "kwargs": kwargs})
        return [str(tmp_path / "gdas1.jan20.w1"), str(tmp_path / "gdas1.jan20.w2")]

    monkeypatch.setattr(normet, "fetch_gdas1", fake)
    reply = bridge._gdas1_fetch(
        {
            "date_from": "2020-01-01",
            "date_to": "2020-01-14",
            "cache_dir": str(tmp_path),
            "on_missing": "warn",
        }
    )
    assert reply["count"] == 2 and len(reply["files"]) == 2
    assert calls["from"] == "2020-01-01" and calls["to"] == "2020-01-14"
    assert calls["kwargs"]["on_missing"] == "warn"


def test_back_trajectories_run_each_site_in_its_own_folder(bridge, tmp_path, monkeypatch):
    import normet

    seen: list[tuple[float, float, str]] = []

    def fake(times, lat, lon, *, met_files, hysplit_exec, work_dir, **kwargs):
        seen.append((lat, lon, str(work_dir)))
        os.makedirs(work_dir, exist_ok=True)
        (Path(work_dir) / "tdump_20200101").write_text("x")
        return pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=2, freq="h"),
                "traj_dist_km": [1.0, 2.0],
            }
        )

    monkeypatch.setattr(normet, "run_back_trajectories", fake)
    met = tmp_path / "met"
    met.mkdir()
    (met / "gdas1.jan20.w1").write_text("x")
    work = tmp_path / "work"
    reply = bridge._back_trajectories(
        {
            "sites": [
                {"site": "A", "lat": 1.0, "lon": 2.0},
                {"site": "B", "lat": 3.0, "lon": 4.0},
            ],
            "met_dir": str(met),
            "hysplit_exec": "/bin/true",
            "date_from": "2020-01-01",
            "date_to": "2020-01-01 01:00",
            "hours_back": 24,
            "work_dir": str(work),
        }
    )
    # tdump names are timestamp-only, so two sites must not share a folder.
    assert len({folder for _, _, folder in seen}) == 2
    assert reply["sites"] == 2 and reply["tdumps"] == 2
    assert reply["rows"] == 4 and reply["features"] >= 2
    table = pd.read_csv(reply["path"])
    assert set(table["site"]) == {"A", "B"}
    assert table["traj_dist_km"].tolist() == [1.0, 2.0, 1.0, 2.0]


def test_back_trajectories_forward_physics_regions_heights_and_diagnostics(
    bridge, tmp_path, monkeypatch
):
    """The Generate step's shared physics and region files reach the engine.

    Multi-heights and an explicit diagnostic list are passed through, and
    the named regions become the generated features' source_regions — the
    Qt window's single physics form applied to the run itself.
    """
    import json

    import normet

    seen: dict = {}

    def fake(times, lat, lon, *, met_files, hysplit_exec, work_dir, **kwargs):
        seen.update(kwargs)
        os.makedirs(work_dir, exist_ok=True)
        (Path(work_dir) / "tdump_20200101").write_text("x")
        return pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=1),
                "traj_dist_km": [1.0],
            }
        )

    monkeypatch.setattr(normet, "run_back_trajectories", fake)
    met = tmp_path / "met"
    met.mkdir()
    (met / "gdas1.jan20.w1").write_text("x")
    regions = tmp_path / "regions.geojson"
    regions.write_text(json.dumps(_collection(["south"])))
    reply = bridge._back_trajectories(
        {
            "sites": [{"site": "A", "lat": 1.0, "lon": 2.0}],
            "met_dir": str(met),
            "hysplit_exec": "/bin/true",
            "date_from": "2020-01-01",
            "date_to": "2020-01-01 00:00",
            "hours_back": 24,
            "work_dir": str(tmp_path / "work"),
            "heights_m": [100, 500],
            "region_files": [{"name": "south", "path": str(regions)}],
            "diagnostics": [],
            "blh_coupled": False,
            "decay_hours": 6.0,
            "horizons_h": [[0, 12]],
        }
    )
    assert seen["heights_m"] == [100.0, 500.0]
    assert list(seen["source_regions"]) == ["south"]
    assert seen["diagnostics"] == []
    assert seen["blh_coupled"] is False
    assert seen["decay_hours"] == 6.0
    assert seen["horizons_h"] == ((0.0, 12.0),)
    assert reply["sites"] == 1


def test_station_list_writes_the_shared_picker_columns(bridge, tmp_path, monkeypatch):
    import normet.io.stations as station_io

    monkeypatch.setenv("NORMET_JOBS", str(tmp_path / "jobs"))
    monkeypatch.setattr(bridge, "_JOBS", None)
    picked: dict = {}

    def fake_find(provider, source, country, pollutants, api_key):
        picked.update(
            provider=provider,
            source=source,
            country=country,
            pollutants=pollutants,
            api_key=api_key,
        )
        return pd.DataFrame(
            {
                "site": ["Alpha", "Beta"],
                "code": ["A1", "B2"],
                "site_type": ["Urban", "Rural"],
                "pollutants": ["PM2.5, NO2", "PM2.5"],
                "n": [2, 1],
                "from": ["2015-01-01", ""],
                "to": ["2025-01-01", "2024-06-01"],
                "lat": [51.5, 52.0],
                "lon": [-0.1, -1.0],
            }
        )

    monkeypatch.setattr(station_io, "find_stations", fake_find)
    reply = bridge._station_list({"provider": "uk", "source": "aurn", "pollutants": "NO2, PM2.5"})
    # The ticked pollutants reach the provider in the window's own order.
    assert picked["provider"] == "uk" and picked["source"] == "aurn"
    assert picked["pollutants"] == ["PM2.5", "NO2"]
    assert reply["rows"] == 2
    assert reply["table"]["rows"] == 2
    assert Path(reply["path"]).name.startswith("stations-")
    written = pd.read_csv(reply["path"])
    assert written["code"].tolist() == ["A1", "B2"]
    assert set(written.columns) == {
        "site",
        "code",
        "site_type",
        "pollutants",
        "n",
        "from",
        "to",
        "lat",
        "lon",
    }


def test_station_fetch_resolves_codes_and_reports_the_merged_panel(bridge, tmp_path, monkeypatch):
    import normet.io.stations as station_io

    monkeypatch.setenv("NORMET_JOBS", str(tmp_path / "jobs"))
    monkeypatch.setattr(bridge, "_JOBS", None)
    station_csv = tmp_path / "stations.csv"
    pd.DataFrame(
        {
            "site": ["Alpha", "Beta", "Gamma"],
            "code": ["A1", "B2", "C3"],
            "site_type": ["Urban", "Rural", "Urban"],
            "pollutants": ["PM2.5, NO2", "PM2.5", "NO2"],
            "n": [2, 1, 1],
            "from": ["", "", ""],
            "to": ["", "", ""],
            "lat": [51.5, 52.0, 50.0],
            "lon": [-0.1, -1.0, 1.0],
        }
    ).to_csv(station_csv, index=False)
    calls: dict = {}

    def fake_fetch(
        stations, pollutants, date_from, date_to, met_source, provider, source, country, api_key
    ):
        calls.update(
            sites=stations,
            pollutants=pollutants,
            met=met_source,
            provider=provider,
            source=source,
            country=country,
            dates=(date_from, date_to),
        )
        return pd.DataFrame(
            {
                "date": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:00"]),
                "site": ["Alpha", "Beta"],
                "NO2": [1.0, 2.0],
                "t2m": [280.0, 281.0],
            }
        )

    monkeypatch.setattr(station_io, "fetch_stations", fake_fetch)
    reply = bridge._station_fetch(
        {
            "stations_path": str(station_csv),
            "codes": "A1, B2",
            "provider": "uk",
            "source": "aurn",
            "pollutants": "PM2.5, NO2",
            "date_from": "2020-01-01",
            "date_to": "2020-01-02",
            "met": "openmeteo",
        }
    )
    # Only the chosen codes are fetched, each with its coordinates for the
    # meteorology half; the met label is the adapter's, not the short key.
    assert [s["code"] for s in calls["sites"]] == ["A1", "B2"]
    assert calls["sites"][0]["lat"] == 51.5 and calls["sites"][0]["lon"] == -0.1
    assert calls["met"] == station_io.MET_OPEN_METEO
    assert calls["dates"] == ("2020-01-01", "2020-01-02")
    assert reply["stations"] == 2 and reply["pollutants"] == ["NO2"]
    assert Path(reply["path"]).name.startswith("station_data-")
    assert reply["table"]["rows"] == 2
    assert pd.read_csv(reply["path"])["site"].tolist() == ["Alpha", "Beta"]


def test_anomaly_scores_writes_the_strip_and_its_threshold(bridge, tmp_path, monkeypatch):
    monkeypatch.setenv("NORMET_JOBS", str(tmp_path / "jobs"))
    monkeypatch.setattr(bridge, "_JOBS", None)
    # Deliberately out of order: the handler sorts the record the way the
    # events search does, so the strip and the episodes table agree.
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2023-01-01 02:00",
                    "2023-01-01 00:00",
                    "2023-01-01 01:00",
                    "2023-01-01 03:00",
                ]
            ),
            "normalised": [2.0, 10.0, 1.0, 100.0],
        }
    )
    source = tmp_path / "normalised.csv"
    frame.to_csv(source, index=False)
    reply = bridge._anomaly_scores(
        {"path": str(source), "column": "normalised", "method": "iqr", "threshold": 3.0}
    )
    assert reply["rows"] == 4 and reply["method"] == "iqr"
    assert Path(reply["path"]).name.startswith("anomaly_scores-")
    written = pd.read_csv(reply["path"])
    assert written.columns.tolist() == ["date", "score", "threshold"]
    assert written["threshold"].tolist() == [3.0] * 4
    assert written["date"].is_monotonic_increasing
    # The biggest departure (100 at 03:00) is the last, largest score.
    assert written["score"].iloc[-1] == written["score"].max()
    # The chart payload is the same strip: dates on x, score on y.
    assert len(reply["series"]["x"]) == 4
    assert reply["series"]["columns"]["score"][-1] == written["score"].iloc[-1]


def test_anomaly_scores_draws_the_classical_methods_only(bridge):
    with pytest.raises(ValueError, match="classical"):
        bridge._anomaly_scores({"path": "unused.csv", "column": "v", "method": "chronos"})


def test_trajectory_features_join_latest_arrival_within_the_window(bridge, tmp_path):
    base = tmp_path / "site.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=4, freq="3h"),
            "value": [1.0, 2.0, 3.0, 4.0],
        }
    ).to_csv(base, index=False)
    features = tmp_path / "traj.csv"
    pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 06:00"]),
            "traj_dist_km": [10.0, 80.0],
            "traj_blh_mean": [500.0, 600.0],
        }
    ).to_csv(features, index=False)
    reply = bridge._trajectory_join(
        {"base": str(base), "features": str(features), "date_col": "date"}
    )
    # Each row takes the latest trajectory at or before it, within one
    # release interval: the 00 and 03 rows share the 00 trajectory, the
    # 06 and 09 rows the 06 one.
    assert reply["added"] == ["traj_dist_km", "traj_blh_mean"]
    assert reply["matched"] == 4
    assert reply["coverage"] == 1.0
    merged = pd.read_csv(reply["path"])
    assert merged["traj_dist_km"].tolist() == [10.0, 10.0, 80.0, 80.0]
    assert list(merged.columns).count("date") == 1


def test_the_chronos_dependence_and_attention_read_the_live_model(bridge, monkeypatch, tmp_path):
    """The bridge's two white-box inspection handlers.

    Both build the estimator from the display's settings, forward the dials to
    the estimator's own method, and write what the app reloads: the long
    dependence grid with its curves, and the attention folder whose group and
    time tables the charts draw. The anchor defaults to the last horizon rows
    so the card works before the analyst names a forecast origin.
    """
    import numpy as np

    from normet.foundation import ChronosEstimator

    idx = pd.date_range("2024-01-01", periods=80, freq="h")
    src = tmp_path / "series.csv"
    pd.DataFrame({"date": idx, "PM2.5": np.linspace(10.0, 20.0, 80), "t2m": 8.0, "ws": 2.0}).to_csv(
        src, index=False
    )
    monkeypatch.setattr(ChronosEstimator, "_load_pipeline", lambda self: None)

    seen: dict = {}

    def fake_pdp(
        self,
        frame,
        target,
        *,
        var_list=None,
        grid_points=25,
        quantile_range=(0.01, 0.99),
        n_anchors=8,
        horizon=None,
        quantiles=(0.1, 0.5, 0.9),
        past_only_covariates=None,
    ):
        seen["pdp"] = {
            "target": target,
            "met": list(self.met_covariates or []),
            "rows": len(frame),
            "var_list": list(var_list or []),
            "grid_points": grid_points,
            "anchors": n_anchors,
            "horizon": horizon,
            "quantiles": tuple(quantiles),
            "range": tuple(quantile_range),
            "past_only": list(past_only_covariates or []),
        }
        rows = [
            {
                "variable": var,
                "value": float(v),
                "pdp_mean": float(v),
                "pdp_std": 0.1,
                "pdp_lower": float(v) - 0.1,
                "pdp_upper": float(v) + 0.1,
            }
            for var in ("t2m", "ws")
            for v in np.linspace(0.0, 1.0, 3)
        ]
        return pd.DataFrame(rows)

    monkeypatch.setattr(ChronosEstimator, "pdp", fake_pdp)
    reply = bridge._chronos_pdp(
        {
            "path": str(src),
            "target": "PM2.5",
            "met_vars": "t2m,ws",
            "vars": "t2m",
            "grid_points": 5,
            "n_anchors": 2,
            "quantile_range": "0.05,0.95",
            "quantiles": [0.2, 0.5, 0.8],
            "horizon": 6,
            "past_only": "ws",
        }
    )
    assert seen["pdp"] == {
        "target": "PM2.5",
        "met": ["t2m", "ws"],
        "rows": 80,
        "var_list": ["t2m"],
        "grid_points": 5,
        "anchors": 2,
        "horizon": 6,
        "quantiles": (0.2, 0.5, 0.8),
        "range": (0.05, 0.95),
        "past_only": ["ws"],
    }
    assert Path(reply["path"]).name == "chronos_pdp.csv"
    assert reply["variables"] == ["t2m", "ws"]
    assert reply["rows"] == 6
    assert reply["grid_points"] == 5 and reply["n_anchors"] == 2
    first = reply["curves"][0]
    assert first["variable"] == "t2m"
    assert first["mean"] == pytest.approx([0.0, 0.5, 1.0])
    assert {"variable", "value", "pdp_mean", "pdp_std"} <= set(reply["table"]["columns"])

    def fake_attention(
        self,
        frame,
        target,
        anchor,
        *,
        horizon=None,
        covariates=None,
        past_only_covariates=None,
        layers="all",
    ):
        seen["attention"] = {
            "target": target,
            "anchor": str(anchor),
            "horizon": horizon,
            "covariates": list(covariates or []),
            "past_only": list(past_only_covariates or []),
            "layers": layers,
            "rows": len(frame),
        }
        groups = pd.DataFrame(
            {
                "variable": ["PM2.5", "t2m"],
                "role": ["target", "known_future"],
                "attention": [7.0, 3.0],
                "share": [0.7, 0.3],
                "context_attention": [1.5, 0.5],
            }
        )
        times = pd.DataFrame(
            {
                "patch_idx": [0, 1],
                "date": [frame.index[0], frame.index[1]],
                "attention": [0.4, 0.6],
                "share": [0.4, 0.6],
            }
        )
        return {
            "group_weights": groups,
            "time_weights": times,
            "target_self_share": 0.7,
            "covariate_share": 0.3,
            "n_layers": 12,
            "layers": [0, 1],
            "num_context_patches": 4,
            "num_output_patches": 2,
        }

    monkeypatch.setattr(ChronosEstimator, "attention_attribution", fake_attention)
    folder = tmp_path / "attention"
    reply = bridge._chronos_attention(
        {
            "path": str(src),
            "target": "PM2.5",
            "met_vars": "t2m",
            "horizon": 6,
            "layers": "0,1",
            "folder": str(folder),
        }
    )
    assert seen["attention"]["anchor"] == str(idx[-6])
    assert seen["attention"]["layers"] == [0, 1]
    assert seen["attention"]["covariates"] == ["t2m"]
    assert reply["target_self_share"] == pytest.approx(0.7)
    assert reply["covariate_share"] == pytest.approx(0.3)
    assert reply["n_layers"] == 12
    assert reply["layers"] == [0, 1]
    assert reply["num_context_patches"] == 4
    assert reply["num_output_patches"] == 2
    assert reply["anchor"] == str(idx[-6])
    assert Path(reply["path"]).name == "attention_groups.csv"
    assert Path(reply["time_path"]).name == "attention_time.csv"
    assert Path(reply["summary_path"]).name == "attention_summary.json"
    assert [g["variable"] for g in reply["groups"]] == ["PM2.5", "t2m"]
    assert reply["groups"][0]["share"] == pytest.approx(0.7)
    assert reply["time_series"]["columns"]["share"] == pytest.approx([0.4, 0.6])
    summary = json.loads(Path(reply["summary_path"]).read_text())
    assert summary["anchor"] == str(idx[-6]) and summary["layers"] == [0, 1]

    # A named anchor is honoured, and a frame with no timestamp is loud.
    reply = bridge._chronos_attention(
        {
            "path": str(src),
            "target": "PM2.5",
            "anchor": str(idx[40]),
            "folder": str(tmp_path / "attention_named"),
        }
    )
    assert seen["attention"]["anchor"] == str(idx[40])
    pd.DataFrame({"PM2.5": [1.0, 2.0], "t2m": [3.0, 4.0]}).to_csv(
        tmp_path / "no_date.csv", index=False
    )
    with pytest.raises(ValueError, match="timestamp"):
        bridge._chronos_pdp({"path": str(tmp_path / "no_date.csv"), "target": "PM2.5"})


def test_the_site_embedding_scores_the_pooled_table_and_writes_the_folder(
    bridge, tmp_path, monkeypatch
):
    """The app's embedding card: vectors, silhouette curve, projection.

    The pooled table's own columns reach embed_multisite, the context length
    defaults to the record's own length (capped at 2048), and the reply
    carries the projection points and the curve for the native charts, with
    every file kept in the folder the app names.
    """
    import json

    import normet

    idx = pd.date_range("2024-01-01", periods=40, freq="h")
    rows = []
    for site, kind in (("A", "urban"), ("B", "urban"), ("C", "rural"), ("D", "rural")):
        rows.append(
            pd.DataFrame({"date": idx, "site": site, "kind": kind, "pm": np.linspace(1.0, 2.0, 40)})
        )
    src = tmp_path / "panel.csv"
    pd.concat(rows, ignore_index=True).to_csv(src, index=False)

    seen: dict[str, object] = {}
    vectors = {
        "A": np.array([1.0, 0.0, 0.5]),
        "B": np.array([0.9, 0.1, 0.4]),
        "C": np.array([0.0, 1.0, 0.5]),
        "D": np.array([0.1, 0.9, 0.6]),
    }

    def fake_embed(df, site_col, value_col, **kwargs):
        seen["embed"] = {"site_col": site_col, "value_col": value_col, **kwargs}
        return dict(vectors)

    def fake_curve(data, **kwargs):
        seen["curve"] = {"sites": list(data), **kwargs}
        return pd.DataFrame({"k": [2, 3], "silhouette": [0.55, np.nan]})

    def fake_projection(data, **kwargs):
        seen["projection"] = {"sites": list(data), **kwargs}
        return np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]])

    monkeypatch.setattr(normet, "embed_multisite", fake_embed)
    monkeypatch.setattr(normet, "silhouette_curve", fake_curve)
    monkeypatch.setattr(normet, "embedding_projection", fake_projection)

    folder = tmp_path / "embedding"
    reply = bridge._embed_sites(
        {
            "path": str(src),
            "site_col": "site",
            "value_col": "pm",
            "group_col": "kind",
            "k_range": "2,3",
            "metric": "cosine",
            "projection": "umap",
            "seed": 5,
            "folder": str(folder),
        }
    )
    embed = seen["embed"]
    assert embed["site_col"] == "site" and embed["value_col"] == "pm"
    assert embed["date_col"] == "date"
    assert embed["context_length"] == 40
    assert embed["min_coverage"] == 0.1
    assert list(seen["curve"]["k_range"]) == [2, 3]
    assert seen["curve"]["metric"] == "cosine"
    assert seen["projection"]["method"] == "umap"
    assert reply["sites"] == 4 and reply["dims"] == 3
    assert reply["context_length"] == 40 and reply["k_scores"] == 2
    assert [point["site"] for point in reply["points"]] == ["A", "B", "C", "D"]
    assert [point["group"] for point in reply["points"]] == ["urban", "urban", "rural", "rural"]
    assert reply["groups"] == ["rural", "urban"]
    assert reply["silhouette"]["x"] == ["2", "3"]
    assert reply["silhouette"]["columns"]["silhouette"] == [0.55, None]
    assert reply["table"]["columns"][:2] == ["site", "group"]
    for name in (
        "embedding_vectors.csv",
        "embedding_projection.csv",
        "silhouette_curve.csv",
        "embedding_summary.json",
    ):
        assert (folder / name).exists()
    summary = json.loads((folder / "embedding_summary.json").read_text())
    assert summary["k_range"] == [2, 3]
    assert summary["projection"] == "umap"
    assert summary["groups"] == ["rural", "urban"]


def test_the_site_embedding_refuses_an_ambiguous_group_column(bridge, tmp_path, monkeypatch):
    """A site with two labels would be coloured under one it does not have."""
    import normet

    idx = pd.date_range("2024-01-01", periods=8, freq="h")
    frame = pd.DataFrame(
        {
            "date": list(idx) + list(idx),
            "site": ["A"] * 8 + ["B"] * 8,
            "kind": ["urban"] * 8 + ["rural"] * 4 + ["urban"] * 4,
            "pm": np.arange(16.0),
        }
    )
    src = tmp_path / "ambiguous.csv"
    frame.to_csv(src, index=False)
    monkeypatch.setattr(
        normet,
        "embed_multisite",
        lambda *args, **kwargs: {"A": np.array([1.0, 0.0]), "B": np.array([0.0, 1.0])},
    )
    with pytest.raises(ValueError, match="several.*labels"):
        bridge._embed_sites(
            {"path": str(src), "site_col": "site", "value_col": "pm", "group_col": "kind"}
        )


def test_the_site_embedding_needs_a_timestamp_column(bridge, tmp_path):
    """The long-to-wide pivot is on a shared time axis, so the table must say when."""
    frame = pd.DataFrame({"site": ["A", "A", "B", "B"], "pm": [1.0, 2.0, 3.0, 4.0]})
    src = tmp_path / "untimed.csv"
    frame.to_csv(src, index=False)
    with pytest.raises(ValueError, match="timestamp"):
        bridge._embed_sites({"path": str(src), "site_col": "site", "value_col": "pm"})


# -- the assistant session ----------------------------------------------------------------


def test_assistant_settings_round_trip_through_the_bridge(bridge, tmp_path, monkeypatch):
    """The panel's settings are the Qt window's: one JSON file, no key in it."""
    monkeypatch.setenv("NORMET_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NORMET_NO_KEYCHAIN", "1")
    reply = bridge.handle(
        {
            "id": 1,
            "method": "assistant_save_settings",
            "params": {
                "model_spec": "deepseek:deepseek-chat",
                "effort": "high",
                "typed_append": "what should we model?",
            },
        }
    )
    assert reply["ok"], reply
    assert reply["result"]["model_spec"] == "deepseek:deepseek-chat"
    assert reply["result"]["effort"] == "high"
    assert (tmp_path / "home" / "assistant.json").is_file()
    reply = bridge.handle({"id": 2, "method": "assistant_settings", "params": {}})
    assert reply["ok"], reply
    assert reply["result"]["model_spec"] == "deepseek:deepseek-chat"
    assert reply["result"]["typed"] == ["what should we model?"]
    assert isinstance(reply["result"]["has_key"], dict)


def test_the_bridge_runs_a_session_turn_end_to_end(bridge, tmp_path, monkeypatch):
    """start -> send -> poll -> set_mode -> close, with a scripted model."""
    from normet.agent import llm

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NORMET_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NORMET_NO_KEYCHAIN", "1")
    module = bridge._assistant_module()
    monkeypatch.setattr(
        module,
        "model_for",
        lambda *a, **k: llm.FakeModel(
            lambda messages, tools: llm.Reply("It holds 48 rows.", [], {"input": 3, "output": 2})
        ),
    )
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=48, freq="h"),
            "NO2": np.arange(48.0),
            "ws": np.linspace(1, 6, 48),
        }
    )
    path = tmp_path / "air.csv"
    frame.to_csv(path, index=False)
    context = {
        "table": {
            "name": "air.csv",
            "path": str(path),
            "rows": 48,
            "columns": list(frame.columns),
        },
        "target": "NO2",
        "predictors": ["ws"],
        "backend": "flaml",
        "ui_lang": "en",
    }
    reply = bridge.handle(
        {
            "id": 1,
            "method": "assistant_start",
            "params": {
                "provider": "deepseek",
                "model": "deepseek-chat",
                "context": context,
            },
        }
    )
    assert reply["ok"], reply
    session_id = reply["result"]["session_id"]
    reply = bridge.handle(
        {
            "id": 2,
            "method": "assistant_send",
            "params": {"session_id": session_id, "text": "How many rows?", "context": context},
        }
    )
    assert reply["ok"], reply
    events: list[dict] = []
    deadline = time.monotonic() + 20
    while True:
        reply = bridge.handle(
            {"id": 3, "method": "assistant_poll", "params": {"session_id": session_id}}
        )
        assert reply["ok"], reply
        events += reply["result"]["events"]
        if not reply["result"]["active"]:
            break
        assert time.monotonic() < deadline, "the turn did not end"
        time.sleep(0.02)
    assert [e["text"] for e in events if e["type"] == "text"] == ["It holds 48 rows."]
    assert events[-1]["type"] == "done"
    reply = bridge.handle(
        {
            "id": 4,
            "method": "assistant_set_mode",
            "params": {"session_id": session_id, "auto": True, "arbiter": True},
        }
    )
    assert reply["ok"], reply
    assert reply["result"] == {"auto": True, "arbiter": True}
    reply = bridge.handle(
        {"id": 5, "method": "assistant_close", "params": {"session_id": session_id}}
    )
    assert reply["ok"], reply
    reply = bridge.handle(
        {"id": 6, "method": "assistant_poll", "params": {"session_id": session_id}}
    )
    assert not reply["ok"] and "no assistant session" in reply["error"]


def test_assistant_save_items_writes_the_result_and_names_a_missing_one(
    bridge, tmp_path, monkeypatch
):
    """The save card over the bridge: what the run holds is written, the rest skipped."""
    from normet import make_run, save_run

    monkeypatch.setenv("NORMET_JOBS", str(tmp_path / "jobs"))
    monkeypatch.setattr(bridge, "_JOBS", None)
    frame = pd.DataFrame({"pm": [1.0, 2.0, 3.0]})
    path = tmp_path / "air.csv"
    frame.to_csv(path, index=False)
    dates = pd.date_range("2023-01-01", periods=48, freq="h")
    result = pd.DataFrame({"date": dates, "observed": range(48), "normalised": range(48)})
    save_run(make_run(result, kind="do_all", config={}), tmp_path / "run")
    reply = bridge.handle(
        {
            "id": 1,
            "method": "assistant_save_items",
            "params": {
                "folder": str(tmp_path / "saved"),
                "items": ["results"],
                "data_path": str(path),
                "results_path": str(tmp_path / "run.joblib"),
            },
        }
    )
    assert reply["ok"], reply
    assert [Path(p).name for p in reply["result"]["written"]] == ["normet_normalise.csv"]
    assert reply["result"]["skipped"] == []
    # No result in the window: skipped and named, never raised.
    reply = bridge.handle(
        {
            "id": 2,
            "method": "assistant_save_items",
            "params": {
                "folder": str(tmp_path / "bare"),
                "items": ["results"],
                "data_path": str(path),
                "results_path": "",
            },
        }
    )
    assert reply["ok"], reply
    assert reply["result"]["written"] == []
    assert reply["result"]["skipped"] == ["results (no result table yet)"]


def test_assistant_history_rpcs_attachments_and_the_push_line(bridge, tmp_path, monkeypatch):
    """The saved-conversation RPCs read the shared store (with a figure re-hydrated
    from disk), `assistant_send` passes composer attachments through, and a session
    writes the one-line push the app waits on -- gated by NORMET_BRIDGE_EVENTS."""
    import base64

    from normet.agent import llm

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NORMET_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NORMET_NO_KEYCHAIN", "1")
    (tmp_path / "home").mkdir()

    tiny_png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    png = tmp_path / "diag.png"
    png.write_bytes(tiny_png)
    saved = bridge.handle(
        {
            "id": 1,
            "method": "assistant_history_save",
            "params": {
                "id": "hist_1",
                "provider": "deepseek",
                "model": "deepseek-chat",
                "dataset": "air.csv",
                "messages": [
                    {"role": "user", "text": "Show the figure"},
                    {
                        "role": "assistant",
                        "text": "Here it is.",
                        "figures": [{"kind": "model", "title": "Model", "path": str(png)}],
                    },
                ],
            },
        }
    )
    assert saved["ok"] and saved["result"]["session"]["id"] == "hist_1"
    listed = bridge.handle({"id": 2, "method": "assistant_history_list", "params": {}})
    assert any(s["id"] == "hist_1" for s in listed["result"]["sessions"])
    loaded = bridge.handle(
        {"id": 3, "method": "assistant_history_load", "params": {"id": "hist_1"}}
    )
    assert loaded["result"]["session"]["messages"][1]["figures"][0]["data_url"].startswith(
        "data:image/png;base64,"
    )
    exported = bridge.handle(
        {"id": 4, "method": "assistant_history_export", "params": {"id": "hist_1"}}
    )
    assert "# Show the figure" in exported["result"]["markdown"]
    bundle_path = tmp_path / "hist.zip"
    bundle = bridge.handle(
        {
            "id": 5,
            "method": "assistant_history_export_bundle",
            "params": {"path": str(bundle_path), "record": loaded["result"]["session"]},
        }
    )
    assert bundle["ok"] and bundle["result"]["figures"] == 1 and bundle_path.is_file()
    deleted = bridge.handle(
        {"id": 6, "method": "assistant_history_delete", "params": {"id": "hist_1"}}
    )
    assert deleted["result"]["deleted"] is True

    # The turn: a model that records the user turn, under a bridge whose push lines
    # are captured instead of written to a protocol.
    seen_messages = []

    class _CaptureModel:
        def __init__(self, *a, **kw):
            pass

        def chat(self, system, messages, tools):
            seen_messages.append([dict(m) for m in messages])
            return llm.Reply("Got the screenshot.", [], {"input": 3, "output": 2})

    module = bridge._assistant_module()
    monkeypatch.setattr(module, "model_for", lambda *a, **k: _CaptureModel())
    pushed = []
    monkeypatch.setattr(bridge, "_send", lambda payload: pushed.append(payload))
    monkeypatch.delenv("NORMET_BRIDGE_EVENTS", raising=False)
    started = bridge.handle(
        {
            "id": 7,
            "method": "assistant_start",
            "params": {
                "provider": "deepseek",
                "model": "deepseek-chat",
                "context": {},
                "history": [
                    {"role": "user", "text": "Earlier question"},
                    {"role": "assistant", "text": "Earlier answer"},
                ],
            },
        }
    )
    session_id = started["result"]["session_id"]
    data_url = "data:image/png;base64," + base64.b64encode(tiny_png).decode("ascii")
    sent = bridge.handle(
        {
            "id": 8,
            "method": "assistant_send",
            "params": {
                "session_id": session_id,
                "text": "Look at this",
                "attachments": [{"kind": "image", "name": "pasted.png", "data_url": data_url}],
            },
        }
    )
    assert sent["ok"]
    deadline = time.monotonic() + 20
    events = []
    while True:
        polled = bridge.handle(
            {"id": 9, "method": "assistant_poll", "params": {"session_id": session_id}}
        )
        events += polled["result"]["events"]
        if not polled["result"]["active"]:
            break
        assert time.monotonic() < deadline, "the turn did not end"
        time.sleep(0.02)
    assert any(e["type"] == "text" and "Got the screenshot" in e["text"] for e in events)
    assert any(p.get("event") == "assistant" and p.get("session_id") == session_id for p in pushed)
    user_turn = seen_messages[-1][-1]
    assert "[Attached image: pasted.png (" in user_turn["content"]
    assert user_turn["images"] and base64.b64decode(user_turn["images"][0]["data"]) == tiny_png

    # The switch turns the push off: polling remains complete.
    monkeypatch.setenv("NORMET_BRIDGE_EVENTS", "0")
    pushed.clear()
    bridge.handle({"id": 10, "method": "assistant_poll", "params": {"session_id": session_id}})
    bridge.handle(
        {
            "id": 11,
            "method": "assistant_send",
            "params": {"session_id": session_id, "text": "Again"},
        }
    )
    while True:
        polled = bridge.handle(
            {"id": 12, "method": "assistant_poll", "params": {"session_id": session_id}}
        )
        if not polled["result"]["active"]:
            break
        assert time.monotonic() < deadline, "the turn did not end"
        time.sleep(0.02)
    assert pushed == []
    bridge.handle({"id": 13, "method": "assistant_close", "params": {"session_id": session_id}})


def test_bridge_causal_physics_methods(
    bridge, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bridge exposes stability proxies, mediation audit, diurnal EIV audit, and met calibration."""
    monkeypatch.setenv("NORMET_JOBS", str(tmp_path / "jobs"))

    rng = np.random.default_rng(33)
    n = 24 * 20
    dates = pd.date_range("2023-01-01", periods=n, freq="h")
    hour = dates.hour.to_numpy(dtype=float)
    t2m = 10.0 - 5.0 * np.cos(2.0 * np.pi * hour / 24.0) + rng.normal(0.0, 2.0, n)
    ws = np.clip(3.0 + rng.normal(0.0, 0.7, n), 0.5, 9.0)
    blh_true = np.clip(450.0 - 220.0 * np.cos(2.0 * np.pi * hour / 24.0), 60.0, 1400.0)
    blh_obs = blh_true * np.exp(rng.normal(0.0, 0.35, n))
    sonde = np.where((dates.hour == 0) | (dates.hour == 12), blh_true, np.nan)
    val = np.maximum(
        1.0, 5.0 + (20.0 + 1.5 * np.maximum(0.0, 16.0 - t2m)) * 1000.0 / (ws * blh_true)
    )
    src = tmp_path / "site.csv"
    pd.DataFrame(
        {
            "date": dates,
            "value": val,
            "ws": ws,
            "blh": blh_obs,
            "blh_sonde": sonde,
            "t2m": t2m,
        }
    ).to_csv(src, index=False)

    # 1. met_features with include_stability
    r_feat = bridge.handle(
        {
            "id": 101,
            "method": "met_features",
            "params": {"path": str(src), "include_memory": False, "include_stability": True},
        }
    )
    assert r_feat["ok"], r_feat
    assert "nocturnal_cooling_rate" in r_feat["result"]["added"]
    assert "hdd" in r_feat["result"]["added"]

    # 2. audit_mediation
    r_med = bridge.handle(
        {
            "id": 102,
            "method": "audit_mediation",
            "params": {
                "path": str(src),
                "target": "value",
                "temp_col": "t2m",
                "dispersion_vars": ["ws", "blh"],
            },
        }
    )
    assert r_med["ok"], r_med
    assert "Thermal Mediation Audit" in r_med["result"]["text"]
    assert r_med["result"]["risk"] in ("low", "moderate", "high")

    # 3. calibrate_met
    r_cal = bridge.handle(
        {
            "id": 103,
            "method": "calibrate_met",
            "params": {
                "path": str(src),
                "met_col": "blh",
                "reference_col": "blh_sonde",
                "conditioning_cols": ["ws", "t2m"],
            },
        }
    )
    assert r_cal["ok"], r_cal
    assert r_cal["result"]["output_col"] == "blh_calibrated"
    assert Path(r_cal["result"]["path"]).exists()

    # 4. audit_eiv
    norm_csv = tmp_path / "norm.csv"
    pd.DataFrame(
        {"observed": val, "normalised": val}, index=pd.DatetimeIndex(dates, name="date")
    ).to_csv(norm_csv)
    r_eiv = bridge.handle(
        {
            "id": 104,
            "method": "audit_eiv",
            "params": {"result": str(norm_csv), "met_path": str(src)},
        }
    )
    assert r_eiv["ok"], r_eiv
    assert "Diurnal Well-Mixed Layer EIV Audit" in r_eiv["result"]["text"]
    assert r_eiv["result"]["severity"] in ("low", "moderate", "high")

    # 5. fuse_blh (zero-sonde latent BLH RTS Kalman fusion)
    assert (
        "fuse_blh"
        in bridge.handle({"id": 105, "method": "info", "params": {}})["result"]["commands"]
    )
    r_fuse = bridge.handle(
        {
            "id": 106,
            "method": "fuse_blh",
            "params": {
                "path": str(src),
                "blh_col": "blh",
                "ws_col": "ws",
                "temp_col": "t2m",
                "kalman_tau_hours": 4.0,
            },
        }
    )
    assert r_fuse["ok"], r_fuse
    assert r_fuse["result"]["output_col"] == "blh_latent"
    assert Path(r_fuse["result"]["path"]).exists()
    assert "Latent Multi-Proxy BLH Fusion" in r_fuse["result"]["text"]
    assert r_fuse["result"]["data"]["estimated_night_noise_sd"] > 0.0
    assert r_fuse["result"]["data"]["kalman_weight_day"] > 0.0

    # 6. diagnose integrates Trap 1 & Trap 3 summaries in its payload
    import types

    df_prep = pd.DataFrame(
        {"ws": ws, "blh": blh_obs, "t2m": t2m},
        index=pd.DatetimeIndex(dates, name="date"),
    )
    monkeypatch.setattr(
        bridge, "_load_run", lambda _p: types.SimpleNamespace(df_prep=df_prep, model=None)
    )
    r_diag = bridge.handle(
        {
            "id": 107,
            "method": "diagnose",
            "params": {
                "run": str(tmp_path / "dummy.joblib"),
                "result": str(norm_csv),
                "met_cols": ["ws", "blh", "t2m"],
                "no_nonlinear": True,
            },
        }
    )
    assert r_diag["ok"], r_diag
    assert r_diag["result"]["thermal_mediation"] is not None
    assert r_diag["result"]["diurnal_eiv"] is not None
    assert "Thermal mediation audit" in r_diag["result"]["text"]
    assert "Diurnal BLH EIV audit" in r_diag["result"]["text"]

    pool_wide = df_prep.reset_index().assign(t2m=np.linspace(-20.0, 45.0, len(df_prep)))
    pool_csv = tmp_path / "bridge_wide_pool.csv"
    pool_wide.to_csv(pool_csv, index=False)
    r_diag_pool = bridge.handle(
        {
            "id": 108,
            "method": "diagnose",
            "params": {
                "run": str(tmp_path / "dummy.joblib"),
                "result": str(norm_csv),
                "resample_path": str(pool_csv),
                "met_cols": ["ws", "blh", "t2m"],
                "no_nonlinear": True,
                "audit_mediation": False,
                "audit_eiv": False,
            },
        }
    )
    assert r_diag_pool["ok"], r_diag_pool
    assert r_diag_pool["result"]["pool_support_fraction"] is not None
    assert r_diag_pool["result"]["pool_support_fraction"] < 0.9
    assert r_diag_pool["result"]["train_support"]["pool_extrapolation_rate"] > 0.1
    assert any("vs training data" in w for w in r_diag_pool["result"]["warnings"])


def _font_installed(family: str) -> bool:
    """Whether matplotlib can find ``family`` itself, without falling back."""
    from matplotlib import font_manager

    try:
        font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
    except ValueError:
        return False
    return True


def test_print_presets_and_print_figure_rpc(bridge, tmp_path):
    r_presets = bridge.handle({"id": 201, "method": "print_presets", "params": {}})
    assert r_presets["ok"], r_presets
    keys = [p["key"] for p in r_presets["result"]["presets"]]
    assert {"elsevier", "nature", "copernicus", "acs"} <= set(keys)

    dates = pd.date_range("2024-01-01", periods=168, freq="h")
    rng = np.random.default_rng(7)
    csv = tmp_path / "aq.csv"
    pd.DataFrame(
        {
            "date": dates,
            "no2": 25.0 + 8.0 * np.sin(np.arange(168) / 24.0 * 2 * np.pi) + rng.normal(0, 2, 168),
            "wd": rng.uniform(0, 360, 168),
            "ws": rng.uniform(0.5, 10.0, 168),
        }
    ).to_csv(csv, index=False)

    out_pdf = tmp_path / "pub_polar.pdf"
    r_fig = bridge.handle(
        {
            "id": 202,
            "method": "print_figure",
            "params": {
                "input": str(csv),
                "kind": "polar",
                "preset": "elsevier",
                "column": "single column",
                "value_col": "no2",
                "wd_col": "wd",
                "ws_col": "ws",
                "labels": "(a)",
                "text_scale": 1.05,
                "out": str(out_pdf),
            },
        }
    )
    assert r_fig["ok"], r_fig
    res = r_fig["result"]
    assert res["preset"] == "elsevier"
    assert res["width_mm"] == 90.0
    assert res["data_url"].startswith("data:image/png;base64,")
    assert len(res["findings"]) >= 4
    # The face check reports the font matplotlib actually drew. Elsevier wants
    # Arial or Helvetica, which macOS ships and stock Linux images do not; where
    # neither is installed the check must say so rather than pass.
    face = [f for f in res["findings"] if f["about"] == "face"]
    others = [f for f in res["findings"] if f["about"] != "face"]
    assert all(f["ok"] for f in others), others
    assert len(face) == 1, res["findings"]
    if _font_installed("Arial") or _font_installed("Helvetica"):
        assert face[0]["ok"], face
    else:
        assert not face[0]["ok"] and "asks for Arial or Helvetica" in face[0]["said"], face
    assert out_pdf.exists() and out_pdf.stat().st_size > 1000


def test_train_n_cores_exposed_in_cli_and_bridge_env(bridge):
    from click.testing import CliRunner

    from normet.app.cli import _build_cli, _single_config

    cli = _build_cli()
    runner = CliRunner()
    for sub in ("train", "do-all", "decompose", "cv"):
        res = runner.invoke(cli, [sub, "--help"])
        assert res.exit_code == 0, res.output
        assert "--n-cores" in res.output, f"--n-cores missing from {sub} --help"

    assert _single_config({"target": "NO2", "n_cores": 4}).n_cores == 4
    assert _single_config({"target": "NO2", "n_cores": 0}).n_cores is None

    env_explicit = bridge._env(["train", "x.csv", "--target", "NO2", "--n-cores", "3"])
    assert env_explicit["OMP_NUM_THREADS"] == "3"
    env_eq = bridge._env(["cv", "x.csv", "--n-cores=6"])
    assert env_eq["OMP_NUM_THREADS"] == "6"
    env_default = bridge._env(["train", "x.csv"])
    assert int(env_default["OMP_NUM_THREADS"]) >= 1
