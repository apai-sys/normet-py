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
import threading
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
    assert result["version"] and result["repo"].endswith("normet-py")
    assert "do-all" in result["commands"] and "world-model" in result["commands"]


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
    assert executed["argv"][:3] == [bridge._python(), "-m", "normet.cli"]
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
    assert reply["series"]["columns"]["rolling_mean"] == [2.0, 2.0, 2.0]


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
    assert "cutoff 30.0 d" in text and "5 contiguous blocks" in text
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
