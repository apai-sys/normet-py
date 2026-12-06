"""The native assistant's backend: the session over normet's engine, the cards, the
settings and the save card, without the app.

The Swift panel talks to `native-mac/bridge/normet_bridge.py`, whose
`assistant_*` methods hand a conversation to `native-mac/bridge/normet_assistant.py`.
These tests pin the half with no UI: the event shapes the panel applies, the
proposal's validation against the table, Full automatic's nudge, the job-backed
train/normalise/decompose readings, the save card's written/skipped, and that a
Stop ends the turn. They run anywhere (no macOS, no display); the Qt tests in
`test_assistant.py` cover the window's own assistant.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

BRIDGE = Path(__file__).resolve().parents[1] / "native-mac" / "bridge"


@pytest.fixture(scope="module")
def assistant():
    """The module from its file, once: a settings cache must not be doubled."""
    if str(BRIDGE) not in sys.path:
        sys.path.insert(0, str(BRIDGE))
    import normet_assistant

    return normet_assistant


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home of the test's own: settings, the Keychain (off) and the job stores."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NORMET_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NORMET_NO_KEYCHAIN", "1")
    (tmp_path / "home").mkdir()
    return tmp_path


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "air.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=48, freq="h"),
            "NO2": range(48),
            "ws": [1.0 + i / 100 for i in range(48)],
            "temp": [2.0 + i / 50 for i in range(48)],
        }
    ).to_csv(path, index=False)
    return path


def _ctx(table, **extra):
    frame = pd.read_csv(table)
    context = {
        "table": {
            "name": Path(table).name,
            "path": str(table),
            "rows": len(frame),
            "columns": list(frame.columns),
        },
        "target": "NO2",
        "predictors": ["ws"],
        "backend": "flaml",
        "ui_lang": "en",
    }
    context.update(extra)
    return context


class _Sink:
    """A session as the tools see it: the two switches, the event buffer and the few
    attributes the cards and the job steps touch. The real Session is exercised by
    the turn tests below; this keeps a card test to the card."""

    def __init__(self, auto=False, arbiter=False):
        self.auto = auto
        self.arbiter = arbiter
        self.events: list[dict] = []
        self._called: set = set()
        self._last_run = ""
        self._columns_cache = None
        self._saved = False

    def _emit(self, kind, **data):
        self.events.append({"type": kind, **data})

    def _publish(self, results, kind, bundle, extra):
        self.events.append(
            {"type": "results", "results": results, "kind": kind, "bundle": bundle or "", **extra}
        )

    def _cancelled(self):
        return False


def _drain(session, timeout=20.0):
    events = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        poll = session.poll()
        events.extend(poll["events"])
        if not poll["active"]:
            return events
        time.sleep(0.02)
    raise AssertionError("the turn did not end")


def _session(assistant, tools, ctx, auto=False, policy=None, monkeypatch=None):
    from normet.agent import llm

    if policy is not None:
        monkeypatch.setattr(assistant, "model_for", lambda *a, **k: llm.FakeModel(policy))
    return assistant.Session(
        "deepseek", "deepseek-chat", tools=tools, context=ctx, auto=auto
    )


# -- settings -----------------------------------------------------------------------------
def test_settings_round_trip_without_the_keychain(assistant, home):
    saved = assistant.update_settings(
        {
            "model_spec": "deepseek:deepseek-chat",
            "effort": "high",
            "effort_api": "low",
            "typed_append": "what should we model?",
            "text_zoom": 1.5,
            "save_folder": str(home / "saves"),
        }
    )
    assert saved["model_spec"] == "deepseek:deepseek-chat"
    assert saved["effort"] == "high" and saved["effort_api"] == "low"
    assert saved["typed"] == ["what should we model?"]
    assert saved["text_zoom"] == 1.5
    assert (home / "home" / "assistant.json").is_file()
    # A fresh read through the file gives the same choices; the same message
    # typed twice is kept once.
    assert assistant.update_settings({"typed_append": "what should we model?"})["typed"] == [
        "what should we model?"
    ]
    again = assistant.get_settings()
    assert again["model_spec"] == saved["model_spec"]
    assert again["save_folder"] == saved["save_folder"]


def test_a_named_server_is_stored_and_its_key_status_is_a_boolean(assistant, home):
    saved = assistant.update_settings(
        {
            "server_name": "llamacpp",
            "server_address": "http://127.0.0.1:8080/v1/",
            "server_needs_key": False,
        }
    )
    assert saved["servers"]["llamacpp"] == {
        "address": "http://127.0.0.1:8080/v1",
        "key": False,
    }
    assert saved["has_key"]["llamacpp"] is False
    from normet.agent import llm

    assert llm.provider_spec("llamacpp") is not None
    assistant.update_settings({"drop_server": "llamacpp"})
    assert "llamacpp" not in assistant.get_settings()["servers"]


# -- the suggestion and the state line ----------------------------------------------------
def test_the_next_message_is_split_off_and_the_partial_comment_hidden(assistant):
    text, said = assistant.split_next("Shall I train it?\n<!-- next: Yes, train it -->")
    assert text == "Shall I train it?" and said == "Yes, train it"
    assert assistant.split_next("No suggestion.") == ("No suggestion.", None)
    # While it is being written, the comment is kept off the panel whole or begun.
    assert assistant._visible_part("Done.\n<!-- next: Yes").strip() == "Done."
    assert assistant._visible_part("Done.\n<!-- next: Yes -->").strip() == "Done."


def test_the_state_line_and_the_chain_read_the_window(assistant, table):
    open_ctx = _ctx(table, run="/tmp/run.joblib", results="/tmp/normalised.csv")
    said = assistant.state_text(open_ctx)
    assert "table 'air.csv' (48 rows)" in said
    assert "target 'NO2'" in said and "run archive run.joblib" in said
    # Steps already shown by the window's own state count done.
    assert assistant.chain_left(open_ctx, {"inspect_data", "propose_setup"}) == [
        "decompose"
    ]
    assert assistant.chain_left(open_ctx, {"inspect_data", "propose_setup", "decompose"}) == []
    # With nothing trained yet, train and its followers are left.
    fresh = _ctx(table)
    assert assistant.chain_left(fresh, {"inspect_data", "propose_setup"}) == [
        "train",
        "normalise",
        "decompose",
    ]
    # Nothing open: nothing to work through.
    assert assistant.chain_left({"table": {}}, set()) == []
    nudge = assistant.nudge_text(["train", "normalise"], assistant.state_text(open_ctx))
    assert "Still to do, in order" in nudge and "the model: train" in nudge


def test_the_brief_expands_its_asked_paragraph_and_swaps_it_under_auto(assistant):
    """SYSTEM carries the `_ASKED` token, not the paragraph: expanded at import, and
    swapped for Full automatic's paragraph in `Session.system`."""
    assert "_ASKED" not in assistant.SYSTEM
    assert "stop and let the analyst answer" in assistant.SYSTEM
    session = assistant.Session("deepseek", "deepseek-chat", tools=object())
    assert "stop and let the analyst answer" in session.system
    session.set_mode(auto=True)
    assert "stop and let the analyst answer" not in session.system
    assert "Work the chain to its end" in session.system


# -- the cards ----------------------------------------------------------------------------
def _tools(assistant, roots):
    from normet.agent.tools import Tools

    return Tools(roots=[str(roots)])


def _card_tools(assistant, tools, ctx, sink):
    return {
        t.name: t for t in assistant.build_tools(tools, ctx, sink._publish, sink)
    }


def test_a_proposal_card_validates_the_table_and_shows_its_numbers(assistant, home, table):
    tools = _tools(assistant, home)
    ctx = _ctx(table)
    sink = _Sink()
    specs = _card_tools(assistant, tools, ctx, sink)
    with pytest.raises(ValueError, match="no column NO3"):
        specs["propose_setup"].fn(
            target="NO3", predictors=["ws"], reasons="x", confidence=0.5
        )
    with pytest.raises(ValueError, match="cannot also be a predictor"):
        specs["propose_setup"].fn(
            target="NO2", predictors=["NO2"], reasons="x", confidence=0.5
        )
    said = specs["propose_setup"].fn(
        target="NO2",
        predictors=["ws", "temp"],
        reasons="wind and temperature drive NO2",
        confidence=0.72,
    )
    assert "Apply ticks the set-up" in said
    proposal = next(e for e in sink.events if e["type"] == "proposal")
    assert proposal["factors"] == 2
    assert proposal["target"] == "NO2"
    assert proposal["predictors"] == ["ws", "temp"]
    assert proposal["confidence"] == "0.72"
    assert proposal["carried_out"] is False
    assert "bend" not in proposal
    # The session's context now carries the set-up.
    assert ctx["target"] == "NO2" and ctx["predictors"] == ["ws", "temp"]


def test_an_arbiter_shows_a_bend_only_where_the_context_supplies_one(
    assistant, home, table
):
    tools = _tools(assistant, home)
    ctx = _ctx(table, count_bend={"value": 3, "summary": "the window reads 3"})
    sink = _Sink(arbiter=True)
    specs = _card_tools(assistant, tools, ctx, sink)
    specs["propose_setup"].fn(
        target="NO2", predictors=["ws"], reasons="x", confidence=0.5
    )
    proposal = next(e for e in sink.events if e["type"] == "proposal")
    assert proposal["bend"] == 3 and "3" in proposal["bend_summary"]
    # Arbiter off, the supplied count is not shown.
    plain = _Sink()
    specs = _card_tools(assistant, tools, ctx, plain)
    specs["propose_setup"].fn(
        target="NO2", predictors=["ws"], reasons="x", confidence=0.5
    )
    event = next(e for e in plain.events if e["type"] == "proposal")
    assert "bend" not in event
    # Arbiter on with no reading in the context: none is invented.
    bare_ctx = _ctx(table)
    bare = _Sink(arbiter=True)
    specs = _card_tools(assistant, tools, bare_ctx, bare)
    specs["propose_setup"].fn(
        target="NO2", predictors=["ws"], reasons="x", confidence=0.5
    )
    event = next(e for e in bare.events if e["type"] == "proposal")
    assert "bend" not in event


def test_a_save_card_names_what_it_would_write_and_carries_out_under_auto(
    assistant, home, table
):
    tools = _tools(assistant, home)
    ctx = _ctx(table, run="/tmp/run.joblib")
    sink = _Sink()
    specs = _card_tools(assistant, tools, ctx, sink)
    with pytest.raises(ValueError, match="any of report, results, script, session"):
        specs["propose_save"].fn(items=["bogus"])
    said = specs["propose_save"].fn(
        items=["Results", "results", "report"], reasons="the fit is done"
    )
    assert "Save button" in said
    event = next(e for e in sink.events if e["type"] == "save")
    assert event["items"] == ["results", "report"]
    assert event["reasons"] == "the fit is done"
    assert event["results"] == "/tmp/run.joblib"
    assert "carried_out" not in event
    auto = _Sink(auto=True)
    specs = _card_tools(assistant, tools, ctx, auto)
    said = specs["propose_save"].fn(items=["results"])
    event = next(e for e in auto.events if e["type"] == "save")
    assert event["carried_out"] is True and event["auto_folder"]
    assert "full automatic is on" in said


def test_an_open_card_checks_the_file_and_carries_out_under_auto(
    assistant, home, table, tmp_path
):
    tools = _tools(assistant, home)
    sink = _Sink()
    specs = _card_tools(assistant, tools, _ctx(table), sink)
    with pytest.raises(ValueError, match="no such file"):
        specs["propose_open"].fn(path=str(tmp_path / "gone.joblib"))
    target = tmp_path / "run.joblib"
    target.write_bytes(b"x")
    said = specs["propose_open"].fn(path=str(target), reasons="the saved fit")
    assert "Open button" in said
    event = next(e for e in sink.events if e["type"] == "open")
    assert event["path"] == str(target) and event["reasons"] == "the saved fit"
    assert event["carried_out"] is False
    auto = _Sink(auto=True)
    specs = _card_tools(assistant, tools, _ctx(table), auto)
    specs["propose_open"].fn(path=str(target))
    event = next(e for e in auto.events if e["type"] == "open")
    assert event["carried_out"] is True


def test_a_reply_with_a_card_and_a_suggestion_streams_its_events(
    assistant, home, table, monkeypatch
):
    from normet.agent import llm

    turns = {"n": 0}

    def policy(messages, specs):
        turns["n"] += 1
        if turns["n"] == 1:
            return llm.Reply(
                "",
                [
                    llm.Call("c1", "inspect_data", {"target": "NO2"}),
                    llm.Call(
                        "c2",
                        "propose_setup",
                        {
                            "target": "NO2",
                            "predictors": ["ws", "temp"],
                            "reasons": "both drive NO2",
                            "confidence": 0.8,
                        },
                    ),
                ],
                {"input": 10, "output": 4},
            )
        return llm.Reply("The card is ready.\n<!-- next: train it -->", [], {})

    session = _session(
        assistant,
        _tools(assistant, home),
        _ctx(table),
        policy=policy,
        monkeypatch=monkeypatch,
    )
    session.send("What should we model?")
    events = _drain(session)
    kinds = [e["type"] for e in events]
    assert kinds[-1] == "done" and "proposal" in kinds and "suggestion" in kinds
    assert [e["text"] for e in events if e["type"] == "text"] == ["The card is ready."]
    assert any(e["type"] == "tool_result" and e["name"] == "inspect_data" for e in events)
    assert session.poll() == {"events": [], "active": False}


def test_the_reasoning_of_a_tool_round_is_carried_into_the_next(
    assistant, home, table, monkeypatch
):
    from normet.agent import llm

    seen = []

    def policy(messages, specs):
        seen.append([m for m in messages if m.get("role") == "assistant"])
        if len(seen) == 1:
            return llm.Reply(
                "",
                [llm.Call("c1", "inspect_data", {})],
                {},
                reasoning="the table's columns first",
            )
        return llm.Reply("Done.", [], {})

    session = _session(
        assistant,
        _tools(assistant, home),
        _ctx(table),
        policy=policy,
        monkeypatch=monkeypatch,
    )
    session.send("Look first.")
    _drain(session)
    assert len(seen) == 2
    assert seen[1][0]["reasoning"] == "the table's columns first"


def test_full_automatic_carries_the_set_up_out_and_nudges_the_chain(
    assistant, home, table, monkeypatch
):
    from normet.agent import llm

    turns = {"n": 0}

    def policy(messages, specs):
        turns["n"] += 1
        if turns["n"] == 1:
            return llm.Reply(
                "",
                [
                    llm.Call(
                        "c1",
                        "propose_setup",
                        {
                            "target": "NO2",
                            "predictors": ["ws"],
                            "reasons": "wind drives it",
                            "confidence": 0.9,
                        },
                    )
                ],
                {},
            )
        return llm.Reply("Paused.", [], {})

    session = _session(
        assistant,
        _tools(assistant, home),
        _ctx(table),
        auto=True,
        policy=policy,
        monkeypatch=monkeypatch,
    )
    session.send("Do the whole analysis.")
    events = _drain(session)
    proposal = next(e for e in events if e["type"] == "proposal")
    assert proposal["carried_out"] is True
    notes = [e["text"] for e in events if e["type"] == "note"]
    assert notes and "Full automatic: continuing" in notes[0]
    assert "train" in notes[0] and "normalise" in notes[0]
    # Two stalls with the same steps left and the turn is let end.
    assert len([n for n in notes if "continuing" in n]) == assistant.AUTO_STALLS


def test_an_empty_reply_says_why(assistant, home, table, monkeypatch):
    from normet.agent import llm

    def truncated(messages, specs):
        return llm.Reply("", [], {}, raw={"choices": [{"finish_reason": "length"}]})

    session = _session(
        assistant,
        _tools(assistant, home),
        _ctx(table),
        policy=truncated,
        monkeypatch=monkeypatch,
    )
    session.send("Hello?")
    error = next(e for e in _drain(session) if e["type"] == "error")
    assert error["text"].startswith("The model reached its output token limit")
    session = _session(
        assistant,
        _tools(assistant, home),
        _ctx(table),
        policy=lambda m, t: llm.Reply("", [], {}, raw={"stop_reason": "end_turn"}, reasoning="hm"),
        monkeypatch=monkeypatch,
    )
    session.send("Hello?")
    error = next(e for e in _drain(session) if e["type"] == "error")
    assert "only internal reasoning" in error["text"]


# -- the steps' jobs ----------------------------------------------------------------------
class _FakeStore:
    """The tool's job store: each submit writes what the engine's command would, so the
    tool's reading is the engine's real reading of a real file."""

    def __init__(self, folder, frames):
        self.folder = str(folder)
        self.home = str(folder)
        self.frames = frames
        self.calls: list[tuple[str, list[str]]] = []
        self.jobs: dict[str, dict] = {}

    def submit(self, kind, argv, label=""):
        job_id = f"job{len(self.calls) + 1}"
        self.calls.append((kind, list(argv)))
        folder = os.path.join(self.folder, job_id)
        os.makedirs(folder, exist_ok=True)
        if kind == "train":
            from normet import make_run, save_run

            run = make_run(
                self.frames["normalise"],
                kind="do_all",
                config={"target": "NO2", "covariates": ["ws"]},
            )
            save_run(run, os.path.join(folder, "run"))
        elif kind == "normalise":
            self.frames["normalise"].to_csv(
                os.path.join(folder, "normalised.csv"), index=False
            )
        elif kind == "decompose":
            self.frames["decompose"].to_csv(
                os.path.join(folder, "decomposition.csv"), index=False
            )
        self.jobs[job_id] = {
            "id": job_id,
            "kind": kind,
            "state": "done",
            "folder": folder,
            "files": [],
            "label": label,
            "argv": list(argv),
            "command": "normet " + " ".join(str(a) for a in argv),
        }
        return dict(self.jobs[job_id])

    def status(self, job_id):
        return dict(self.jobs[job_id])

    def text(self, job_id, name="stdout.txt", tail=None):
        return ""


def _job_tools(assistant, home, tmp_path):
    dates = pd.date_range("2023-01-01", periods=48, freq="h")
    frames = {
        "normalise": pd.DataFrame(
            {"date": dates, "observed": range(48), "normalised": range(48)}
        ),
        "decompose": pd.DataFrame(
            {"date": dates, "emi_total": range(48), "met_total": [0.5] * 48}
        ),
    }
    tools = _tools(assistant, home)
    tools.store = _FakeStore(tmp_path / "jobs", frames)
    return tools


def test_train_runs_the_engines_command_and_publishes_the_run(
    assistant, home, table, tmp_path
):
    tools = _job_tools(assistant, home, tmp_path)
    ctx = _ctx(table)
    sink = _Sink()
    specs = _card_tools(assistant, tools, ctx, sink)
    said = specs["train"].fn(split_method="ts", seed=7)
    kind, argv = tools.store.calls[0]
    assert kind == "train"
    assert argv[0] == "train" and "--target" in argv and "NO2" in argv
    assert "--covariates" in argv and "ws" in argv and "run" in argv
    assert "--split-method" in argv and "--seed" in argv
    assert "Run archive:" in said and "normalised" in said.lower()
    assert ctx["run"].endswith("run.joblib") and ctx["run"].startswith(str(tmp_path / "jobs"))
    published = next(e for e in sink.events if e["type"] == "results")
    assert published["results"] == ctx["run"] and published["kind"] == "run"
    assert published["data"] == str(table)


def test_normalise_needs_a_run_and_reads_what_the_job_wrote(assistant, home, table, tmp_path):
    tools = _job_tools(assistant, home, tmp_path)
    ctx = _ctx(table)
    sink = _Sink()
    specs = _card_tools(assistant, tools, ctx, sink)
    with pytest.raises(ValueError, match="train first"):
        specs["normalise"].fn()
    # Train first, then normalise the run it left.
    specs["train"].fn()
    said = specs["normalise"].fn()
    assert tools.store.calls[-1][0] == "normalise"
    assert "Normalised table:" in said and "Mean observed" in said
    assert any(e["type"] == "results" and e["kind"] == "normalise" for e in sink.events)


def test_decompose_reads_the_decomposition_it_wrote(assistant, home, table, tmp_path):
    tools = _job_tools(assistant, home, tmp_path)
    ctx = _ctx(table)
    sink = _Sink()
    specs = _card_tools(assistant, tools, ctx, sink)
    said = specs["decompose"].fn(method="emission")
    kind, argv = tools.store.calls[-1]
    assert kind == "decompose" and "--method" in argv and "emission" in argv
    assert "components" in said.lower()
    assert any(e["type"] == "results" and e["kind"] == "decompose" for e in sink.events)


# -- a stop -------------------------------------------------------------------------------
def test_a_stop_ends_the_turn_and_the_late_answer_is_not_shown(
    assistant, home, table, monkeypatch
):
    from normet.agent import llm

    entered, release = threading.Event(), threading.Event()

    def policy(messages, specs):
        entered.set()
        release.wait(10)
        return llm.Reply("A late answer.", [], {})

    session = _session(
        assistant,
        _tools(assistant, home),
        _ctx(table),
        policy=policy,
        monkeypatch=monkeypatch,
    )
    session.send("Think for a while.")
    assert entered.wait(10)
    assert session.cancel() == {"cancelled": True}
    release.set()
    events = _drain(session)
    texts = [e["text"] for e in events if e["type"] == "text"]
    assert any("(stopped by the analyst)" in t for t in texts)
    assert all("A late answer." not in t for t in texts)


# -- the save card ------------------------------------------------------------------------
def test_the_save_card_writes_what_it_holds_and_skips_the_rest(assistant, home, tmp_path):
    from normet import make_run, save_run

    dates = pd.date_range("2023-01-01", periods=48, freq="h")
    data = tmp_path / "air.csv"
    pd.DataFrame({"date": dates, "NO2": range(48), "ws": [1.0] * 48}).to_csv(
        data, index=False
    )
    result = pd.DataFrame({"date": dates, "observed": range(48), "normalised": range(48)})
    save_run(
        make_run(result, kind="do_all", config={"target": "NO2", "covariates": ["ws"]}),
        tmp_path / "run",
    )
    folder = tmp_path / "saved"
    jobs = [
        {
            "id": "2026-01-01-0000-abcd",
            "label": "do-all",
            "state": "done",
            "folder": str(tmp_path),
            "argv": ["do-all", str(data), "--target", "NO2", "--covariates", "ws"],
        }
    ]
    out = assistant.save_items(
        str(folder),
        ["results", "report", "script", "session", "nonsense"],
        data_path=str(data),
        results_path=str(tmp_path / "run.joblib"),
        jobs=jobs,
    )
    names = {Path(p).name for p in out["written"]}
    assert names == {
        "normet_normalise.csv",
        "normet_normalise_report.html",
        "normet_session.py",
        "normet_session.normet",
    }
    assert out["skipped"] == ["nonsense (not one of report, results, script, session)"]
    import joblib

    bundle = joblib.load(folder / "normet_session.normet")
    assert len(bundle["df_raw"]) == 48 and "normalise" in bundle["results"]
    assert "subprocess.run" in (folder / "normet_session.py").read_text(encoding="utf-8")
    # A save with no result at all is skipped and named, not raised.
    bare = assistant.save_items(
        str(tmp_path / "bare"), ["results", "report"], data_path=str(data), results_path=""
    )
    assert bare["written"] == []
    assert bare["skipped"] == ["results (no result table yet)", "report (no result table yet)"]
