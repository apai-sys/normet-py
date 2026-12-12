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

    def _emit(self, kind, /, **data):
        # Positional-only, as `Session._emit` is: a progress event carries its own
        # `kind` field beside `type`.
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
    return assistant.Session("deepseek", "deepseek-chat", tools=tools, context=ctx, auto=auto)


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


def test_a_saved_server_is_registered_again_on_the_next_launch(assistant, home):
    # The next launch starts with no providers registered and reads them back
    # from the saved settings. load_servers once passed key_env positionally to
    # a keyword-only parameter, the TypeError was swallowed, and no saved server
    # was ever registered again.
    from normet.agent import llm

    assistant.update_settings(
        {
            "server_name": "lab",
            "server_address": "http://10.0.0.5:8080/v1",
            "server_needs_key": True,
        }
    )
    try:
        llm.forget_provider("lab")
        assert llm.provider_spec("lab") is None
        assistant.load_servers()
        fmt, url, key_env = llm.provider_spec("lab")
        assert (fmt, url) == ("openai", "http://10.0.0.5:8080/v1")
        assert key_env
    finally:
        assistant.update_settings({"drop_server": "lab"})
        llm.forget_provider("lab")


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
    assert assistant.chain_left(open_ctx, {"inspect_data", "propose_setup"}) == ["decompose"]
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


def test_the_state_line_and_the_chain_see_a_waiting_or_counted_job(assistant, table):
    """A tool waiting on the store sets ``pending``; a window that counts its work
    sends ``active_jobs`` as a number, as cume's app does. Both must reach the state
    line and Full automatic's ``wait`` step -- the old ``busy`` key was never sent."""
    assert "a job is still running" in assistant.state_text({"active_jobs": 2})

    open_ctx = _ctx(table, run="/tmp/run.joblib", results="/tmp/normalised.csv")
    for job in (
        {"pending": "j1"},
        {"active_jobs": 1},
        {"active_jobs": [{"id": "j1", "kind": "train"}]},
    ):
        said = assistant.state_text({**open_ctx, **job})
        assert "a job is still running" in said, (job, said)
        left = assistant.chain_left(
            {**open_ctx, **job}, {"inspect_data", "propose_setup", "decompose"}
        )
        assert left[0] == "wait", (job, left)
    said = assistant.state_text({**open_ctx, "active_jobs": [{"id": "j1", "kind": "train"}]})
    assert "active jobs: train" in said


def test_applying_a_card_updates_the_session_it_belongs_to(assistant, table, tmp_path):
    """The Apply handlers persist beside the result and leave the session holding
    what was applied, so the next turn knows the names and the interpretation."""
    result = tmp_path / "normalised.csv"
    result.write_text("date,observed,normalised\n2026-01-01,10,9\n", encoding="utf-8")
    session = assistant.Session("deepseek", "deepseek-chat", tools=object(), context=_ctx(table))
    applied = assistant.apply_names(str(result), ["Traffic", "Industry"], session=session)
    assert applied["ok"] and session.ctx["factor_names"] == ["Traffic", "Industry"]
    assert session.ctx["names"] == ["Traffic", "Industry"] and session._named
    written = assistant.apply_interpretation(
        str(result), "The record normalises to a flat series.", session=session
    )
    assert written["ok"] and written["report"] == ""
    assert session.ctx["interpretation"] == "The record normalises to a flat series."
    assert session._interpreted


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
    return {t.name: t for t in assistant.build_tools(tools, ctx, sink._publish, sink)}


def test_a_proposal_card_validates_the_table_and_shows_its_numbers(assistant, home, table):
    tools = _tools(assistant, home)
    ctx = _ctx(table)
    sink = _Sink()
    specs = _card_tools(assistant, tools, ctx, sink)
    with pytest.raises(ValueError, match="no column NO3"):
        specs["propose_setup"].fn(target="NO3", predictors=["ws"], reasons="x", confidence=0.5)
    with pytest.raises(ValueError, match="cannot also be a predictor"):
        specs["propose_setup"].fn(target="NO2", predictors=["NO2"], reasons="x", confidence=0.5)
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


def test_an_arbiter_shows_a_bend_only_where_the_context_supplies_one(assistant, home, table):
    tools = _tools(assistant, home)
    ctx = _ctx(table, count_bend={"value": 3, "summary": "the window reads 3"})
    sink = _Sink(arbiter=True)
    specs = _card_tools(assistant, tools, ctx, sink)
    specs["propose_setup"].fn(target="NO2", predictors=["ws"], reasons="x", confidence=0.5)
    proposal = next(e for e in sink.events if e["type"] == "proposal")
    assert proposal["bend"] == 3 and "3" in proposal["bend_summary"]
    # Arbiter off, the supplied count is not shown.
    plain = _Sink()
    specs = _card_tools(assistant, tools, ctx, plain)
    specs["propose_setup"].fn(target="NO2", predictors=["ws"], reasons="x", confidence=0.5)
    event = next(e for e in plain.events if e["type"] == "proposal")
    assert "bend" not in event
    # Arbiter on with no reading in the context: none is invented.
    bare_ctx = _ctx(table)
    bare = _Sink(arbiter=True)
    specs = _card_tools(assistant, tools, bare_ctx, bare)
    specs["propose_setup"].fn(target="NO2", predictors=["ws"], reasons="x", confidence=0.5)
    event = next(e for e in bare.events if e["type"] == "proposal")
    assert "bend" not in event


def test_a_save_card_names_what_it_would_write_and_carries_out_under_auto(assistant, home, table):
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


def test_an_open_card_checks_the_file_and_carries_out_under_auto(assistant, home, table, tmp_path):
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
            self.frames["normalise"].to_csv(os.path.join(folder, "normalised.csv"), index=False)
        elif kind == "decompose":
            self.frames["decompose"].to_csv(os.path.join(folder, "decomposition.csv"), index=False)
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
        "normalise": pd.DataFrame({"date": dates, "observed": range(48), "normalised": range(48)}),
        "decompose": pd.DataFrame({"date": dates, "emi_total": range(48), "met_total": [0.5] * 48}),
    }
    tools = _tools(assistant, home)
    tools.store = _FakeStore(tmp_path / "jobs", frames)
    return tools


def test_train_runs_the_engines_command_and_publishes_the_run(assistant, home, table, tmp_path):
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
def test_a_stop_ends_the_turn_and_the_late_answer_is_not_shown(assistant, home, table, monkeypatch):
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
    pd.DataFrame({"date": dates, "NO2": range(48), "ws": [1.0] * 48}).to_csv(data, index=False)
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


# -- the shared conversation store (the cume 2026-12-06 delta) ----------------------------
def test_chat_store_persists_slims_and_exports_markdown(assistant, home):
    """`chat_store` saves, lists, strips a large inline data URL while keeping the
    path, exports Markdown and deletes cleanly."""
    from normet.agent import chat_store

    big_data_url = "data:image/png;base64," + ("A" * 300_000)
    fig_path = str(home / "diag.png")
    summary = chat_store.save_session(
        session_id="sess_demo_1",
        provider="deepseek",
        model="deepseek-chat",
        dataset="air.csv",
        usage_in=120,
        usage_out=85,
        messages=[
            {"role": "user", "text": "Inspect the predictors"},
            {
                "role": "assistant",
                "text": "Wind explains 0.42.",
                "reasoning": "Checked the correlations.",
                "steps": [{"name": "inspect_data", "call": "inspect_data()", "error": False}],
                "figures": [
                    {
                        "kind": "importance",
                        "title": "Importance",
                        "data_url": big_data_url,
                        "path": fig_path,
                    }
                ],
            },
        ],
    )
    assert summary["id"] == "sess_demo_1" and summary["message_count"] == 2
    listed = chat_store.list_sessions()
    assert listed and listed[0]["id"] == "sess_demo_1"

    loaded = chat_store.load_session("sess_demo_1")
    assert (home / "home" / "assistant_sessions" / "sess_demo_1.json").is_file()
    # The large base64 URL is stripped; the path stays for re-hydration.
    assert loaded["messages"][1]["figures"][0]["data_url"] == ""
    assert loaded["messages"][1]["figures"][0]["path"] == fig_path

    md = chat_store.export_markdown(loaded)
    assert "# Inspect the predictors" in md
    assert "`deepseek:deepseek-chat`" in md
    assert "<details><summary>Reasoning</summary>" in md
    assert "Checked the correlations." in md
    assert fig_path in md

    assert chat_store.delete_session("sess_demo_1") is True
    assert all(s["id"] != "sess_demo_1" for s in chat_store.list_sessions())


def test_chat_store_rehydrates_a_figure_and_exports_a_bundle(assistant, home):
    """A slimmed figure is read back from disk on load, and `export_bundle` makes a
    self-contained archive with relative links, the PNGs and metadata."""
    import base64
    import json
    import zipfile

    from normet.agent import chat_store

    tiny_png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    disk_fig = home / "diag.png"
    disk_fig.write_bytes(tiny_png)
    saved = chat_store.save_session(
        session_id="bundle_1",
        title="Air audit",
        provider="deepseek",
        model="deepseek-chat",
        dataset="air.csv",
        messages=[
            {"role": "user", "text": "Show the figure"},
            {
                "role": "assistant",
                "text": "It looks clean.",
                "figures": [{"kind": "importance", "title": "Importance", "path": str(disk_fig)}],
            },
        ],
    )
    assert saved["id"] == "bundle_1"
    loaded = chat_store.rehydrate_figures(chat_store.load_session("bundle_1"))
    assert loaded["messages"][1]["figures"][0]["data_url"].startswith("data:image/png;base64,")

    zip_path = home / "out.zip"
    info = chat_store.export_bundle(loaded, str(zip_path))
    assert info["figures"] == 1 and zip_path.is_file()
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert "conversation.md" in names and "metadata.json" in names
        fig_entries = sorted(n for n in names if n.startswith("figures/"))
        assert len(fig_entries) == 1
        md = zf.read("conversation.md").decode("utf-8")
        assert fig_entries[0] in md
        assert zf.read(fig_entries[0]) == tiny_png
        meta = json.loads(zf.read("metadata.json").decode("utf-8"))
        assert meta["figure_count"] == 1 and meta["dataset"] == "air.csv"


# -- the session's new event layer --------------------------------------------------------
def test_text_and_progress_events_coalesce_and_the_buffer_is_capped(assistant):
    """Consecutive streaming chunks append; one progress line survives; the oldest
    quarter is dropped past the cap (a long turn cannot grow without bound)."""
    session = assistant.Session("deepseek", "deepseek-chat", tools=object())
    session._emit("text", text="Hello")
    session._emit("text", text=" world")
    session._emit("progress", job_id="j1", kind="train", text="queued")
    session._emit("progress", job_id="j1", kind="train", text="running 40%")
    events = session.poll()["events"]
    assert [e["type"] for e in events] == ["text", "progress"]
    assert events[0]["text"] == "Hello world"
    assert events[1]["text"] == "running 40%" and events[1]["job_id"] == "j1"

    session._events = [
        {"type": "text", "text": str(i)} for i in range(assistant.MAX_SESSION_EVENTS)
    ]
    session._emit("tool_result", name="inspect_data", text="ok", error=False)
    assert (
        len(session._events) == assistant.MAX_SESSION_EVENTS - assistant.MAX_SESSION_EVENTS // 4 + 1
    )


def test_a_push_fires_at_once_for_cards_and_at_most_every_40_ms_for_text(assistant):
    """The bridge is told the buffer grew: a card forces a push, a stream of text does
    not wake the app more than once per 40 ms, and polling stays a complete fallback."""
    pushed = []
    session = assistant.Session("deepseek", "deepseek-chat", tools=object(), on_event=pushed.append)
    session._emit("text", text="a")
    session._emit("text", text="b")
    assert pushed == [session.id]  # the second is inside the 40 ms gate
    session._emit("figure", kind="normalised", title="t", data_url="data:image/png;base64,x")
    assert pushed == [session.id, session.id]

    # A session with no callback still polls every event.
    plain = assistant.Session("deepseek", "deepseek-chat", tools=object())
    plain._emit("text", text="x")
    assert plain.poll()["events"][0]["text"] == "x"


def test_attachments_reach_the_prompt_and_multimodal_images(assistant, home, table, monkeypatch):
    """A composer file becomes a prompt line; a pasted image becomes an image block,
    is saved to disk for a CLI agent, and older images fold out of the payload."""
    import base64

    from normet.agent import llm

    tiny_png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    csv_file = table
    seen = []

    def policy(messages, specs):
        seen.append([dict(m) for m in messages])
        return llm.Reply("Received.", [], {})

    session = _session(
        assistant,
        _tools(assistant, home),
        _ctx(table),
        policy=policy,
        monkeypatch=monkeypatch,
    )
    data_url = "data:image/png;base64," + base64.b64encode(tiny_png).decode("ascii")
    session.send(
        "Plot this table",
        attachments=[
            {"kind": "file", "name": "air.csv", "path": str(csv_file)},
            {"kind": "image", "name": "pasted.png", "data_url": data_url},
        ],
    )
    _drain(session)
    user_turn = seen[0][-1]
    assert f"[Attached file: air.csv ({csv_file})]" in user_turn["content"]
    assert "[Attached image: pasted.png (" in user_turn["content"]
    assert len(user_turn["images"]) == 1
    assert user_turn["images"][0]["media_type"] == "image/png"
    assert base64.b64decode(user_turn["images"][0]["data"]) == tiny_png


def test_history_seeds_a_resumed_conversation(assistant):
    session = assistant.Session(
        "deepseek",
        "deepseek-chat",
        tools=object(),
        history=[
            {"role": "user", "text": "Earlier question"},
            {"role": "assistant", "text": "Earlier answer"},
        ],
    )
    assert len(session._messages) == 2
    assert session._messages[0]["content"] == "Earlier question"
    assert "Resumed conversation summary" in session._seed_history_prompt


def test_guardrails_strip_envelope_fields_remap_and_report_a_mismatch(assistant, home, table):
    """A CLI envelope field is dropped, a synonym is taken, and a real mismatch is
    told to the model in words with a close-match hint."""
    tools = _tools(assistant, home)
    specs = {t.name: t for t in assistant.build_tools(tools, _ctx(table), None, None)}
    raw = {"job": "j1", "ServerName": "normet-window", "toolSummary": "check"}
    assert assistant.check_arguments(specs["job_status"], raw) is None
    assert raw == {"job_id": "j1"}

    bad = {"targett": "NO2"}
    problem = assistant.check_arguments(specs["inspect_data"], bad)
    assert problem and "did you mean target" in problem
    missing = assistant.check_arguments(specs["propose_setup"], {})
    assert missing and "missing required" in missing

    def accepts(alpha: int, *, beta: str = "") -> str:
        return "ok"

    assert assistant._filter_kwargs(accepts, {"alpha": 1, "gamma": 2, "beta": "b"}) == {
        "alpha": 1,
        "beta": "b",
    }


def test_streaming_reasoning_and_a_tool_figure_reach_the_next_round(assistant, home, monkeypatch):
    """SSE-shaped streaming emits reasoning_delta and text; `view_figure` emits the
    inline figure and its PNG is folded into the next model call."""
    import base64

    from normet.agent import llm

    tiny_png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )

    class _FigTools:
        def figure(self, source, kind, cutoff=None, dpi=110):
            return f"{kind} rendered", tiny_png

        def list_examples(self):
            return "air"

    seen_messages = []

    class _StreamingModel:
        def __init__(self):
            self.round = 0

        def chat(
            self, system, messages, tools, *, on_text=None, on_reasoning=None, should_stop=None
        ):
            seen_messages.append(list(messages))
            self.round += 1
            if self.round == 1:
                if on_reasoning:
                    on_reasoning("Let me ")
                    on_reasoning("draw it.")
                return llm.Reply(
                    "",
                    [llm.Call("vf1", "view_figure", {"kind": "normalised"})],
                    {"input": 10, "output": 5},
                    {"choices": [{"finish_reason": "tool_calls"}]},
                    reasoning="Let me draw it.",
                )
            if on_text:
                on_text("The series ")
                on_text("looks clean.")
            return llm.Reply(
                "The series looks clean.",
                [],
                {"input": 20, "output": 8},
                {"choices": [{"finish_reason": "stop"}]},
            )

    monkeypatch.setattr(assistant, "model_for", lambda *a, **k: _StreamingModel())
    pushed = []
    session = assistant.Session(
        "deepseek",
        "deepseek-chat",
        tools=_FigTools(),
        context={"run": "/tmp/run.joblib", "ui_lang": "en"},
        on_event=pushed.append,
    )
    session.send("Draw the normalised series")
    events = _drain(session)
    # Consecutive chunks coalesce into one event, which is what the panel draws.
    assert any(e["type"] == "reasoning_delta" and e["text"] == "Let me draw it." for e in events)
    assert any(
        e["type"] == "figure" and e["data_url"].startswith("data:image/png;base64,") for e in events
    )
    assert "".join(e["text"] for e in events if e["type"] == "text") == "The series looks clean."
    tool_msg = [m for m in seen_messages[1] if m.get("role") == "tool"][-1]
    assert tool_msg["results"][0]["images"]
    assert base64.b64decode(tool_msg["results"][0]["images"][0]) == tiny_png
    assert session.id in pushed


def test_a_mid_tool_loop_cancel_repairs_the_messages(assistant, home, table, monkeypatch):
    """A Stop between two tool calls leaves a complete tool-results message for both,
    so the next turn cannot fail a strict provider's alternation check."""
    from normet.agent import llm

    replies = [
        llm.Reply(
            "",
            [
                llm.Call("c1", "inspect_data", {}),
                llm.Call("c2", "inspect_data", {}),
            ],
            {"input": 10, "output": 5},
            {"choices": [{"finish_reason": "tool_calls"}]},
        )
    ]
    reply = replies[0]
    reply.reasoning = "Reading twice."

    class _FakeModel:
        def __init__(self, *a, **kw):
            pass

        def chat(self, system, messages, tools):
            return reply

    monkeypatch.setattr(assistant, "model_for", lambda *a, **k: _FakeModel())
    pushed = []
    session = assistant.Session(
        "deepseek",
        "deepseek-chat",
        tools=_tools(assistant, home),
        context=_ctx(table),
        on_event=pushed.append,
    )
    original = session._emit

    def cancel_after_first(kind, /, **data):
        original(kind, **data)
        if kind == "tool_result" and data.get("id") == "c1":
            session.cancel()

    session._emit = cancel_after_first
    session.send("Check it")
    events = _drain(session)
    assert any(e["type"] == "reasoning" and "Reading twice" in e["text"] for e in events)
    assert any(e["type"] == "text" and "(stopped by the analyst)" in e["text"] for e in events)
    assert session._messages[-1]["role"] == "tool"
    ids = [r["id"] for r in session._messages[-1]["results"]]
    assert ids == ["c1", "c2"] and session._messages[-1]["results"][1]["error"] is True
    assert pushed


def test_waiting_on_a_job_emits_progress_and_a_stop_cancels_it(assistant, home, monkeypatch):
    """A tool waiting on the job store emits a progress line as its state changes; the
    session's pending job is what a Stop cancels."""
    statuses = [
        {"id": "j1", "kind": "train", "state": "queued", "ahead": 1, "folder": ""},
        {"id": "j1", "kind": "train", "state": "running", "ahead": 0, "folder": ""},
        {"id": "j1", "kind": "train", "state": "done", "ahead": 0, "folder": ""},
    ]

    class _Store:
        def __init__(self):
            self.idx = 0
            self.cancelled = []

        def status(self, job_id):
            st = dict(statuses[min(self.idx, len(statuses) - 1)])
            self.idx += 1
            return st

        def text(self, job_id, name="stdout.txt", tail=None):
            return ""

        def cancel(self, job_id):
            self.cancelled.append(job_id)
            return {"id": job_id, "state": "cancelled"}

    class _Tools:
        def __init__(self):
            self.store = _Store()

    tools = _Tools()
    sink = _Sink()
    sink._lock = threading.Lock()
    monkeypatch.setattr(assistant.time, "sleep", lambda _s: None)
    final = assistant._wait("j1", tools, sink, kind="train")
    assert final["state"] == "done"
    progress = [e for e in sink.events if e["type"] == "progress"]
    assert progress and progress[-1]["text"] == "done"

    session = assistant.Session(
        "deepseek",
        "deepseek-chat",
        tools=tools,
        context={"table": {"path": str(home / "air.csv")}},
    )
    session.ctx["pending"] = "j1"
    session.cancel()
    assert tools.store.cancelled == ["j1"]
