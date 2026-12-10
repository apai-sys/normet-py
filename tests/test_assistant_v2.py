"""AI Assistant v2 tests: shared loop, state-gated tools, parallel read-only rounds,
quantitative Claim Audit, slash-command expansion, and run-scoped ContextPolicy.

Mirrors cume's `tests/test_assistant_v2.py` for normet's de-weathering and
causal-physics assistant core.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

from normet.agent import assistant_loop, llm
from normet.agent.assistant_kernel import (
    KERNEL_SLASH_COMMANDS,
    AssistantPolicyGate,
    expand_kernel_slash_command,
    verify_reply_numeric_claims,
)
from normet.agent.assistant_state import (
    READ_ONLY_TOOLS,
    filter_tools_by_stage,
    inspect_workspace_stage,
    run_full_diagnosis,
)

BRIDGE = Path(__file__).resolve().parents[1] / "native-mac" / "bridge"


def test_claim_audit_verifies_grounded_metrics_and_flags_hallucinations():
    tool_out = [
        "Testing split: R2 = 0.842, RMSE = 4.12 ug/m3, FAC2 = 0.94, NMB = -2.1%.\n"
        "Theil-Sen slope = -1.35/yr (p = 0.004).\n"
        "hdd_variance_share = 0.31; night_proxy_leakage_r2 = 0.14."
    ]
    good = verify_reply_numeric_claims(
        "The model achieves R2 = 0.84, RMSE = 4.12, FAC2 = 94%, slope = -1.35, "
        "p = 0.004, HDD variance share = 31%, and nocturnal leakage R2 = 0.14.",
        tool_out,
    )
    assert good["status"] == "verified"
    assert good["checked"] == 7
    assert good["matched"] == 7
    assert good["flagged"] == []

    bad = verify_reply_numeric_claims(
        "The model achieves R2 = 0.99 and RMSE = 0.50 with slope = -5.40.",
        tool_out,
    )
    assert bad["status"] == "warning"
    assert bad["checked"] == 3
    assert bad["matched"] == 0
    assert len(bad["flagged"]) == 3
    assert "unverified" in bad["summary"]

    empty = verify_reply_numeric_claims("No numbers here.", tool_out)
    assert empty["status"] == "unverified"
    assert empty["checked"] == 0


def test_slash_commands_expand_and_preserve_arguments():
    for cmd in ("/inspect", "/train", "/normalise", "/diagnose", "/mediation", "/eiv", "/publish"):
        assert cmd in KERNEL_SLASH_COMMANDS
        out = expand_kernel_slash_command(cmd)
        assert out != cmd and len(out) > 20
    with_arg = expand_kernel_slash_command("/trend for winter only")
    assert with_arg.endswith("for winter only")
    assert expand_kernel_slash_command("/unknown foo") == "/unknown foo"
    assert expand_kernel_slash_command("plain question") == "plain question"


def test_policy_gate_enforces_remote_consent_and_analyst_confirmation():
    gate = AssistantPolicyGate()
    assert gate.check_remote_provider("ollama", "air.csv").allowed is True
    assert gate.check_remote_provider("lmstudio", "air.csv").allowed is True

    denied = gate.check_remote_provider("anthropic", "air.csv")
    assert denied.allowed is False and denied.requires_remote_consent is True
    gate.grant_remote_consent("air.csv")
    assert gate.check_remote_provider("anthropic", "air.csv").allowed is True
    gate.revoke_remote_consent("air.csv")
    assert gate.check_remote_provider("anthropic", "air.csv").allowed is False

    need_confirm = gate.check_scientific_action("commit_setup", target_id="NO2")
    assert need_confirm.allowed is False and need_confirm.requires_confirmation is True
    with pytest.raises(PermissionError):
        gate.check_scientific_action("commit_setup", target_id="NO2", raise_on_deny=True)
    gate.record_confirmation("commit_setup", target_id="NO2")
    assert gate.check_scientific_action("commit_setup", target_id="NO2").allowed is True


def test_context_policy_reset_on_tools_folds_superseded_run_diagnostics():
    long_inspect = "I" * 400
    long_old_norm = "N" * 400
    long_new_norm = "M" * 400
    messages = [
        {"role": "user", "content": "start"},
        {"role": "assistant", "text": "", "calls": [llm.Call("1", "inspect_data", {})]},
        {"role": "tool", "results": [{"id": "1", "text": long_inspect, "error": False}]},
        {"role": "assistant", "text": "", "calls": [llm.Call("2", "read_result", {})]},
        {"role": "tool", "results": [{"id": "2", "text": long_old_norm, "error": False}]},
        {"role": "assistant", "text": "", "calls": [llm.Call("3", "train", {})]},
        {"role": "tool", "results": [{"id": "3", "text": "trained v2", "error": False}]},
        {"role": "assistant", "text": "", "calls": [llm.Call("4", "read_result", {})]},
        {"role": "tool", "results": [{"id": "4", "text": long_new_norm, "error": False}]},
        {"role": "assistant", "text": "r1", "calls": []},
        {"role": "assistant", "text": "r2", "calls": []},
        {"role": "assistant", "text": "r3", "calls": []},
    ]
    policy = llm.ContextPolicy(
        keep=2,
        pinned=("inspect_data", "read_result"),
        reset_on_tools=("train",),
    )
    pinned = policy._pinned_ids(messages)
    # inspect_data survives epoch reset; old read_result ("2") is folded while new ("4") stays.
    assert "1" in pinned
    assert "4" in pinned
    assert "2" not in pinned
    shaped = policy.prepare(messages)
    assert shaped[2]["results"][0]["text"] == long_inspect
    assert llm.ContextPolicy.FOLDED in shaped[4]["results"][0]["text"]
    assert shaped[8]["results"][0]["text"] == long_new_norm


def test_state_gated_tool_pruning_follows_workspace_stage():
    def _mk(name: str) -> llm.Tool:
        return llm.Tool(name, "", {"type": "object", "properties": {}}, lambda: "ok")

    all_tools = [
        _mk(n)
        for n in (
            "inspect_data",
            "list_examples",
            "propose_setup",
            "train",
            "normalise",
            "decompose",
            "audit_mediation",
            "audit_eiv",
            "full_diagnosis",
            "propose_open",
        )
    ]
    # Empty workspace: only non-table/non-run tools remain.
    empty = [t.name for t in filter_tools_by_stage(all_tools, ctx={})]
    assert "list_examples" in empty and "propose_open" in empty
    assert "inspect_data" not in empty and "normalise" not in empty
    assert inspect_workspace_stage({})[0] == "none"

    # Table open, no run yet: normalise is pruned, table tools stay.
    table_ctx = {"table": {"path": "/tmp/air.csv"}, "target": "NO2"}
    stage_t = [t.name for t in filter_tools_by_stage(all_tools, ctx=table_ctx)]
    assert "inspect_data" in stage_t and "train" in stage_t and "audit_mediation" in stage_t
    assert "normalise" not in stage_t
    assert inspect_workspace_stage(table_ctx)[0] == "table"

    # Run trained: normalise becomes available.
    run_ctx = {**table_ctx, "run": "/tmp/run.joblib"}
    stage_r = [t.name for t in filter_tools_by_stage(all_tools, ctx=run_ctx)]
    assert "normalise" in stage_r and "full_diagnosis" in stage_r
    assert inspect_workspace_stage(run_ctx)[0] == "trained"


def test_parallel_read_only_tool_batch_runs_concurrently_and_in_order():
    barrier = threading.Barrier(2, timeout=3.0)

    def _ro_a() -> str:
        barrier.wait()
        return "A-out"

    def _ro_b() -> str:
        barrier.wait()
        return "B-out"

    tools = [
        llm.Tool("inspect_data", "", {"type": "object", "properties": {}}, _ro_a),
        llm.Tool("audit_mediation", "", {"type": "object", "properties": {}}, _ro_b),
    ]
    turns = {"n": 0}

    def policy(_msgs, _tools):
        turns["n"] += 1
        if turns["n"] == 1:
            return llm.Reply(
                "",
                [
                    llm.Call("c1", "inspect_data", {}),
                    llm.Call("c2", "audit_mediation", {}),
                ],
                {},
            )
        return llm.Reply("Both finished cleanly.", [], {})

    seen_results: list[tuple[str, str]] = []
    messages: list[dict] = [{"role": "user", "content": "audit both"}]
    cfg = assistant_loop.AgenticLoopConfig(
        model=llm.FakeModel(policy),
        system_prompt=lambda: "sys",
        messages=messages,
        prepare_payload=lambda m: m,
        get_tools=lambda: tools,
        is_cancelled=lambda: False,
        mend_messages=lambda _n: None,
        check_arguments=lambda _t, _a: None,
        not_offered=lambda n, _b: f"no {n}",
        pop_images=lambda: [],
        called=set(),
        read_only_tools=READ_ONLY_TOOLS,
        max_parallel_tools=4,
    )
    cb = assistant_loop.LoopCallbacks(
        on_tool_result=lambda c, txt, _err: seen_results.append((c.id, txt)),
    )
    status = assistant_loop.run_agentic_turn(cfg, cb)
    assert status == "done"
    # Barrier would have timed out if calls were serialized; ordering must stay deterministic.
    assert seen_results == [("c1", "A-out"), ("c2", "B-out")]


def test_full_diagnosis_assembles_parallel_dossier_and_session_emits_claim_audit(
    tmp_path, monkeypatch
):
    if str(BRIDGE) not in sys.path:
        sys.path.insert(0, str(BRIDGE))
    import normet_assistant

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NORMET_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NORMET_NO_KEYCHAIN", "1")
    (tmp_path / "home").mkdir()

    csv_path = tmp_path / "air.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=72, freq="h"),
            "NO2": [20.0 + (i % 24) * 0.5 for i in range(72)],
            "ws": [2.0 + (i % 7) * 0.3 for i in range(72)],
            "temp": [8.0 + (i % 12) * 0.4 for i in range(72)],
            "blh": [300.0 + (i % 24) * 30.0 for i in range(72)],
        }
    ).to_csv(csv_path, index=False)

    class _FakeTools:
        def inspect_data(self, path, target=None):
            return f"Table {Path(path).name}: 72 rows, target={target}, R2=0.81, RMSE=3.20."

        def audit_mediation(self, path, target=None):
            return "Thermal audit: hdd_variance_share = 0.24; mild heating mediation."

        def audit_eiv(self, path, target=None):
            return "Diurnal EIV audit: night_proxy_leakage_r2 = 0.08; low nocturnal bias."

    dossier = run_full_diagnosis(
        _FakeTools(),
        {"table": {"path": str(csv_path)}, "target": "NO2"},
    )
    assert "Dataset Summary" in dossier
    assert "Thermal Mediation Audit" in dossier
    assert "Diurnal BLH EIV Audit" in dossier

    # End-to-end Session test with slash command + parallel full_diagnosis + claim_audit event.
    turns = {"n": 0}

    def fake_policy(messages, specs):
        turns["n"] += 1
        if turns["n"] == 1:
            assert "full_diagnosis()" in messages[-1]["content"]
            return llm.Reply("", [llm.Call("d1", "full_diagnosis", {})], {})
        return llm.Reply(
            "Model R2 = 0.81, RMSE = 3.20, HDD variance share = 24%, nocturnal leakage R2 = 0.08.",
            [],
            {},
        )

    monkeypatch.setattr(normet_assistant, "model_for", lambda *a, **k: llm.FakeModel(fake_policy))
    sess = normet_assistant.Session(
        "deepseek",
        "deepseek-chat",
        tools=_FakeTools(),
        context={"table": {"path": str(csv_path), "name": "air.csv"}, "target": "NO2"},
    )
    sess.send("/diagnose")
    events: list[dict] = []
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        polled = sess.poll()
        events.extend(polled["events"])
        if not polled["active"]:
            break
        time.sleep(0.02)
    audit_events = [e for e in events if e["type"] == "claim_audit"]
    assert len(audit_events) == 1
    assert audit_events[0]["status"] == "verified"
    assert audit_events[0]["checked"] == 4
    assert audit_events[0]["matched"] == 4
