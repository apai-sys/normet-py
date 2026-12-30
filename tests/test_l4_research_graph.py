"""Budget, graph and assistant compatibility with no model calls or network."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from normet.agent import (
    AutonomyBudget,
    AutonomyLevel,
    HypothesisNode,
    ResearchGraph,
    default_deweather_graph,
)
from normet.agent.assistant_kernel import KERNEL_SLASH_COMMANDS, AssistantPolicyGate
from normet.agent.assistant_loop import AgenticLoopConfig, LoopCallbacks, run_agentic_turn
from normet.agent.assistant_shared import CHAIN
from normet.agent.assistant_state import READ_ONLY_TOOLS, run_structured_diagnosis


def test_stdlib_only_import_and_execution():
    code = """
import sys
sys.path.insert(0,sys.argv[1])
class BlockThirdParty:
    def find_spec(self,fullname,path=None,target=None):
        root=fullname.split('.')[0]
        if root=='org':  # copy.py probes for Jython
            raise ModuleNotFoundError(fullname)
        if root!='normet' and root not in sys.stdlib_module_names:
            raise AssertionError(fullname)
sys.meta_path.insert(0,BlockThirdParty())
from normet.agent.assistant_kernel import AssistantPolicyGate,verify_reply_numeric_claims
from normet.core.research_graph import AutonomyBudget, ResearchGraph, default_deweather_graph
assert verify_reply_numeric_claims('R2=0.91',['0.91'])['matched']==1
graph=ResearchGraph.from_dict(default_deweather_graph('NO2').to_dict())
graph.mark_running('data')
graph.mark_supported('data')
gate=AssistantPolicyGate(autonomy_level='L4_AUTONOMOUS_BUDGETED',budget=AutonomyBudget().to_dict())
assert gate.check_scientific_action('commit_setup').allowed
assert graph.ready_nodes()[0].node_id=='setup'
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(Path(__file__).resolve().parents[1] / "src")],
        check=True,
    )


def node(key, *parents):
    return HypothesisNode(key, key, key, "do_" + key, list(parents), "Check residuals")


def test_cycle_unknown_and_duplicate_rejected_atomically():
    with pytest.raises(ValueError):
        ResearchGraph([node("a", "b"), node("b", "a")])
    g = ResearchGraph([node("a")])
    for bad in (node("a"), node("b", "missing"), node("b", "b")):
        with pytest.raises(ValueError):
            g.add_node(bad)
    assert list(g.nodes) == ["a"]


def test_refutation_inserts_evidence_before_downstream():
    graph = default_deweather_graph("NO2")
    assert tuple(graph.nodes) == CHAIN
    with pytest.raises(ValueError):
        graph.mark_running("train")
    graph.mark_running("data")
    graph.mark_supported("data", "ok", "abcdef")
    graph.mark_refuted("setup", "leakage")
    before = graph.to_dict()
    with pytest.raises(ValueError):
        graph.branch_on_refutation("setup", [node("cycle", "train")])
    assert graph.to_dict() == before
    graph.branch_on_refutation("setup", [node("replace"), node("review", "replace")])
    assert [n.node_id for n in graph.ready_nodes()] == ["replace"]
    graph.mark_supported("replace")
    graph.mark_supported("review")
    assert graph.ready_nodes()[0].node_id == "train"
    clone = ResearchGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
    assert clone.to_dict() == graph.to_dict()
    assert "refuted" in clone.compact_status_text()
    clone.mark_blocked("train", "no data")
    assert clone.is_complete() and not clone.ready_nodes()
    assert not graph.is_complete()


def test_gate():
    assert {"/autopilot", "/epistemic"} <= KERNEL_SLASH_COMMANDS.keys()
    gate = AssistantPolicyGate()
    assert gate.autonomy_level == "L2_SUPERVISED"
    assert not gate.check_scientific_action("commit_setup").allowed
    auto = AssistantPolicyGate(
        autonomy_level=AutonomyLevel.L4_AUTONOMOUS_BUDGETED, budget={"max_jobs": 4}
    )
    for action in ("commit_setup", "commit_scm_design", "apply_causal_estimand"):
        assert auto.check_scientific_action(action).allowed
    assert len(auto.audit_log) == 3
    assert not auto.check_remote_provider("cloud", "data").allowed
    auto.record_confirmation("publish_report")
    refused = auto.check_scientific_action("publish_report", epistemic_verdict="REFUSED")
    assert not refused.allowed and refused.requires_confirmation
    assert auto.check_scientific_action("publish_report", epistemic_verdict="CERTIFIED").allowed
    with pytest.raises(PermissionError):
        auto.check_scientific_action(
            "publish_report", epistemic_verdict="CERTIFIED", raise_on_deny=True
        )
    assert not auto.check_scientific_action("commit_setup").allowed


def setup_loop(replies, **kwargs):
    history = []
    invoked = []

    class Model:
        def chat(self, prompt, payload, tools, on_text):
            history.append((prompt, payload, tools))
            text, calls = replies.pop(0)
            on_text(text)
            return SimpleNamespace(
                text=text,
                calls=[
                    SimpleNamespace(name=name, id=str(i), arguments={})
                    for i, name in enumerate(calls)
                ],
            )

    config = AgenticLoopConfig(
        model=Model(),
        system_prompt=lambda: "system",
        messages=[],
        prepare_payload=list,
        get_tools=lambda: [SimpleNamespace(name="work", fn=lambda: invoked.append("work"))],
        is_cancelled=lambda: False,
        mend_messages=lambda text: None,
        check_arguments=lambda t, a: None,
        not_offered=lambda name, tools: "not available",
        pop_images=list,
        called=set(),
        reraise_on_exception=True,
        **kwargs,
    )
    return config, history, invoked


@pytest.mark.parametrize(
    "budget",
    [
        AutonomyBudget(max_rounds=0),
        AutonomyBudget(max_jobs=0),
        AutonomyBudget(max_wall_seconds=0),
    ],
)
def test_budget_stops_before_model(budget):
    cfg, history, _ = setup_loop([], autonomy_budget=budget)
    assert run_agentic_turn(cfg, LoopCallbacks()) == "budget_exceeded"
    assert not history


@pytest.mark.parametrize(
    ("budget", "calls", "expected"),
    [
        (AutonomyBudget(max_rounds=1), ["work"], 1),
        (AutonomyBudget(max_jobs=1), ["work", "work"], 0),
        (AutonomyBudget(allowed_tools=frozenset()), ["work"], 0),
        (AutonomyBudget(max_jobs=2), ["work", "work"], 2),
    ],
)
def test_tool_budget_and_allowlist(budget, calls, expected):
    # Start the session clock at execution, even if collection was over 30 minutes ago.
    budget = replace(budget)
    cfg, _, invoked = setup_loop(
        [("", calls)], autonomy_budget=budget, read_only_tools=frozenset({"work"})
    )
    assert run_agentic_turn(cfg, LoopCallbacks()) == "budget_exceeded"
    assert len(invoked) == expected == budget.consumed_jobs


def test_graph_nudge_precedes_chain():
    graph = ResearchGraph([node("audit")])
    cfg, history, _ = setup_loop(
        [("continue", []), ("done", [])],
        auto=True,
        research_graph=graph,
        autonomy_budget=AutonomyBudget(max_rounds=2),
        chain_left=lambda: ["legacy"],
    )
    assert run_agentic_turn(cfg, LoopCallbacks()) == "budget_exceeded"
    assert "do_audit" in history[0][0]
    assert "do_audit" in history[1][1][-1]["content"]


@pytest.mark.parametrize(
    ("corrections", "second", "expected"),
    [(1, "refused", "done"), (1, "unsafe", "claim_blocked"), (0, "refused", "budget_exceeded")],
)
def test_claim_correction_buffered_and_bounded(corrections, second, expected):
    cfg, history, _ = setup_loop(
        [("unsafe", []), (second, [])],
        claim_auditor=lambda t: {"blocking_violation": t == "unsafe"},
        autonomy_budget=AutonomyBudget(max_correction_rounds=corrections),
    )
    received = []
    cb = LoopCallbacks(
        on_text_delta=received.append, on_reply=lambda reply, text, *args: received.append(text)
    )
    assert run_agentic_turn(cfg, cb) == expected
    assert "unsafe" not in received
    assert len(history) == 1 + corrections
    if corrections:
        assert "REFUSED" in history[1][1][-1]["content"]


def test_structured_diagnosis_preserves_dossier():
    assert {"epistemic_audit", "verify_capsule"} <= READ_ONLY_TOOLS
    tools = SimpleNamespace(inspect_data=lambda path, target: "readings")
    text, signals, audit = run_structured_diagnosis(
        tools, {"data": "example", "stats": {"R2": 0.25}}
    )
    assert "readings" in text and signals.test_r2 == 0.25 and audit.verdict == "REFUSED"


def test_budget_snapshot_elapsed_and_publish_reason():
    b = AutonomyBudget(max_wall_seconds=10).to_dict()
    b["elapsed_seconds"] = 6.0
    gate = AssistantPolicyGate(autonomy_level=AutonomyLevel.L5_MULTI_AGENT_LAB, budget=b)
    gate._started -= 6
    assert gate.check_scientific_action("commit_setup").allowed
    assert "CERTIFIED or CAVEATED" in gate.check_scientific_action("publish_report").reason
    for expired in (-1, 10, float("nan")):
        b["elapsed_seconds"] = expired
        assert not gate.check_scientific_action("commit_setup").allowed


@pytest.mark.parametrize("attempts", [2, 3])
def test_multiple_claim_corrections(attempts):
    budget = AutonomyBudget(max_correction_rounds=attempts)
    cfg, history, _ = setup_loop(
        [("unsafe", [])] * attempts + [("safe", [])],
        autonomy_budget=budget,
        claim_auditor=lambda t: {"blocking_violation": t == "unsafe"},
    )
    assert run_agentic_turn(cfg, LoopCallbacks()) == "done"
    assert budget.consumed_corrections == attempts == len(history) - 1


def test_refutation_requires_distinct_dependencies():
    graph = ResearchGraph([node("a"), node("b", "a", "a")])
    graph.mark_refuted("a")
    with pytest.raises(ValueError, match="at least one replacement"):
        graph.branch_on_refutation("a", iter([]))
    graph.branch_on_refutation("a", [node("new", "a", "a")])
    assert graph.nodes["b"].depends_on == ["a", "new"]
    assert graph.nodes["new"].depends_on == ["a"]
