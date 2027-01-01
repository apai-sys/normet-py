"""Dependency-checked research hypotheses and monotonic, per-session budgets."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from graphlib import TopologicalSorter
from typing import Any, Literal, get_args


class AutonomyLevel(str, Enum):
    L2_SUPERVISED = "L2_SUPERVISED"
    L3_PIPELINE = "L3_PIPELINE"
    L4_AUTONOMOUS_BUDGETED = "L4_AUTONOMOUS_BUDGETED"
    L5_MULTI_AGENT_LAB = "L5_MULTI_AGENT_LAB"


@dataclass
class AutonomyBudget:
    max_rounds: int = 40
    max_jobs: int = 12
    max_wall_seconds: float = 1800.0
    max_correction_rounds: int = 2
    allowed_tools: frozenset[str] | None = None
    require_human_on_refusal_override: bool = True
    consumed_rounds: int = 0
    consumed_jobs: int = 0
    consumed_corrections: int = 0
    _start: float = field(default_factory=time.monotonic, init=False, repr=False)

    def __post_init__(self) -> None:
        limits = (
            self.max_rounds,
            self.max_jobs,
            self.max_correction_rounds,
            self.consumed_rounds,
            self.consumed_jobs,
            self.consumed_corrections,
        )
        if any(type(x) is not int or x < 0 for x in limits):
            raise ValueError("Budget counts must be non-negative integers")
        if not math.isfinite(self.max_wall_seconds) or self.max_wall_seconds < 0:
            raise ValueError("Invalid wall time")

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self._start

    def check_available(self, tool: str | None = None, *, correction: bool = False) -> bool:
        """Check before starting a round, or before a tool in an already charged round."""
        if self.elapsed_seconds >= self.max_wall_seconds or self.consumed_jobs >= self.max_jobs:
            return False
        if correction and self.consumed_corrections >= self.max_correction_rounds:
            return False
        if tool is None:
            return self.consumed_rounds < self.max_rounds
        return self.allowed_tools is None or tool in self.allowed_tools

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        del data["_start"]
        data["elapsed_seconds"] = self.elapsed_seconds
        if self.allowed_tools is not None:
            data["allowed_tools"] = sorted(self.allowed_tools)
        return data


NodeStatus = Literal["pending", "running", "supported", "refuted", "blocked", "skipped"]
_FINISHED = {"supported", "refuted", "skipped"}


@dataclass
class HypothesisNode:
    node_id: str
    title: str
    hypothesis: str
    action: str
    depends_on: list[str] = field(default_factory=list)
    pass_criteria: str = ""
    status: NodeStatus = "pending"
    evidence_summary: str = ""
    artifact_sha256: str = ""
    created_reason: str = ""


class ResearchGraph:
    """A DAG with atomic insertion and explicit evidence transitions."""

    def __init__(self, nodes: Iterable[HypothesisNode] = ()) -> None:
        self.nodes: dict[str, HypothesisNode] = {}
        self._install(nodes)

    def _install(self, additions: Iterable[HypothesisNode]) -> None:
        candidate = self.nodes.copy()
        for node in additions:
            if (
                not node.node_id
                or node.node_id in candidate
                or node.status not in get_args(NodeStatus)
            ):
                raise ValueError(f"Invalid or duplicate hypothesis {node.node_id!r}")
            candidate[node.node_id] = replace(node, depends_on=list(node.depends_on))
        edges = {key: node.depends_on for key, node in candidate.items()}
        order = list(TopologicalSorter(edges).static_order())
        if set(order) != candidate.keys():
            raise ValueError(f"Unknown dependencies: {set(order) - candidate.keys()}")
        for key in order:
            node = candidate[key]
            if node.status == "pending" and any(
                candidate[p].status == "blocked" for p in node.depends_on
            ):
                candidate[key] = replace(
                    node, status="blocked", evidence_summary="Blocked dependency"
                )
        self.nodes = candidate

    def add_node(self, node: HypothesisNode) -> None:
        self._install([node])

    def ready_nodes(self) -> list[HypothesisNode]:
        return [
            n
            for n in self.nodes.values()
            if n.status == "pending"
            and all(self.nodes[d].status in _FINISHED for d in n.depends_on)
        ]

    def _mark(
        self, node_id: str, status: NodeStatus, evidence_summary: str, artifact_sha256: str
    ) -> None:
        node = self.nodes[node_id]
        if (
            status != "blocked"
            and node not in self.ready_nodes()
            and not (node.status == "running" and status != "running")
        ):
            raise ValueError(f"{node_id} is not ready")
        if node.status not in ("pending", "running"):
            raise ValueError(f"{node_id} has terminated")
        node.status, node.evidence_summary, node.artifact_sha256 = (
            status,
            evidence_summary,
            artifact_sha256,
        )
        if status == "blocked":
            self._install([])

    def mark_running(self, node_id: str) -> None:
        self._mark(node_id, "running", "", "")

    def mark_supported(
        self, node_id: str, evidence_summary: str = "", artifact_sha256: str = ""
    ) -> None:
        self._mark(node_id, "supported", evidence_summary, artifact_sha256)

    def mark_refuted(
        self, node_id: str, evidence_summary: str = "", artifact_sha256: str = ""
    ) -> None:
        self._mark(node_id, "refuted", evidence_summary, artifact_sha256)

    def mark_blocked(self, node_id: str, evidence_summary: str = "") -> None:
        self._mark(node_id, "blocked", evidence_summary, "")

    def commit_scm_design(
        self,
        recommendation: Mapping[str, Any] | Any,
        *,
        node_id: str = "design",
        gate: Any = None,
        target_id: str = "default",
        confirmed: bool = False,
        allow_its_fallback: bool = True,
    ) -> HypothesisNode:
        """Record an outcome-blind pre-cutoff SCM design decision on ``node_id``."""
        if gate is not None:
            gate.check_scientific_action(
                "commit_scm_design",
                target_id=target_id,
                confirmed=confirmed,
                raise_on_deny=True,
            )
        payload: dict[str, Any] = (
            dict(recommendation.to_dict())
            if hasattr(recommendation, "to_dict")
            else dict(recommendation)
            if isinstance(recommendation, Mapping)
            else {}
        )
        backend = str(payload.get("backend") or "").strip()
        if not backend:
            raise ValueError("recommendation must define a non-empty 'backend'")
        donors = list(payload.get("donors") or ())
        reason = str(payload.get("reason") or "").strip()
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        summary = f"backend={backend} (donors={len(donors)})" + (f": {reason}" if reason else "")
        if backend == "harmonic" and not allow_its_fallback:
            self.mark_refuted(node_id, summary, digest)
        else:
            self.mark_supported(node_id, summary, digest)
        return self.nodes[node_id]

    def branch_on_refutation(
        self, parent_id: str, replacement_nodes: Iterable[HypothesisNode]
    ) -> None:
        """Require replacement evidence before resuming the parent's pending successors."""
        if self.nodes[parent_id].status != "refuted":
            raise ValueError("Branching requires a refuted hypothesis")
        replacements = [
            replace(
                n,
                depends_on=list(dict.fromkeys([parent_id, *n.depends_on])),
                created_reason=n.created_reason or f"Refutation of {parent_id}",
            )
            for n in replacement_nodes
        ]
        if not replacements:
            raise ValueError("Branching requires at least one replacement hypothesis")
        updated = [
            replace(
                n,
                depends_on=list(dict.fromkeys([*n.depends_on, *(r.node_id for r in replacements)])),
            )
            if parent_id in n.depends_on and n.status == "pending"
            else n
            for n in self.nodes.values()
        ]
        self.nodes = ResearchGraph([*updated, *replacements]).nodes

    def is_complete(self) -> bool:
        return all(n.status not in ("pending", "running") for n in self.nodes.values())

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": [asdict(n) for n in self.nodes.values()]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchGraph:
        return cls(HypothesisNode(**n) for n in data["nodes"])

    def compact_status_text(self) -> str:
        return "\n".join(
            f"{n.node_id} [{n.status}] {n.action} — {n.evidence_summary or n.pass_criteria}"
            for n in self.nodes.values()
        )


def default_deweather_graph(target: str, has_panel: bool = False) -> ResearchGraph:
    stages = [
        ("data", "inspect_data", "Check dates, coverage and variable roles"),
        ("setup", "commit_setup", "Exclude the target and leakage from predictors"),
        ("train", "train", "Check held-out fit"),
        ("normalise", "normalise", "Check support and residual weather dependence"),
        ("decompose", "decompose", "Check component closure"),
    ]
    if has_panel:
        stages.extend(
            [
                ("design", "commit_scm_design", "Check donors and intervention date"),
                ("scm", "start_scm", "Check held-out fit and placebos"),
            ]
        )
    return ResearchGraph(
        HypothesisNode(
            key,
            f"{target} {key}",
            f"{target} passes {key} checks",
            action,
            [stages[i - 1][0]] if i else [],
            criteria,
        )
        for i, (key, action, criteria) in enumerate(stages)
    )
