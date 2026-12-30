"""normet for an AI agent: the tools an assistant drives normet with, and the
jobs they run.

One layer, two front ends -- the MCP server (:mod:`normet.app.mcp_server`,
``normet-mcp``) and the GUI's Assistant -- and nothing here depends on MCP.

- :mod:`~normet.agent.jobs` -- do-all, decompose, SCM and cross-validation runs,
  each a ``normet`` command in a child process of its own: the command run is
  the record of the job, and runs again as it is.
- :mod:`~normet.agent.readings` -- a table, a model, a normalised series, a
  decomposition, a synthetic control or a cross-validation, written out as text.
- :mod:`~normet.agent.tools` -- what an assistant asks of normet: the examples,
  a table's readings, a job started, watched or cancelled, a result read, drawn
  or reported.
- :mod:`~normet.agent.llm` -- a language model calling tools: Anthropic's and
  OpenAI-compatible APIs, and the loop between model and tools (the GUI's
  Assistant).
- :mod:`~normet.agent.mcp_http` -- tools served over MCP's HTTP transport on
  127.0.0.1, for a command-line agent the GUI's Assistant talks through.

What a tool gives back is normet's own readings: every number an assistant
quotes should be one it was given.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..core.epistemic import (
        CapsuleVerification,
        ClaimAuditResult,
        ClaimKind,
        ClaimLedger,
        ClaimViolation,
        DiagnosticSignals,
        EpistemicAudit,
        EpistemicFinding,
        EpistemicVerdict,
        FactRecord,
        FactStore,
        audit_claims,
        evaluate_epistemic_audit,
        export_scientific_capsule,
        extract_diagnostic_signals,
        verify_scientific_capsule,
    )
    from ..core.research_graph import (
        AutonomyBudget,
        AutonomyLevel,
        HypothesisNode,
        NodeStatus,
        ResearchGraph,
        default_deweather_graph,
    )
    from .jobs import JobStore
    from .memory import (
        CalibrationCaseResult,
        CalibrationGateResult,
        DatasetFingerprint,
        EpisodicMemoryStore,
        MemoryPrior,
        StrategyCalibrationGate,
        evaluate_strategy_promotion,
        fingerprint_dataframe,
    )
    from .monitor import ContinuousMonitor, DriftAlert, MonitorConfig, MonitorReport, MonitorState
    from .orchestrator import (
        ROLE_TOOL_ALLOWLISTS,
        AcquisitionRegistry,
        AcquisitionReport,
        AmendmentRecord,
        BlockingIssue,
        ComputeExecutor,
        DataAcquisitionAgent,
        ExecutionBundle,
        LabConfig,
        LabRole,
        LabStudyResult,
        PreRegistrationSpec,
        RedTeamReport,
        ResearchArchitect,
        ScientificLabOrchestrator,
        SkepticBrief,
        SkepticReviewer,
        StudyType,
        SynthesisPublisher,
    )
    from .tools import EXAMPLES, FIGURES, Tools

_EXPORTS = {
    **dict.fromkeys(
        ["MonitorConfig", "MonitorState", "DriftAlert", "MonitorReport", "ContinuousMonitor"],
        ".monitor",
    ),
    **dict.fromkeys(
        [
            "DatasetFingerprint",
            "fingerprint_dataframe",
            "MemoryPrior",
            "EpisodicMemoryStore",
            "CalibrationCaseResult",
            "CalibrationGateResult",
            "StrategyCalibrationGate",
            "evaluate_strategy_promotion",
        ],
        ".memory",
    ),
    **dict.fromkeys(
        [
            "LabRole",
            "StudyType",
            "PreRegistrationSpec",
            "AmendmentRecord",
            "ROLE_TOOL_ALLOWLISTS",
            "SkepticBrief",
            "BlockingIssue",
            "RedTeamReport",
            "AcquisitionRegistry",
            "AcquisitionReport",
            "LabConfig",
            "LabStudyResult",
            "ScientificLabOrchestrator",
            "ResearchArchitect",
            "DataAcquisitionAgent",
            "ComputeExecutor",
            "ExecutionBundle",
            "SkepticReviewer",
            "SynthesisPublisher",
        ],
        ".orchestrator",
    ),
    **dict.fromkeys(["EXAMPLES", "FIGURES", "Tools"], ".tools"),
    **dict.fromkeys(["JobStore"], ".jobs"),
    **dict.fromkeys(
        [
            "ClaimKind",
            "EpistemicVerdict",
            "DiagnosticSignals",
            "extract_diagnostic_signals",
            "EpistemicFinding",
            "EpistemicAudit",
            "evaluate_epistemic_audit",
            "FactRecord",
            "FactStore",
            "ClaimViolation",
            "ClaimAuditResult",
            "ClaimLedger",
            "audit_claims",
            "CapsuleVerification",
            "export_scientific_capsule",
            "verify_scientific_capsule",
        ],
        "..core.epistemic",
    ),
    **dict.fromkeys(
        [
            "AutonomyLevel",
            "AutonomyBudget",
            "HypothesisNode",
            "NodeStatus",
            "ResearchGraph",
            "default_deweather_graph",
        ],
        "..core.research_graph",
    ),
}
__all__ = [
    "MonitorConfig",
    "MonitorState",
    "DriftAlert",
    "MonitorReport",
    "ContinuousMonitor",
    "DatasetFingerprint",
    "fingerprint_dataframe",
    "MemoryPrior",
    "EpisodicMemoryStore",
    "CalibrationCaseResult",
    "CalibrationGateResult",
    "StrategyCalibrationGate",
    "evaluate_strategy_promotion",
    "LabRole",
    "StudyType",
    "PreRegistrationSpec",
    "AmendmentRecord",
    "ROLE_TOOL_ALLOWLISTS",
    "SkepticBrief",
    "BlockingIssue",
    "RedTeamReport",
    "AcquisitionRegistry",
    "AcquisitionReport",
    "LabConfig",
    "LabStudyResult",
    "ScientificLabOrchestrator",
    "ResearchArchitect",
    "DataAcquisitionAgent",
    "ComputeExecutor",
    "ExecutionBundle",
    "SkepticReviewer",
    "SynthesisPublisher",
    "EXAMPLES",
    "FIGURES",
    "Tools",
    "JobStore",
    "ClaimKind",
    "EpistemicVerdict",
    "DiagnosticSignals",
    "extract_diagnostic_signals",
    "EpistemicFinding",
    "EpistemicAudit",
    "evaluate_epistemic_audit",
    "FactRecord",
    "FactStore",
    "ClaimViolation",
    "ClaimAuditResult",
    "ClaimLedger",
    "audit_claims",
    "CapsuleVerification",
    "export_scientific_capsule",
    "verify_scientific_capsule",
    "AutonomyLevel",
    "AutonomyBudget",
    "HypothesisNode",
    "NodeStatus",
    "ResearchGraph",
    "default_deweather_graph",
]


def __getattr__(name: str) -> Any:
    """Keep stdlib assistant imports independent of data and plotting libraries."""
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
