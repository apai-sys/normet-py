"""Compatibility exports from :mod:`normet.core.epistemic`."""

from typing import Any

from ..core import epistemic as _impl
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
    ResearchGraph,
    SeriesKind,
    Severity,
    audit_claims,
    evaluate_epistemic_audit,
    export_scientific_capsule,
    extract_diagnostic_signals,
    verify_scientific_capsule,
)


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


__all__ = [
    "CapsuleVerification",
    "ClaimAuditResult",
    "ClaimKind",
    "ClaimLedger",
    "ClaimViolation",
    "DiagnosticSignals",
    "EpistemicAudit",
    "EpistemicFinding",
    "EpistemicVerdict",
    "FactRecord",
    "FactStore",
    "ResearchGraph",
    "SeriesKind",
    "Severity",
    "audit_claims",
    "evaluate_epistemic_audit",
    "export_scientific_capsule",
    "extract_diagnostic_signals",
    "verify_scientific_capsule",
]
