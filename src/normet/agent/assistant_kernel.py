"""Single-source-of-truth kernel Assistant Policy, Guardrail, and Claim-Audit Runtime.

Pure standard library: zero heavy ML imports, zero ``PySide6``, zero GUI dependencies.
Authoritatively enforces normet's scientific and privacy guardrails across CLI, MCP,
Qt desktop, and Native macOS Bridge so policy and anti-hallucination logic live in
one place (1:1 parity with `cume.assistant_kernel`):

1. **Analyst-Confirmation Gates** (:class:`AssistantPolicyGate`):
   ``commit_setup``, ``apply_causal_estimand``, ``commit_scm_design``, and
   ``publish_report`` must not be committed silently without explicit confirmation
   (except under Full Automatic where the analyst explicitly opts in).
2. **Per-Dataset Remote Provider Consent**:
   Local providers (``ollama``, ``lmstudio``, ``local``) are exempt; remote LLM
   providers require explicit per-dataset consent before transmitting summaries.
3. **Pure-Stdlib Quantitative Claim Audit** (:func:`verify_reply_numeric_claims`):
   Cross-checks cited normet statistics (``R2``, ``RMSE``, ``MAE``, ``FAC2``,
   ``WRF``, ``slope``, ``p_value``, ``hdd_share``, ``night_leakage``) against tool
   outputs actually returned in the turn, emitting the ``claim_audit`` event payload
   consumed identically by Qt and macOS SwiftUI.
4. **Canonical Slash-Command Catalog** (:data:`KERNEL_SLASH_COMMANDS`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOCAL_LLM_PROVIDERS: frozenset[str] = frozenset({"ollama", "lmstudio", "local"})

ANALYST_GATED_ACTIONS: frozenset[str] = frozenset(
    {
        "commit_setup",
        "apply_causal_estimand",
        "commit_scm_design",
        "publish_report",
    }
)

KERNEL_SLASH_COMMANDS: dict[str, str] = {
    "/inspect": (
        "Inspect the loaded air-quality table: candidate target and meteorological predictors, "
        "time cadence, missingness, and correlations with the target."
    ),
    "/train": (
        "Train the meteorological normalisation model with the agreed target and predictors "
        "and evaluate testing R2, RMSE, and FAC2."
    ),
    "/normalise": (
        "Run meteorological normalisation on the active trained model and summarize observed "
        "versus normalised levels."
    ),
    "/diagnose": (
        "Run full_diagnosis() on the active run/table to evaluate model fit, causal-physics "
        "diagnostics (thermal mediation T->E->Y, diurnal BLH EIV leakage), and trend in one pass."
    ),
    "/mediation": (
        "Audit thermal bidirectional causality (T->E->Y heating/BVOC mediation) on the active "
        "dataset and recommend standard back-door (Estimand A) vs decoupled direct thermal "
        "(Estimand C)."
    ),
    "/eiv": (
        "Audit diurnal reanalysis BLH errors-in-variables (nocturnal proxy leakage) on the active "
        "dataset and recommend SIMEX attenuation correction or zero-sonde latent BLH fusion."
    ),
    "/decompose": (
        "Decompose the series into emission time-scale components or per-variable meteorological "
        "contributions."
    ),
    "/trend": (
        "Run Mann-Kendall and Theil-Sen trend analysis with block-bootstrap uncertainty on the "
        "normalised series."
    ),
    "/scm": (
        "Design or evaluate a Synthetic Control causal intervention study on the panel dataset."
    ),
    "/report": (
        "Draft concise Methods and Interpretation sections grounded strictly in tool outputs "
        "and offer to save the HTML report."
    ),
    "/publish": (
        "Draft publication-ready Methods and Interpretation sections, write the HTML report, "
        "and offer to save the reproducible Python script and .normet session bundle."
    ),
}


@dataclass(frozen=True)
class PolicyDecision:
    """Structured outcome of an authoritative kernel policy check."""

    allowed: bool
    action: str
    reason: str
    requires_confirmation: bool = False
    requires_remote_consent: bool = False


@dataclass
class AssistantPolicyGate:
    """Authoritative single-source-of-truth policy state machine for all normet assistants."""

    consented_datasets: set[str] = field(default_factory=set)
    confirmed_actions: set[tuple[str, str]] = field(default_factory=set)

    def grant_remote_consent(self, dataset_key: str) -> None:
        if not dataset_key:
            raise ValueError("dataset_key must be non-empty")
        self.consented_datasets.add(str(dataset_key))

    def revoke_remote_consent(self, dataset_key: str) -> None:
        self.consented_datasets.discard(str(dataset_key))

    def record_confirmation(self, action: str, target_id: str = "default") -> None:
        self.confirmed_actions.add((str(action), str(target_id)))

    def check_remote_provider(self, provider: str, dataset_key: str) -> PolicyDecision:
        prov = str(provider).strip().lower()
        if prov in LOCAL_LLM_PROVIDERS:
            return PolicyDecision(
                allowed=True,
                action="llm_send",
                reason=f"Local provider {prov!r} requires no remote dataset consent.",
            )
        if str(dataset_key) in self.consented_datasets:
            return PolicyDecision(
                allowed=True,
                action="llm_send",
                reason=f"Remote provider {prov!r} approved for dataset {dataset_key!r}.",
            )
        return PolicyDecision(
            allowed=False,
            action="llm_send",
            reason=(
                f"Remote provider {prov!r} requires explicit per-dataset analyst consent "
                f"before transmitting summaries of {dataset_key!r}."
            ),
            requires_remote_consent=True,
        )

    def check_scientific_action(
        self,
        action: str,
        *,
        target_id: str = "default",
        confirmed: bool = False,
        raise_on_deny: bool = False,
    ) -> PolicyDecision:
        act = str(action).strip()
        if act not in ANALYST_GATED_ACTIONS:
            return PolicyDecision(
                allowed=True, action=act, reason="Action is not confirmation-gated."
            )
        if confirmed or (act, str(target_id)) in self.confirmed_actions:
            return PolicyDecision(
                allowed=True,
                action=act,
                reason=f"Analyst confirmation verified for {act!r} ({target_id!r}).",
            )
        dec = PolicyDecision(
            allowed=False,
            action=act,
            reason=(
                f"Scientific guardrail: {act!r} ({target_id!r}) requires explicit analyst "
                "confirmation after presenting quantitative evidence."
            ),
            requires_confirmation=True,
        )
        if raise_on_deny:
            raise PermissionError(dec.reason)
        return dec


def expand_kernel_slash_command(
    text: str,
    extra_commands: Mapping[str, str] | None = None,
) -> str:
    """Expand a leading ``/command`` using the shared kernel catalog (plus UI overrides)."""
    raw = str(text or "").strip()
    if not raw.startswith("/"):
        return raw
    parts = raw.split(None, 1)
    cmd = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""
    merged: dict[str, str] = dict(KERNEL_SLASH_COMMANDS)
    if extra_commands:
        merged.update({str(k).lower(): str(v) for k, v in extra_commands.items()})
    expansion = merged.get(cmd)
    if expansion is None:
        return raw
    return f"{expansion} {rest}".strip() if rest else expansion


_NUM = r"([+-]?[0-9][0-9,]*(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"

_CLAIM_METRIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "R2",
        re.compile(
            rf"(?<![A-Za-z0-9_])(?<!leakage\s)(?:R2|R\^2|R²|R_2)\s*(?:=|≈|:|is|of|为|约)\s*{_NUM}",
            re.IGNORECASE,
        ),
    ),
    (
        "RMSE",
        re.compile(
            rf"(?<![A-Za-z0-9_])RMSE\s*(?:=|≈|:|is|of|为|约)\s*{_NUM}",
            re.IGNORECASE,
        ),
    ),
    (
        "MAE",
        re.compile(
            rf"(?<![A-Za-z0-9_])MAE\s*(?:=|≈|:|is|of|为|约)\s*{_NUM}",
            re.IGNORECASE,
        ),
    ),
    (
        "FAC2",
        re.compile(
            rf"(?<![A-Za-z0-9_])FAC2\s*(?:=|≈|:|is|of|为|约)\s*{_NUM}\s*%?",
            re.IGNORECASE,
        ),
    ),
    (
        "WRF",
        re.compile(
            rf"(?<![A-Za-z0-9_])WRF\s*(?:=|≈|:|is|of|为|约)\s*{_NUM}\s*%?",
            re.IGNORECASE,
        ),
    ),
    (
        "NMB",
        re.compile(
            rf"(?<![A-Za-z0-9_])NMB\s*(?:=|≈|:|is|of|为|约)\s*{_NUM}\s*%?",
            re.IGNORECASE,
        ),
    ),
    (
        "slope",
        re.compile(
            rf"(?<![A-Za-z0-9_])(?:Theil[- ]Sen\s+)?slope\s*(?:=|≈|:|is|of|为|约)\s*{_NUM}",
            re.IGNORECASE,
        ),
    ),
    (
        "p_value",
        re.compile(
            rf"(?<![A-Za-z0-9_])p(?:[-_\s]?value)?\s*(?:=|≈|:|为)\s*{_NUM}",
            re.IGNORECASE,
        ),
    ),
    (
        "hdd_share",
        re.compile(
            rf"(?<![A-Za-z0-9_])(?:hdd_variance_share|HDD\s+(?:variance\s+)?share)\s*(?:=|≈|:|is|of|为|约)\s*{_NUM}\s*%?",
            re.IGNORECASE,
        ),
    ),
    (
        "night_leakage",
        re.compile(
            rf"(?<![A-Za-z0-9_])(?:night_proxy_leakage_r2|nocturnal\s+leakage\s+R2?)\s*(?:=|≈|:|is|of|为|约)\s*{_NUM}",
            re.IGNORECASE,
        ),
    ),
)

_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?[0-9][0-9,]*(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)(?![A-Za-z0-9_])"
)


def _parse_float_token(raw: str) -> float | None:
    try:
        v = float(raw.replace(",", ""))
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def verify_reply_numeric_claims(
    reply_text: str,
    tool_outputs: Sequence[str],
    *,
    rel_tol: float = 0.025,
    abs_tol: float = 0.05,
) -> dict[str, Any]:
    """Cross-check quantitative normet metrics cited in an assistant reply against tool outputs.

    Pure standard library (zero ``numpy``/``pandas``/``lightgbm``). Extracts named
    normet statistics (``R2``, ``RMSE``, ``MAE``, ``FAC2``, ``WRF``, ``NMB``,
    ``slope``, ``p_value``, ``hdd_share``, ``night_leakage``) from ``reply_text``
    and checks whether each cited value is grounded within rounding tolerance by a
    numeric value actually emitted by the engine tools in that turn.

    Returns the exact ``claim_audit`` stream event payload shared with ``cume``::

        {
            "status": "verified" | "warning" | "unverified",
            "checked": int,
            "matched": int,
            "flagged": [{"metric": str, "claimed": str, "reason": str}, ...],
            "summary": str,
        }
    """
    text = str(reply_text or "").strip()
    if not text or not tool_outputs:
        return {
            "status": "unverified",
            "checked": 0,
            "matched": 0,
            "flagged": [],
            "summary": "",
        }

    corpus = "\n".join(str(t or "") for t in tool_outputs if t)
    grounded_nums: list[float] = []
    for tok in _NUMBER_TOKEN_RE.findall(corpus):
        val = _parse_float_token(tok)
        if val is not None:
            grounded_nums.append(val)
    if not grounded_nums:
        return {
            "status": "unverified",
            "checked": 0,
            "matched": 0,
            "flagged": [],
            "summary": "",
        }

    # Include percentage <-> fraction pairs and sign-insensitive magnitude equivalents
    # (e.g. tool printed -0.42 while prose wrote "decrease of 0.42", or 0.92 vs 92%).
    expanded: list[float] = list(grounded_nums)
    for g in grounded_nums:
        ag = abs(g)
        if ag != g:
            expanded.append(ag)
        if 0.0 <= ag <= 1.0:
            expanded.append(g * 100.0)
            expanded.append(ag * 100.0)
        elif 1.0 < ag <= 100.0:
            expanded.append(g / 100.0)
            expanded.append(ag / 100.0)

    checked = 0
    matched = 0
    flagged: list[dict[str, str]] = []
    seen_claims: set[tuple[str, str]] = set()

    for metric, pat in _CLAIM_METRIC_PATTERNS:
        for m in pat.finditer(text):
            raw_num = m.group(1)
            key = (metric, raw_num)
            if key in seen_claims:
                continue
            seen_claims.add(key)
            val = _parse_float_token(raw_num)
            if val is None:
                continue
            checked += 1
            tol = max(abs_tol, abs(val) * rel_tol)
            if any(abs(val - g) <= tol for g in expanded):
                matched += 1
            else:
                flagged.append(
                    {
                        "metric": metric,
                        "claimed": raw_num,
                        "reason": f"{metric}={raw_num} was not matched in this turn's tool outputs",
                    }
                )

    if checked == 0:
        return {
            "status": "unverified",
            "checked": 0,
            "matched": 0,
            "flagged": [],
            "summary": "",
        }
    if not flagged:
        return {
            "status": "verified",
            "checked": checked,
            "matched": matched,
            "flagged": [],
            "summary": f"{matched}/{checked} quantitative metrics grounded in tool outputs",
        }
    flagged_preview = ", ".join(f"{f['metric']}={f['claimed']}" for f in flagged[:3])
    return {
        "status": "warning",
        "checked": checked,
        "matched": matched,
        "flagged": flagged[:8],
        "summary": f"{matched}/{checked} metrics grounded; {len(flagged)} unverified ({flagged_preview})",
    }


def auto_save_folder_for_path(data_path: str | None) -> str:
    """Canonical default output folder beside a loaded dataset."""
    if data_path:
        p = Path(data_path)
        stem = p.stem or "normet_run"
        return str(p.parent / f"{stem}_normet")
    return str(Path.home() / "normet_results")


__all__ = [
    "ANALYST_GATED_ACTIONS",
    "AssistantPolicyGate",
    "KERNEL_SLASH_COMMANDS",
    "LOCAL_LLM_PROVIDERS",
    "PolicyDecision",
    "auto_save_folder_for_path",
    "expand_kernel_slash_command",
    "verify_reply_numeric_claims",
]
