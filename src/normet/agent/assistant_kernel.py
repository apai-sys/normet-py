"""Single-source-of-truth kernel Assistant Policy, Guardrail, and Claim-Audit Runtime.

Pure standard library (zero ML / GUI dependencies), aligned 1:1 with `cume.assistant_kernel`.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOCAL_LLM_PROVIDERS: frozenset[str] = frozenset({"ollama", "lmstudio", "local"})
ANALYST_GATED_ACTIONS: frozenset[str] = frozenset(
    {"commit_setup", "apply_causal_estimand", "commit_scm_design", "publish_report"}
)
KERNEL_SLASH_COMMANDS: dict[str, str] = {
    "/autopilot": "Run the budgeted scientific autopilot and report accepted and rejected branches.",
    "/epistemic": "Audit the available diagnostic evidence and explain any refusal or caveat.",
    "/inspect": "Inspect the loaded air-quality table: candidate target and meteorological predictors, time cadence, missingness, and correlations with the target.",
    "/train": "Train the meteorological normalisation model with the agreed target and predictors and evaluate testing R2, RMSE, and FAC2.",
    "/normalise": "Run meteorological normalisation on the active trained model and summarize observed versus normalised levels.",
    "/diagnose": "Run full_diagnosis() on the active run/table to evaluate model fit, causal-physics diagnostics (thermal mediation T->E->Y, diurnal BLH EIV leakage), and trend in one pass.",
    "/mediation": "Audit thermal bidirectional causality (T->E->Y heating/BVOC mediation) on the active dataset and recommend standard back-door (Estimand A) vs decoupled direct thermal (Estimand C).",
    "/eiv": "Audit diurnal reanalysis BLH errors-in-variables (nocturnal proxy leakage) on the active dataset and recommend SIMEX attenuation correction or zero-sonde latent BLH fusion.",
    "/decompose": "Decompose the series into emission time-scale components or per-variable meteorological contributions.",
    "/trend": "Run Mann-Kendall and Theil-Sen trend analysis with block-bootstrap uncertainty on the normalised series.",
    "/scm": "Design or evaluate a Synthetic Control causal intervention study on the panel dataset.",
    "/report": "Draft concise Methods and Interpretation sections grounded strictly in tool outputs and offer to save the HTML report.",
    "/publish": "Draft publication-ready Methods and Interpretation sections, write the HTML report, and offer to save the reproducible Python script and .normet session bundle.",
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
    autonomy_level: str = "L2_SUPERVISED"
    budget: dict[str, Any] | None = None
    audit_log: list[dict[str, Any]] = field(default_factory=list)
    _started: float = field(default_factory=time.monotonic, init=False, repr=False, compare=False)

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
                True, "llm_send", f"Local provider {prov!r} requires no remote dataset consent."
            )
        if str(dataset_key) in self.consented_datasets:
            return PolicyDecision(
                True, "llm_send", f"Remote provider {prov!r} approved for dataset {dataset_key!r}."
            )
        return PolicyDecision(
            False,
            "llm_send",
            f"Remote provider {prov!r} requires explicit per-dataset analyst consent before transmitting summaries of {dataset_key!r}.",
            requires_remote_consent=True,
        )

    def check_scientific_action(
        self,
        action: str,
        *,
        target_id: str = "default",
        confirmed: bool = False,
        raise_on_deny: bool = False,
        epistemic_verdict: str | None = None,
    ) -> PolicyDecision:
        act = str(action).strip()
        if act not in ANALYST_GATED_ACTIONS:
            return PolicyDecision(True, act, "Action is not confirmation-gated.")
        autonomous = self.autonomy_level in ("L4_AUTONOMOUS_BUDGETED", "L5_MULTI_AGENT_LAB")
        reason = f"Scientific guardrail: {act!r} ({target_id!r}) requires explicit analyst confirmation after presenting quantitative evidence."
        fresh_confirmation = False
        if autonomous:
            b = self.budget
            recorded = (b or {}).get("epistemic_verdict")
            elapsed = (
                float(b["elapsed_seconds"])
                if b is not None and "elapsed_seconds" in b
                else time.monotonic() - self._started
            )
            if act == "publish_report" and "REFUSED" in (epistemic_verdict, recorded):
                fresh_confirmation = True
                reason = "REFUSED certificate requires a fresh human decision before publication."
            elif b is None:
                reason = "Automatic action requires a budget."
            elif b.get("allowed_tools") is not None and act not in b["allowed_tools"]:
                reason = "Action outside the tool allowlist."
            elif not (0.0 <= elapsed < float(b.get("max_wall_seconds", 1800.0))) or any(
                not 0 <= b.get(used, 0) < b.get(limit, default)
                for used, limit, default in (
                    ("consumed_jobs", "max_jobs", 12),
                    ("consumed_rounds", "max_rounds", 40),
                )
            ):
                fresh_confirmation = True
                reason = "Autonomy budget exhausted."
            elif act == "publish_report" and not any(
                verdict in ("CERTIFIED", "CAVEATED") for verdict in (epistemic_verdict, recorded)
            ):
                reason = "Automatic publication requires a CERTIFIED or CAVEATED epistemic verdict."
            else:
                b["consumed_jobs"] = b.get("consumed_jobs", 0) + 1
                self.audit_log.append(
                    {
                        "action": act,
                        "target": target_id,
                        "decision": "auto-approved",
                        "consumed_jobs": b["consumed_jobs"],
                    }
                )
                return PolicyDecision(True, act, "Approved within the autonomy budget.")
            self.audit_log.append({"action": act, "target": target_id, "reason": reason})
        if confirmed or (
            not fresh_confirmation and (act, str(target_id)) in self.confirmed_actions
        ):
            return PolicyDecision(
                True, act, f"Analyst confirmation verified for {act!r} ({target_id!r})."
            )
        dec = PolicyDecision(
            False,
            act,
            reason,
            requires_confirmation=True,
        )
        if raise_on_deny:
            raise PermissionError(dec.reason)
        return dec


def expand_kernel_slash_command(text: str, extra_commands: Mapping[str, str] | None = None) -> str:
    """Expand a leading ``/command`` using the shared kernel catalog (plus UI overrides)."""
    raw = str(text or "").strip()
    if not raw.startswith("/"):
        return raw
    parts = raw.split(None, 1)
    cmd, rest = parts[0].lower(), (parts[1].strip() if len(parts) > 1 else "")
    merged = {
        **KERNEL_SLASH_COMMANDS,
        **({str(k).lower(): str(v) for k, v in extra_commands.items()} if extra_commands else {}),
    }
    if (expansion := merged.get(cmd)) is None:
        return raw
    return f"{expansion} {rest}".strip() if rest else expansion


_NUM = r"([+-]?[0-9][0-9,]*(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
_EQ = r"\s*(?:=|≈|:|is|of|为|约)\s*"
_CLAIM_METRIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pat, re.IGNORECASE))
    for name, pat in (
        ("R2", rf"(?<![A-Za-z0-9_])(?<!leakage\s)(?:R2|R\^2|R²|R_2){_EQ}{_NUM}"),
        ("RMSE", rf"(?<![A-Za-z0-9_])RMSE{_EQ}{_NUM}"),
        ("MAE", rf"(?<![A-Za-z0-9_])MAE{_EQ}{_NUM}"),
        ("FAC2", rf"(?<![A-Za-z0-9_])FAC2{_EQ}{_NUM}\s*%?"),
        ("MRF", rf"(?<![A-Za-z0-9_])MRF{_EQ}{_NUM}\s*%?"),
        ("NMB", rf"(?<![A-Za-z0-9_])NMB{_EQ}{_NUM}\s*%?"),
        ("slope", rf"(?<![A-Za-z0-9_])(?:Theil[- ]Sen\s+)?slope{_EQ}{_NUM}"),
        ("p_value", rf"(?<![A-Za-z0-9_])p(?:[-_\s]?value)?\s*(?:=|≈|:|为)\s*{_NUM}"),
        (
            "hdd_share",
            rf"(?<![A-Za-z0-9_])(?:hdd_variance_share|HDD\s+(?:variance\s+)?share){_EQ}{_NUM}\s*%?",
        ),
        (
            "night_leakage",
            rf"(?<![A-Za-z0-9_])(?:night_proxy_leakage_r2|nocturnal\s+leakage\s+R2?){_EQ}{_NUM}",
        ),
    )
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
    reply_text: str, tool_outputs: Sequence[str], *, rel_tol: float = 0.025, abs_tol: float = 0.05
) -> dict[str, Any]:
    """Cross-check quantitative normet metrics cited in an assistant reply against tool outputs."""
    empty: dict[str, Any] = {
        "status": "unverified",
        "checked": 0,
        "matched": 0,
        "flagged": [],
        "summary": "",
    }
    text = str(reply_text or "").strip()
    if not text or not tool_outputs:
        return empty
    corpus = "\n".join(str(t or "") for t in tool_outputs if t)
    grounded = [
        v for tok in _NUMBER_TOKEN_RE.findall(corpus) if (v := _parse_float_token(tok)) is not None
    ]
    if not grounded:
        return empty
    expanded = list(grounded)
    for g in grounded:
        ag = abs(g)
        if ag != g:
            expanded.append(ag)
        if 0.0 <= ag <= 1.0:
            expanded.extend((g * 100.0, ag * 100.0))
        elif 1.0 < ag <= 100.0:
            expanded.extend((g / 100.0, ag / 100.0))

    checked = matched = 0
    flagged: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for metric, pat in _CLAIM_METRIC_PATTERNS:
        for m in pat.finditer(text):
            raw_num = m.group(1)
            if (metric, raw_num) in seen or (val := _parse_float_token(raw_num)) is None:
                continue
            seen.add((metric, raw_num))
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
        return empty
    if not flagged:
        return {
            "status": "verified",
            "checked": checked,
            "matched": matched,
            "flagged": [],
            "summary": f"{matched}/{checked} quantitative metrics grounded in tool outputs",
        }
    preview = ", ".join(f"{f['metric']}={f['claimed']}" for f in flagged[:3])
    return {
        "status": "warning",
        "checked": checked,
        "matched": matched,
        "flagged": flagged[:8],
        "summary": f"{matched}/{checked} metrics grounded; {len(flagged)} unverified ({preview})",
    }


def auto_save_folder_for_path(data_path: str | None) -> str:
    """Canonical default output folder beside a loaded dataset."""
    if data_path:
        p = Path(data_path)
        return str(p.parent / f"{p.stem or 'normet_run'}_normet")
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
