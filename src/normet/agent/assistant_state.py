"""Workspace-stage classification, dynamic tool gating, and parallel diagnosis helpers (cume 1:1)."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..core.epistemic import ClaimKind, DiagnosticSignals, EpistemicAudit

READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "inspect_data",
        "full_diagnosis",
        "epistemic_audit",
        "verify_capsule",
        "audit_mediation",
        "audit_eiv",
        "read_result",
        "read_run",
        "trend",
        "trend_breaks",
        "list_examples",
        "jobs",
        "job_status",
        "api_help",
        "view_figure",
        "model_fit",
        "normalised",
        "decomposition",
        "rolling_reading",
        "pdp_reading",
        "scm_reading",
        "results",
        "polar_plot",
    }
)
RUN_ONLY_TOOLS: frozenset[str] = frozenset({"normalise"})
TABLE_ONLY_TOOLS: frozenset[str] = frozenset(
    {"inspect_data", "propose_setup", "train", "decompose", "audit_mediation", "audit_eiv"}
)
ANY_RESULT_TOOLS: frozenset[str] = frozenset({"read_result", "trend", "full_diagnosis"})
MULTIMODAL_API_PROVIDERS: frozenset[str] = frozenset(
    {"anthropic", "openai", "gemini", "google", "openrouter", "xai"}
)
_STAGE_BRIEF_CACHE: dict[str, tuple[float, str, str]] = {}
_STAGE_BRIEF_LOCK = threading.Lock()


def _ctx_paths(ctx: Mapping[str, Any]) -> tuple[str, str, str, str]:
    tbl = ctx.get("table")
    table_path = (str(tbl.get("path") or "").strip() if isinstance(tbl, Mapping) else "") or str(
        ctx.get("data") or ""
    ).strip()
    return (
        table_path,
        str(ctx.get("run") or "").strip(),
        str(ctx.get("results") or "").strip(),
        str(ctx.get("decomposition") or "").strip(),
    )


def inspect_workspace_stage(ctx: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(stage, compact_summary)`` for the current workspace context."""
    table_path, run_path, res_path, dec_path = _ctx_paths(ctx)
    if dec_path:
        return "decomposed", f"decomposition ready ({os.path.basename(dec_path)})"
    if res_path:
        return "normalised", f"normalised series ({os.path.basename(res_path)})"
    if run_path:
        return "trained", f"trained run ({os.path.basename(run_path)})"
    if table_path:
        tgt = str(ctx.get("target") or "").strip()
        return "table", f"table {os.path.basename(table_path)}" + (
            f" (target={tgt})" if tgt else ""
        )
    return "none", ""


def active_store_jobs_brief(tools: Any) -> list[str]:
    """Compact summary of any currently queued/running jobs in the shared JobStore."""
    store = getattr(tools, "store", None)
    if store is None or not hasattr(store, "list"):
        return []
    out: list[str] = []
    try:
        for job in store.list(limit=8):
            st = str(job.get("state") or "")
            if st in ("queued", "running"):
                prog = str(job.get("progress_line") or "").strip()
                out.append(
                    f"{job.get('kind') or 'job'} job {job.get('id') or job.get('job_id') or '?'} ({st}{': ' + prog if prog else ''})"
                )
    except Exception:  # noqa: BLE001
        return []
    return out[:3]


def filter_tools_by_stage(
    specs: list[Any], *, ctx: Mapping[str, Any], last_run: str = ""
) -> list[Any]:
    """Prune tool specs to only those valid for the active workspace stage."""
    table_path, run_path, res_path, dec_path = _ctx_paths(ctx)
    has_table, has_run = bool(table_path), bool(run_path or last_run)
    has_any = has_table or has_run or bool(res_path or dec_path)

    def _allowed(spec: Any) -> bool:
        name = getattr(spec, "name", getattr(spec, "__name__", ""))
        if name in RUN_ONLY_TOOLS:
            return has_run
        if name in TABLE_ONLY_TOOLS:
            return has_table
        if name in ("full_diagnosis", "read_result", "trend", "view_figure", "propose_save"):
            return has_any
        return True

    return [s for s in specs if _allowed(s)]


def run_full_diagnosis(
    tools: Any,
    ctx: Mapping[str, Any],
    *,
    last_run: str = "",
    render_figure: Callable[[str, int], str] | None = None,
    include_figures: bool = False,
    is_multimodal_api: bool = False,
) -> str:
    """Execute core normet diagnostics concurrently and assemble one cohesive dossier."""
    table_path, run_path, res_path, dec_path = _ctx_paths(ctx)
    active_run = run_path or last_run
    target = str(ctx.get("target") or "").strip() or None

    def _safe(label: str, fn: Callable[[], str], limit: int = 2200) -> tuple[str, str]:
        try:
            txt = str(fn() or "").strip()
            return label, (
                txt[:limit].rstrip() + "\n… [truncated; call the specific tool for full detail]"
            ) if len(txt) > limit else txt
        except Exception as exc:  # noqa: BLE001
            return label, f"(unavailable: {exc})"

    tasks: list[tuple[str, Callable[[], str], int]] = []
    if active_run and os.path.isfile(active_run) and callable(getattr(tools, "read_run", None)):
        tasks.append(("1. Model Fit & Run Summary", lambda: tools.read_run(active_run), 2400))
    elif table_path and callable(getattr(tools, "inspect_data", None)):
        tasks.append(
            ("1. Dataset Summary", lambda: tools.inspect_data(table_path, target=target), 2400)
        )
    if res_path and os.path.isfile(res_path):
        if callable(getattr(tools, "read_result", None)):
            tasks.append(
                (
                    "2. Normalised Series Summary",
                    lambda: tools.read_result(res_path, "normalised"),
                    2000,
                )
            )
        if callable(getattr(tools, "trend", None)):
            tasks.append(
                (
                    "3. Trend Analysis (Mann-Kendall & Theil-Sen)",
                    lambda: tools.trend(res_path, column="normalised"),
                    1800,
                )
            )
    if table_path and target and os.path.isfile(table_path):
        if callable(getattr(tools, "audit_mediation", None)):
            tasks.append(
                (
                    "4. Causal-Physics Thermal Mediation Audit (T -> E -> Y)",
                    lambda: tools.audit_mediation(table_path, target=target),
                    1800,
                )
            )
        if callable(getattr(tools, "audit_eiv", None)):
            tasks.append(
                (
                    "5. Causal-Physics Diurnal BLH EIV Audit",
                    lambda: tools.audit_eiv(table_path, target=target),
                    1800,
                )
            )
    if dec_path and os.path.isfile(dec_path) and callable(getattr(tools, "read_result", None)):
        tasks.append(
            ("6. Decomposition Summary", lambda: tools.read_result(dec_path, "decomposition"), 1800)
        )
    if not tasks:
        raise ValueError(
            "nothing is open to diagnose: load a data table, trained run, or normalised series"
        )

    with ThreadPoolExecutor(max_workers=min(len(tasks), 5)) as pool:
        futs = [pool.submit(_safe, lbl, fn, lim) for lbl, fn, lim in tasks]
        dossier = "\n\n".join(f"### {lbl}\n{body}" for lbl, body in (f.result() for f in futs))

    lower_d = dossier.lower()
    has_flag = any(
        tok in lower_d
        for tok in (
            "warn",
            "weak",
            "leakage",
            "mediation",
            "attenuation",
            "estimand c",
            "simex",
            "fail",
        )
    )
    if render_figure is not None and (bool(include_figures) or (is_multimodal_api and has_flag)):
        attached: list[str] = []
        for fig_kind in ("model", "normalised") if active_run else ("normalised",):
            try:
                attached.append(f"{fig_kind}: {render_figure(fig_kind, 105)}")
            except Exception:  # noqa: BLE001
                pass
        if attached:
            dossier += "\n\n### Visual Figures Attached\n" + "\n".join(f"- {a}" for a in attached)
    return dossier


def run_structured_diagnosis(
    tools: Any,
    ctx: Mapping[str, Any],
    *,
    last_run: str = "",
    claim_kind: ClaimKind = "general",
    **options: Any,
) -> tuple[str, DiagnosticSignals, EpistemicAudit]:
    """Preserve the text dossier and evaluate the underlying objects directly."""
    from ..core.epistemic import evaluate_epistemic_audit, extract_diagnostic_signals

    text = run_full_diagnosis(tools, ctx, last_run=last_run, **options)
    table, path, results, _ = _ctx_paths(ctx)
    run = None
    if (path or last_run) and callable(getattr(tools, "_run", None)):
        run = tools._run(path or last_run)
    diag = ctx.get("diagnostics")
    if (
        diag is None
        and run is not None
        and run.df_prep is not None
        and "normalised" in getattr(run.result, "columns", ())
    ):
        from ..analysis.diagnostics import diagnose_normalisation

        diag = diagnose_normalisation(run.result, run.df_prep, met_cols=ctx.get("met_cols"))
    elif diag is None and table and results and callable(getattr(tools, "_table", None)):
        from ..analysis.diagnostics import diagnose_normalisation
        from .readings import role

        data = tools._table(tools.path(table))
        met_cols = ctx.get("met_cols") or [
            str(c) for c in data if role(str(c)) == "met" and c != ctx.get("target")
        ]
        diag = diagnose_normalisation(tools._table(tools.path(results)), data, met_cols=met_cols)
    signals = extract_diagnostic_signals(
        diag,
        run=run,
        mediation=ctx.get("mediation"),
        eiv=ctx.get("eiv"),
        rollout=ctx.get("rollout"),
        scm_result=ctx.get("scm_result"),
        cutoff=ctx.get("cutoff"),
        stats=ctx.get("stats"),
    )
    return text, signals, evaluate_epistemic_audit(signals, claim_kind=claim_kind)


__all__ = [
    "ANY_RESULT_TOOLS",
    "MULTIMODAL_API_PROVIDERS",
    "READ_ONLY_TOOLS",
    "RUN_ONLY_TOOLS",
    "TABLE_ONLY_TOOLS",
    "active_store_jobs_brief",
    "filter_tools_by_stage",
    "inspect_workspace_stage",
    "run_full_diagnosis",
    "run_structured_diagnosis",
]
