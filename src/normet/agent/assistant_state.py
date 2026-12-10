"""Workspace-stage classification, dynamic tool gating, and parallel diagnosis helpers.

1:1 architecture parity with `cume`'s `assistant_state.py`, adapted for normet's
de-weathering and causal-physics workflow (table -> trained run -> normalised ->
decomposed -> trend / mediation / EIV diagnostics).
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

#: Read-only tools safe for concurrent execution when a model emits multiple calls in one turn.
READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "inspect_data",
        "full_diagnosis",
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
        # Qt WindowTools read-only readings:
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

#: Tools that strictly require an active trained run archive.
RUN_ONLY_TOOLS: frozenset[str] = frozenset({"normalise"})

#: Tools that strictly require an open data table.
TABLE_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "inspect_data",
        "propose_setup",
        "train",
        "decompose",
        "audit_mediation",
        "audit_eiv",
    }
)

#: Tools that require either a run archive or a result table.
ANY_RESULT_TOOLS: frozenset[str] = frozenset({"read_result", "trend", "full_diagnosis"})

#: API providers supporting multimodal image attachments from ``view_figure`` / ``full_diagnosis``.
MULTIMODAL_API_PROVIDERS: frozenset[str] = frozenset(
    {
        "anthropic",
        "openai",
        "gemini",
        "google",
        "openrouter",
        "xai",
    }
)

_STAGE_BRIEF_CACHE: dict[str, tuple[float, str, str]] = {}
_STAGE_BRIEF_LOCK = threading.Lock()


def _ctx_paths(ctx: Mapping[str, Any]) -> tuple[str, str, str, str]:
    tbl = ctx.get("table")
    table_path = (
        str(tbl.get("path") or "").strip() if isinstance(tbl, Mapping) else ""
    ) or str(ctx.get("data") or "").strip()
    run_path = str(ctx.get("run") or "").strip()
    res_path = str(ctx.get("results") or "").strip()
    dec_path = str(ctx.get("decomposition") or "").strip()
    return table_path, run_path, res_path, dec_path


def inspect_workspace_stage(ctx: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(stage, compact_summary)`` for the current workspace context.

    ``stage`` is one of ``"none"``, ``"table"``, ``"trained"``, ``"normalised"``,
    ``"decomposed"``. Never raises.
    """
    table_path, run_path, res_path, dec_path = _ctx_paths(ctx)
    if dec_path:
        return "decomposed", f"decomposition ready ({os.path.basename(dec_path)})"
    if res_path:
        return "normalised", f"normalised series ({os.path.basename(res_path)})"
    if run_path:
        return "trained", f"trained run ({os.path.basename(run_path)})"
    if table_path:
        name = os.path.basename(table_path)
        tgt = str(ctx.get("target") or "").strip()
        return "table", f"table {name}" + (f" (target={tgt})" if tgt else "")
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
                jid = job.get("id") or job.get("job_id") or "?"
                kind = job.get("kind") or "job"
                prog = str(job.get("progress_line") or "").strip()
                desc = f"{kind} job {jid} ({st}" + (f": {prog}" if prog else "") + ")"
                out.append(desc)
    except Exception:  # noqa: BLE001
        return []
    return out[:3]


def filter_tools_by_stage(
    specs: list[Any],
    *,
    ctx: Mapping[str, Any],
    last_run: str = "",
) -> list[Any]:
    """Prune tool specs to only those valid for the active workspace stage.

    Eliminates premature ``ValueError`` calls (e.g. calling ``normalise`` before
    a run exists, or ``inspect_data`` with no table loaded).
    """
    table_path, run_path, res_path, dec_path = _ctx_paths(ctx)
    has_table = bool(table_path)
    has_run = bool(run_path or last_run)
    has_any_res = bool(has_run or res_path or dec_path)

    def _allowed(spec: Any) -> bool:
        name = getattr(spec, "name", getattr(spec, "__name__", ""))
        if name in RUN_ONLY_TOOLS:
            return has_run
        if name in TABLE_ONLY_TOOLS:
            return has_table
        if name == "full_diagnosis":
            return has_table or has_any_res
        if name in ("read_result", "trend"):
            return has_any_res or has_table
        if name == "view_figure":
            return has_any_res or has_table
        if name == "propose_save":
            return has_any_res or has_table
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
    """Execute core normet diagnostics concurrently and assemble one cohesive dossier.

    Runs in parallel (where applicable for the current workspace stage):
    1. Trained run fit / testing metrics (``read_run``) or table inspection (``inspect_data``)
    2. Normalised series summary (``read_result``)
    3. Mann-Kendall / Theil-Sen trend test (``trend``)
    4. Causal-physics thermal mediation audit (``audit_mediation``: ``T -> E -> Y``)
    5. Causal-physics diurnal BLH EIV audit (``audit_eiv``: nocturnal proxy leakage)
    """
    table_path, run_path, res_path, dec_path = _ctx_paths(ctx)
    active_run = run_path or last_run
    target = str(ctx.get("target") or "").strip() or None

    def _safe(label: str, fn: Callable[[], str], limit: int = 2200) -> tuple[str, str]:
        try:
            txt = str(fn() or "").strip()
            if len(txt) > limit:
                txt = (
                    txt[:limit].rstrip()
                    + "\n… [truncated; call the specific tool for full detail]"
                )
            return label, txt
        except Exception as exc:  # noqa: BLE001
            return label, f"(unavailable: {exc})"

    tasks: list[tuple[str, Callable[[], str], int]] = []
    if active_run and os.path.isfile(active_run) and callable(getattr(tools, "read_run", None)):
        tasks.append(("1. Model Fit & Run Summary", lambda: tools.read_run(active_run), 2400))
    elif table_path and callable(getattr(tools, "inspect_data", None)):
        tasks.append(
            (
                "1. Dataset Summary",
                lambda: tools.inspect_data(table_path, target=target),
                2400,
            )
        )

    if res_path and os.path.isfile(res_path) and callable(getattr(tools, "read_result", None)):
        tasks.append(
            (
                "2. Normalised Series Summary",
                lambda: tools.read_result(res_path, "normalised"),
                2000,
            )
        )
    if res_path and os.path.isfile(res_path) and callable(getattr(tools, "trend", None)):
        tasks.append(
            (
                "3. Trend Analysis (Mann-Kendall & Theil-Sen)",
                lambda: tools.trend(res_path, column="normalised"),
                1800,
            )
        )
    if (
        table_path
        and target
        and os.path.isfile(table_path)
        and callable(getattr(tools, "audit_mediation", None))
    ):
        tasks.append(
            (
                "4. Causal-Physics Thermal Mediation Audit (T -> E -> Y)",
                lambda: tools.audit_mediation(table_path, target=target),
                1800,
            )
        )
    if (
        table_path
        and target
        and os.path.isfile(table_path)
        and callable(getattr(tools, "audit_eiv", None))
    ):
        tasks.append(
            (
                "5. Causal-Physics Diurnal BLH EIV Audit",
                lambda: tools.audit_eiv(table_path, target=target),
                1800,
            )
        )
    if dec_path and os.path.isfile(dec_path) and callable(getattr(tools, "read_result", None)):
        tasks.append(
            (
                "6. Decomposition Summary",
                lambda: tools.read_result(dec_path, "decomposition"),
                1800,
            )
        )

    if not tasks:
        raise ValueError(
            "nothing is open to diagnose: load a data table, trained run, or normalised series"
        )

    sections: list[str] = []
    with ThreadPoolExecutor(max_workers=min(len(tasks), 5)) as pool:
        futs = [pool.submit(_safe, lbl, fn, lim) for lbl, fn, lim in tasks]
        for fut in futs:
            lbl, body = fut.result()
            sections.append(f"### {lbl}\n{body}")

    dossier = "\n\n".join(sections)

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
        fig_kinds = ("model", "normalised") if active_run else ("normalised",)
        for fig_kind in fig_kinds:
            try:
                cap = render_figure(fig_kind, 105)
                attached.append(f"{fig_kind}: {cap}")
            except Exception:  # noqa: BLE001
                pass
        if attached:
            dossier += "\n\n### Visual Figures Attached\n" + "\n".join(f"- {a}" for a in attached)

    return dossier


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
]
