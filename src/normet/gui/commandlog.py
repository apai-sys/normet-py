"""What the window did, written as the normet calls that do the same.

Every action that decides a result
-- opening a table, training, normalising, decomposing, a rolling run, partial
dependence -- is recorded as the call that performs it, so an analysis done by
clicking can be repeated, changed and handed on as a script.

An entry is written from the call the window actually made -- the function and
the arguments its task was started with -- and only once that task succeeded:
the log says what happened, not what the panel shows now. The tables and the
model the window passes are named as the script names them (``df``,
``df_prep``, ``model``). Where the window did something no call expresses (a
table from the Data Studio, held only in memory), the entry says so in a note
instead of a line that would quietly do something else.
``tests/test_command_log.py`` runs the script this module writes and compares
it with the window's own result.
"""

from __future__ import annotations

import datetime
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

#: Width the generated code wraps at.
WIDTH = 88


def literal(value: Any) -> str:
    """A Python literal for a parameter value, exact enough to re-run."""
    if isinstance(value, (np.bool_, bool)):
        return repr(bool(value))
    if isinstance(value, np.integer):
        return repr(int(value))
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        if value != value:
            return "float('nan')"
        if value in (float("inf"), float("-inf")):
            return f"float('{'-' if value < 0 else ''}inf')"
        # repr round-trips, but 0.30000000000000004 reads as a mistake: 12 digits
        # keep every value a person types and drop the float noise.
        short = round(value, 12)
        return repr(int(short) if short == int(short) and abs(short) < 1e15 else short)
    if isinstance(value, np.ndarray):
        return "[" + ", ".join(literal(v) for v in value.tolist()) + "]"
    if isinstance(value, list):
        return "[" + ", ".join(literal(v) for v in value) + "]"
    if isinstance(value, tuple):
        inner = ", ".join(literal(v) for v in value)
        return f"({inner},)" if len(value) == 1 else f"({inner})"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{literal(k)}: {literal(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (pd.Timestamp, datetime.datetime, datetime.date)):
        return repr(str(value))
    return repr(value)


def call(
    target: str | None,
    name: str,
    positional: Sequence[str] = (),
    keywords: Sequence[tuple[str, str]] = (),
) -> str:
    """``target = name(positional, keyword=…)``, wrapped under the open bracket."""
    args = list(positional) + [f"{k}={v}" for k, v in keywords]
    head = f"{target} = {name}(" if target else f"{name}("
    one = head + ", ".join(args) + ")"
    if len(one) <= WIDTH or len(args) < 2:
        return one
    pad = " " * len(head)
    lines: list[str] = []
    current = head + args[0] + ("," if len(args) > 1 else ")") + " "
    for i, arg in enumerate(args[1:], start=1):
        piece = arg + ("," if i < len(args) - 1 else ")")
        if len(current) + len(piece) + 1 > WIDTH:
            lines.append(current.rstrip())
            current = pad
        current += piece + " "
    lines.append(current.rstrip())
    return "\n".join(lines)


@dataclass
class Entry:
    """One action: its heading, the code that repeats it, and what the code leaves out."""

    title: str
    code: str
    notes: tuple[str, ...] = ()
    imports: tuple[str, ...] = ()  # whole import lines this entry needs
    when: str = ""

    def text(self) -> str:
        """The entry as the panel shows it: heading, notes, code."""
        head = f"# {self.when}  {self.title}" if self.when else f"# {self.title}"
        return "\n".join([head, *(f"#   {n}" for n in self.notes), self.code])


@dataclass
class CommandLog:
    """The session's actions in order, as a panel listing and as a runnable script."""

    entries: list[Entry] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, entry: Entry | None) -> Entry | None:
        """Record *entry* (None is ignored, so a caller may hand over what it has)."""
        if entry is None:
            return None
        if not entry.when:
            entry.when = datetime.datetime.now().strftime("%H:%M:%S")
        self.entries.append(entry)
        return entry

    def clear(self) -> None:
        self.entries.clear()

    def text(self) -> str:
        """What the panel shows."""
        if not self.entries:
            return (
                "# Nothing yet. Open a table and run a step: every action appears here as\n"
                "# the normet call that repeats it, and Save as Script… writes them out."
            )
        return "\n\n".join(e.text() for e in self.entries)

    def script(self, *, title: str = "") -> str:
        """The log as a file that runs: a header, the imports it needs, the entries."""
        imports: list[str] = []
        for e in self.entries:
            imports += [i for i in e.imports if i not in imports]
        try:
            from normet import __version__ as version
        except Exception:  # pragma: no cover
            version = "?"
        when = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        head = [
            '"""' + (title or "A normet session") + ".",
            "",
            f"Written by normet {version} on {when}, from the window's command log.",
            "Every command is the call behind one action, in the order they were taken;",
            "running this file repeats the analysis.",
            '"""',
        ]
        body = "\n\n".join(e.text() for e in self.entries)
        return "\n".join([*head, "", *sorted(imports), "", body]) + "\n"


# -- the window's actions, as entries -------------------------------------------------------
def open_table(path: str, zone: str | None = None) -> Entry:
    """A table file read as the window reads one (:func:`normet.io.read_time_series`):
    its times found, parsed and named 'date', and put on UTC from ``zone``."""
    call = f"df = read_time_series({literal(path)}"
    call += f", zone={literal(zone)})" if zone and zone.upper() != "UTC" else ")"
    return Entry("Open data", call, imports=("from normet.io import read_time_series",))


def attach_table(
    path: str,
    zone: str | None = None,
    columns: Sequence[str] = (),
    exclude_lines: Sequence[str] = (),
) -> Entry:
    """Meteorology read from its own table and joined to ``df`` by timestamp, as the
    Data tab's Attach meteorology… does: the named columns, left-joined on 'date'.
    Where rows are left out, the exclusion is applied again so ``df_kept`` is the
    attached table without them."""
    call = f"met = read_time_series({literal(path)}"
    call += f", zone={literal(zone)})" if zone and zone.upper() != "UTC" else ")"
    cols = [str(c) for c in columns]
    call += (
        "\nmet = met.dropna(subset=['date']).drop_duplicates('date').set_index('date')\n"
        f"df = df.merge(met[{literal(cols)}].reset_index(), on='date', how='left', "
        "validate='many_to_one')"
    )
    notes = [f"columns attached: {', '.join(cols)}"]
    if exclude_lines:
        call += "\n" + exclude(exclude_lines).code
        notes.append("The rows left out were applied to the attached table again.")
    return Entry(
        f"Attach meteorology — {os.path.basename(path)}",
        call,
        imports=("from normet.io import read_time_series",),
        notes=tuple(notes),
    )


def load_example(example: Any = None) -> Entry:
    """An example as the window loads one (``._examples.EXAMPLES``); the synthetic site
    where none is named."""
    if example is None:
        from ._examples import EXAMPLES

        example = EXAMPLES["synthetic"]
    title = "Load example data" if example.key == "synthetic" else f"Load example: {example.title}"
    return Entry(title, example.code, imports=example.imports)


def exclude(lines: Sequence[str]) -> Entry:
    """The rows the Data tab's Exclude box leaves out of every step: the table as loaded
    (``df``) without them, as ``df_kept`` -- which the steps after it read. Cleared, every
    row is kept again."""
    if not lines:
        return Entry("Keep every row", "df_kept = df", notes=("The Exclude box was cleared.",))
    from ._data_tab import parse_exclusions

    spans = parse_exclusions(lines)
    conds = "\n    | ".join(
        f'df["date"].between({literal(str(a))}, {literal(str(b))})' for a, b in spans
    )
    return Entry(
        "Leave rows out",
        f"left_out = (\n    {conds}\n)\ndf_kept = df[~left_out].reset_index(drop=True)",
        notes=tuple(f"left out: {line}" for line in lines),
    )


def from_memory(label: str) -> Entry:
    """A table the window was handed in memory (the Data Studio's), which no call reads."""
    return Entry(
        f"Table from {label}",
        "df = pd.read_csv('<the table, saved as CSV>')  # replace with its path",
        notes=(
            "This table was handed to the window in memory, not read from a file.",
            "Save it as CSV where it was made (Data Studio → Save CSV) and read it here.",
        ),
        imports=("import pandas as pd",),
    )


#: The calls the window's tasks make, by function: (title, what the result is
#: assigned to, the import line, a note where the call is the GUI's own helper).
_KNOWN: dict[str, tuple[str, str, str, str]] = {
    "normet.model.train.build_model": (
        "Train model",
        "df_prep, model",
        "from normet import build_model",
        "",
    ),
    "normet.analysis.normalise.normalise": (
        "Normalise",
        "normalised",
        "from normet import normalise",
        "",
    ),
    "normet.analysis.decomposition.decompose": (
        "Decompose",
        "decomposition",
        "from normet import decompose",
        "",
    ),
    "normet.analysis.rolling.rolling": (
        "Rolling normalisation",
        "rolled",
        "from normet import rolling",
        "",
    ),
    "normet.analysis.pdp.pdp": ("Partial dependence", "pd_values", "from normet import pdp", ""),
    "normet.gui._chronos.load_estimator": (
        "Load Chronos",
        "df_prep, model",
        "from normet.gui._chronos import load_estimator",
        "The GUI's own helper around normet.foundation.ChronosEstimator.",
    ),
    "normet.gui._chronos.deweather": (
        "De-weather (Chronos)",
        "normalised",
        "from normet.gui._chronos import deweather",
        "The GUI's own helper around ChronosEstimator.deweather.",
    ),
    "normet.gui._chronos.finetune": (
        "Fine-tune Chronos",
        "model",
        "from normet.gui._chronos import finetune",
        "The GUI's own helper around ChronosEstimator.finetune.",
    ),
    "normet.gui._chronos.load_saved_session": (
        "Load saved Chronos",
        "df_prep, model",
        "from normet.gui._chronos import load_saved_session",
        "The GUI's own helper around ChronosEstimator.load.",
    ),
    "normet.gui._multiscale.compute_multiscale": (
        "Multi-scale decomposition",
        "multiscale",
        "from normet.gui._multiscale import compute_multiscale",
        "The GUI's own helper over normet.rolling at three window widths.",
    ),
    "normet.gui._trend.trend_call": (
        "Trend analysis",
        "trend_result",
        "from normet.gui._trend import trend_call",
        "The GUI's own helper around normet.trend on the series the window holds.",
    ),
    "normet.gui._trend.trend_breaks_call": (
        "Segmented trend analysis",
        "trend_result",
        "from normet.gui._trend import trend_breaks_call",
        "The GUI's own helper around normet.detect_trend_breaks on the series the "
        "window holds ('long-term' is its separated long-term component, not a "
        "table column).",
    ),
    "normet.gui._run_analyse.events_call": (
        "Find events",
        "scores, events",
        "from normet.gui._run_analyse import events_call",
        "The GUI's own helper around normet.anomaly_scores and normet.detect_events "
        "on the series the window holds ('long-term' is its separated long-term "
        "component, not a table column).",
    ),
    "normet.gui._run_analyse.normalise_ox_frame": (
        "Normalise (Ox–NOx)",
        "normalised",
        "from normet.gui._run_analyse import normalise_ox_frame",
        "The GUI's own helper around normet.normalise_ox_invariant; returns the O3 "
        "block as the observed/normalised columns the tab plots.",
    ),
    "normet.gui._run_analyse.normalise_regime_frame": (
        "Normalise (regime)",
        "normalised",
        "from normet.gui._run_analyse import normalise_regime_frame",
        "The GUI's own helper around normet.normalise_regime_conditioned.",
    ),
    "normet.gui._run_analyse.dml_normalise_frame": (
        "Normalise (DML)",
        "normalised",
        "from normet.gui._run_analyse import dml_normalise_frame",
        "The GUI's own helper around normet.dml_normalise; the prepared frame's "
        "'value' column is the target.",
    ),
    "normet.gui._run_analyse.world_model_frame": (
        "Normalise (world model)",
        "normalised",
        "from normet.gui._run_analyse import world_model_frame",
        "The GUI's own helper around normet.world_model.fit_world_model and "
        "SeparableWorldModel.normalise; the returned observed/normalised/factual "
        "frame is what the tab plots.",
    ),
    "normet.gui.network_window.network_call": (
        "Fit the network",
        "network",
        "from normet.gui.network_window import network_call",
        "The GUI's own helper around normet.world_model.MultisiteWorldModel; the value "
        "is its decomposition, which the Network Studio draws.",
    ),
    "normet.gui._run_analyse.separability_call": (
        "Separability check",
        "diagnostics",
        "from normet.gui._run_analyse import separability_call",
        "The GUI's own helper around normet.diagnose_normalisation; its report is the "
        "counterfactual certificate, not a result the later steps read.",
    ),
    "normet.gui._run_analyse.normalise_path_frame": (
        "Normalise (path conditional)",
        "normalised",
        "from normet.gui._run_analyse import normalise_path_frame",
        "The GUI's own helper around normet.normalise_path_conditional; resamples "
        "pure dispersion variables conditionally on thermal variables P(M_disp | M_dual).",
    ),
    "normet.gui._run_analyse.normalise_tracer_frame": (
        "Normalise (tracer ratio)",
        "normalised",
        "from normet.gui._run_analyse import normalise_tracer_frame",
        "The GUI's own helper around normet.normalise_tracer_ratio; algebraically "
        "cancels physical dispersion via a co-emitted conservative tracer.",
    ),
    "normet.gui._run_analyse.simex_deweather_frame": (
        "Normalise (SIMEX EIV)",
        "normalised",
        "from normet.gui._run_analyse import simex_deweather_frame",
        "The GUI's own helper around normet.simex_deweather; extrapolates back to "
        "zero covariate measurement error.",
    ),
    "normet.gui._run_analyse.mediation_audit_call": (
        "Thermal mediation audit",
        "mediation_audit",
        "from normet.gui._run_analyse import mediation_audit_call",
        "The GUI's own helper around normet.audit_thermal_mediation (RKD/HDD test).",
    ),
    "normet.gui._run_analyse.diurnal_eiv_audit_call": (
        "Diurnal EIV audit",
        "eiv_audit",
        "from normet.gui._run_analyse import diurnal_eiv_audit_call",
        "The GUI's own helper around normet.audit_diurnal_eiv (afternoon vs. nocturnal BLH audit).",
    ),
    "normet.gui._run_analyse.fuse_blh_call": (
        "Fuse latent BLH",
        "fused_blh",
        "from normet.gui._run_analyse import fuse_blh_call",
        "The GUI's own helper around normet.fuse_latent_blh (zero-sonde RTS Kalman BLH fusion).",
    ),
    "normet.gui._run_analyse.jepa_events_call": (
        "Events (latent)",
        "scores, events",
        "from normet.gui._run_analyse import jepa_events_call",
        "The GUI's own helper around normet.world_model.LatentJEPA; the scores are "
        "in-sample latent innovations, so a burst that dominates the fit is under-stated.",
    ),
    "normet.gui._run_analyse.icn_decompose_frame": (
        "Decompose (ICN)",
        "decomposition, icn_summary",
        "from normet.gui._run_analyse import icn_decompose_frame",
        "The GUI's own helper around normet.icn_decompose; the second value is its "
        "interaction summary.",
    ),
    "normet.gui._run_analyse.shapley_interactions_frame": (
        "Shapley interactions",
        "decomposition, interaction_summary",
        "from normet.gui._run_analyse import shapley_interactions_frame",
        "The GUI's own helper around normet.shapley_interactions; the second value is "
        "its interaction summary.",
    ),
    "normet.analysis.uncertainty.decompose_uncertainty": (
        "Uncertainty decomposition",
        "uncertainty",
        "from normet import decompose_uncertainty",
        "",
    ),
}


def _qualname(fn: Callable[..., Any]) -> str:
    return f"{getattr(fn, '__module__', '')}.{getattr(fn, '__name__', '')}"


def task(
    fn: Callable[..., Any],
    args: Sequence[Any],
    kwargs: dict[str, Any],
    names: Sequence[tuple[Any, str]],
) -> Entry | None:
    """The entry for a task the window ran: ``fn(*args, **kwargs)``.

    *names* pairs each object the window holds (its tables, its model, a
    series of a result) with the expression the script names it by; an
    argument found there is written as that name, by identity. A function the
    log does not know (nothing but the calls above decide a result) gives None.
    """
    known = _KNOWN.get(_qualname(fn))
    if known is None:
        return None
    title, target, imp, note = known
    notes = [note] if note else []

    def render(value: Any) -> str:
        for obj, name in names:
            if value is obj:
                return name
        if isinstance(value, (pd.DataFrame, pd.Series)) or (
            hasattr(value, "__dict__") and not isinstance(value, type)
        ):
            notes.append(f"An object the window held ({type(value).__name__}) is not named here.")
            return "None  # " + type(value).__name__
        return literal(value)

    positional = [render(a) for a in args]
    keywords = [(k, render(v)) for k, v in kwargs.items() if k != "verbose"]
    return Entry(
        title, call(target, fn.__name__, positional, keywords), notes=tuple(notes), imports=(imp,)
    )
