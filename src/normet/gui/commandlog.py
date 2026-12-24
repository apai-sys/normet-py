"""Reproducible Python command log recording every successful GUI analysis action."""

from __future__ import annotations

import datetime
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

WIDTH = 88


def literal(value: Any) -> str:
    """Format a parameter value as a clean, runnable Python literal."""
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
        short = round(value, 12)
        return repr(int(short) if short == int(short) and abs(short) < 1e15 else short)
    if isinstance(value, (np.ndarray, list)):
        items = value.tolist() if isinstance(value, np.ndarray) else value
        return "[" + ", ".join(literal(v) for v in items) + "]"
    if isinstance(value, tuple):
        inner = ", ".join(literal(v) for v in value)
        return f"({inner},)" if len(value) == 1 else f"({inner})"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{literal(k)}: {literal(v)}" for k, v in value.items()) + "}"
    return (
        repr(str(value))
        if isinstance(value, (pd.Timestamp, datetime.datetime, datetime.date))
        else repr(value)
    )


def call(
    target: str | None,
    name: str,
    positional: Sequence[str] = (),
    keywords: Sequence[tuple[str, str]] = (),
) -> str:
    """Render ``target = name(positional, kw=...)`` wrapped at WIDTH."""
    args = [*positional, *(f"{k}={v}" for k, v in keywords)]
    head = f"{target} = {name}(" if target else f"{name}("
    one = head + ", ".join(args) + ")"
    if len(one) <= WIDTH or len(args) < 2:
        return one
    pad, lines, cur = " " * len(head), [], head + args[0] + ("," if len(args) > 1 else ")") + " "
    for i, arg in enumerate(args[1:], start=1):
        piece = arg + ("," if i < len(args) - 1 else ")")
        if len(cur) + len(piece) + 1 > WIDTH:
            lines.append(cur.rstrip())
            cur = pad
        cur += piece + " "
    lines.append(cur.rstrip())
    return "\n".join(lines)


@dataclass
class Entry:
    """One recorded action with heading, runnable Python code, notes, and imports."""

    title: str
    code: str
    notes: tuple[str, ...] = ()
    imports: tuple[str, ...] = ()
    when: str = ""

    def text(self) -> str:
        head = f"# {self.when}  {self.title}" if self.when else f"# {self.title}"
        return "\n".join([head, *(f"#   {n}" for n in self.notes), self.code])


@dataclass
class CommandLog:
    """Ordered session action log rendered as panel text or a standalone Python script."""

    entries: list[Entry] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, entry: Entry | None) -> Entry | None:
        if entry is None:
            return None
        if not entry.when:
            entry.when = datetime.datetime.now().strftime("%H:%M:%S")
        self.entries.append(entry)
        return entry

    def clear(self) -> None:
        self.entries.clear()

    def text(self) -> str:
        return (
            "\n\n".join(e.text() for e in self.entries)
            if self.entries
            else "# Nothing yet. Open a table and run a step: every action appears here as\n# the normet call that repeats it, and Save as Script… writes them out."
        )

    def script(self, *, title: str = "") -> str:
        imports = list(dict.fromkeys(i for e in self.entries for i in e.imports))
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
        return (
            "\n".join(
                [*head, "", *sorted(imports), "", "\n\n".join(e.text() for e in self.entries)]
            )
            + "\n"
        )


def _read_ts_code(var: str, path: str, zone: str | None) -> str:
    return f"{var} = read_time_series({literal(path)}" + (
        f", zone={literal(zone)})" if zone and zone.upper() != "UTC" else ")"
    )


def open_table(path: str, zone: str | None = None) -> Entry:
    return Entry(
        "Open data",
        _read_ts_code("df", path, zone),
        imports=("from normet.io import read_time_series",),
    )


def attach_table(
    path: str,
    zone: str | None = None,
    columns: Sequence[str] = (),
    exclude_lines: Sequence[str] = (),
) -> Entry:
    cols = [str(x) for x in columns]
    c = (
        _read_ts_code("met", path, zone)
        + f"\nmet = met.dropna(subset=['date']).drop_duplicates('date').set_index('date')\ndf = df.merge(met[{literal(cols)}].reset_index(), on='date', how='left', validate='many_to_one')"
    )
    notes = [f"columns attached: {', '.join(cols)}"]
    if exclude_lines:
        c += "\n" + exclude(exclude_lines).code
        notes.append("The rows left out were applied to the attached table again.")
    return Entry(
        f"Attach meteorology — {os.path.basename(path)}",
        c,
        imports=("from normet.io import read_time_series",),
        notes=tuple(notes),
    )


def load_example(example: Any = None) -> Entry:
    if example is None:
        from ._examples import EXAMPLES

        example = EXAMPLES["synthetic"]
    return Entry(
        "Load example data" if example.key == "synthetic" else f"Load example: {example.title}",
        example.code,
        imports=example.imports,
    )


def derive(
    title: str,
    fn: str,
    keywords: Sequence[tuple[str, Any]],
    *,
    exclude_lines: Sequence[str] = (),
    result_df: bool = False,
    whole: bool = False,
) -> Entry:
    """An Entry for columns ``normet.<fn>`` adds to the open table.

    *whole* functions read every row; the others read the rows kept, and what they make
    is put back beside the rows left out.
    """
    tail = ".df" if result_df else ""
    kept = bool(exclude_lines) and not whole
    c = call("made", fn, ["df_kept" if kept else "df"], [(k, literal(v)) for k, v in keywords])
    c += f"\ndf = put_back(df, made{tail}, left_out)" if kept else f"\ndf = made{tail}"
    if exclude_lines:
        c += "\n" + exclude(exclude_lines).code
    return Entry(
        title,
        c,
        imports=(
            f"from normet import {fn}",
            *(("from normet.gui._data_tab import put_back",) if kept else ()),
        ),
    )


def exclude(lines: Sequence[str]) -> Entry:
    if not lines:
        return Entry("Keep every row", "df_kept = df", notes=("The Exclude box was cleared.",))
    from ._data_tab import parse_exclusions

    conds = "\n    | ".join(
        f'df["date"].between({literal(str(a))}, {literal(str(b))})'
        for a, b in parse_exclusions(lines)
    )
    return Entry(
        "Leave rows out",
        f"left_out = (\n    {conds}\n)\ndf_kept = df[~left_out].reset_index(drop=True)",
        notes=tuple(f"left out: {line}" for line in lines),
    )


def from_memory(label: str) -> Entry:
    return Entry(
        f"Table from {label}",
        "df = pd.read_csv('<the table, saved as CSV>')  # replace with its path",
        notes=(
            "This table was handed to the window in memory, not read from a file.",
            "Save it as CSV where it was made (Data Studio → Save CSV) and read it here.",
        ),
        imports=("import pandas as pd",),
    )


def _gui_entries(
    mod: str, specs: Sequence[tuple[str, str, str, str]]
) -> dict[str, tuple[str, str, str, str]]:
    return {
        f"normet.gui.{mod}.{fn}": (
            title,
            target,
            f"from normet.gui.{mod} import {fn}",
            f"The GUI's own helper {note}",
        )
        for fn, title, target, note in specs
    }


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
    "normet.analysis.uncertainty.decompose_uncertainty": (
        "Uncertainty decomposition",
        "uncertainty",
        "from normet import decompose_uncertainty",
        "",
    ),
    **_gui_entries(
        "_chronos",
        (
            (
                "load_estimator",
                "Load Chronos",
                "df_prep, model",
                "around normet.foundation.ChronosEstimator.",
            ),
            (
                "deweather",
                "De-weather (Chronos)",
                "normalised",
                "around ChronosEstimator.deweather.",
            ),
            ("finetune", "Fine-tune Chronos", "model", "around ChronosEstimator.finetune."),
            (
                "load_saved_session",
                "Load saved Chronos",
                "df_prep, model",
                "around ChronosEstimator.load.",
            ),
        ),
    ),
    **_gui_entries(
        "_multiscale",
        (
            (
                "compute_multiscale",
                "Multi-scale decomposition",
                "multiscale",
                "over normet.rolling at three window widths.",
            ),
        ),
    ),
    **_gui_entries(
        "_trend",
        (
            (
                "trend_call",
                "Trend analysis",
                "trend_result",
                "around normet.trend on the series the window holds.",
            ),
            (
                "trend_breaks_call",
                "Segmented trend analysis",
                "trend_result",
                "around normet.detect_trend_breaks on the series the window holds ('long-term' is its separated long-term component, not a table column).",
            ),
        ),
    ),
    **_gui_entries(
        "network_window",
        (
            (
                "network_call",
                "Fit the network",
                "network",
                "around normet.world_model.MultisiteWorldModel; the value is its decomposition, which the Network Studio draws.",
            ),
        ),
    ),
    **_gui_entries(
        "_run_analyse",
        (
            (
                "events_call",
                "Find events",
                "scores, events",
                "around normet.anomaly_scores and normet.detect_events on the series the window holds ('long-term' is its separated long-term component, not a table column).",
            ),
            (
                "normalise_ox_frame",
                "Normalise (Ox–NOx)",
                "normalised",
                "around normet.normalise_ox_invariant; returns the O3 block as the observed/normalised columns the tab plots.",
            ),
            (
                "normalise_regime_frame",
                "Normalise (regime)",
                "normalised",
                "around normet.normalise_regime_conditioned.",
            ),
            (
                "dml_normalise_frame",
                "Normalise (DML)",
                "normalised",
                "around normet.dml_normalise; the prepared frame's 'value' column is the target.",
            ),
            (
                "world_model_frame",
                "Normalise (world model)",
                "normalised",
                "around normet.world_model.fit_world_model and SeparableWorldModel.normalise; the tab plots the paired column of the returned frame, or normalised when paired is off.",
            ),
            (
                "separability_call",
                "Separability check",
                "diagnostics",
                "around normet.diagnose_normalisation; its report is the counterfactual certificate, not a result the later steps read.",
            ),
            (
                "normalise_path_frame",
                "Normalise (path conditional)",
                "normalised",
                "around normet.normalise_path_conditional; resamples pure dispersion variables conditionally on thermal variables P(M_disp | M_dual).",
            ),
            (
                "normalise_tracer_frame",
                "Normalise (tracer ratio)",
                "normalised",
                "around normet.normalise_tracer_ratio; algebraically cancels physical dispersion via a co-emitted conservative tracer.",
            ),
            (
                "simex_deweather_frame",
                "Normalise (SIMEX EIV)",
                "normalised",
                "around normet.simex_deweather; extrapolates back to zero covariate measurement error.",
            ),
            (
                "mediation_audit_call",
                "Thermal mediation audit",
                "mediation_audit",
                "around normet.audit_thermal_mediation (RKD/HDD test).",
            ),
            (
                "diurnal_eiv_audit_call",
                "Diurnal EIV audit",
                "eiv_audit",
                "around normet.audit_diurnal_eiv (afternoon vs. nocturnal BLH audit).",
            ),
            (
                "fuse_blh_call",
                "Fuse latent BLH",
                "fused_blh",
                "around normet.fuse_latent_blh (zero-sonde RTS Kalman BLH fusion).",
            ),
            (
                "icn_decompose_frame",
                "Decompose (ICN)",
                "decomposition, icn_summary",
                "around normet.icn_decompose; the second value is its interaction summary.",
            ),
            (
                "shapley_interactions_frame",
                "Shapley interactions",
                "decomposition, interaction_summary",
                "around normet.shapley_interactions; the second value is its interaction summary.",
            ),
        ),
    ),
}


def task(
    fn: Callable[..., Any],
    args: Sequence[Any],
    kwargs: dict[str, Any],
    names: Sequence[tuple[Any, str]],
) -> Entry | None:
    """Build a log Entry for a known background task call, substituting named objects."""
    if (
        known := _KNOWN.get(f"{getattr(fn, '__module__', '')}.{getattr(fn, '__name__', '')}")
    ) is None:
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

    return Entry(
        title,
        call(
            target,
            fn.__name__,
            [render(a) for a in args],
            [(k, render(v)) for k, v in kwargs.items() if k != "verbose"],
        ),
        notes=tuple(notes),
        imports=(imp,),
    )
