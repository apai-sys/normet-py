"""Headless reproducible command log and session format constants (:mod:`normet.reporting.commandlog`)."""

from __future__ import annotations

import datetime
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

WIDTH = 88
SESSION_VERSION = 1
SESSION_SUFFIX = ".normet"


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
