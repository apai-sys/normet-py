"""Assistant carry_out helper: normet API inspection and sandboxed Python snippet execution."""

from __future__ import annotations

import contextlib
import inspect
import io
import traceback
from typing import Any

import pandas as pd

LANGUAGE, MAX_OUTPUT, HEAD_ROWS = "Python", 6000, 8
CONVENTIONS = (
    "Python: `import normet` is done (and pandas as pd, numpy as np); `df` is the table "
    "open (a copy), `df_prep` and `model` the prepared table and the model trained (None "
    "before training). print() what the analyst should read; a pandas DataFrame left in "
    "a variable is listed with its head. The code runs in the window's process, not in a "
    "shell: no files are written unless the code writes them."
)


def api_names() -> list[str]:
    import normet

    return [n for n in getattr(normet, "__all__", []) if callable(getattr(normet, n, None))]


def api_help(name: str = "") -> str:
    """List normet public API calls or show a single call's signature and docstring."""
    import normet

    names = api_names()
    if not name.strip():
        return "\n".join(
            [
                "normet's API (api_help(name) shows a call in full):",
                *(
                    f"- {n}: {(doc.splitlines()[0] if (doc := inspect.getdoc(getattr(normet, n))) else '')}"
                    for n in names
                ),
            ]
        )
    name = name.strip().removeprefix("normet.")
    if (fn := getattr(normet, name, None)) is None:
        all_candidates = list(dict.fromkeys((*names, *getattr(normet, "_EXPORTS", ()))))
        close = [n for n in all_candidates if name.lower() in n.lower()]
        hint = f"; did you mean {', '.join(close[:5])}?" if close else ""
        raise ValueError(f"normet has no {name!r}{hint} api_help('') lists the calls.")
    try:
        sig = str(inspect.signature(fn))
    except (TypeError, ValueError):
        sig = "(...)"
    return _cut(f"normet.{name}{sig}\n\n{inspect.getdoc(fn) or '(no docstring)'}")


def _cut(text: str, most: int = MAX_OUTPUT) -> str:
    return (
        text if len(text) <= most else text[:most] + f"\n… ({len(text) - most:,} more characters)"
    )


def _table_text(name: str, table: pd.DataFrame) -> str:
    return f"{name}: {len(table):,} rows × {table.shape[1]} columns\n{table.head(HEAD_ROWS).to_string(max_cols=12, max_colwidth=24)}"


def run_code(code: str, df: pd.DataFrame | None, df_prep: Any = None, model: Any = None) -> str:
    """Execute *code* against window tables/model and return captured stdout, tables, and errors."""
    import numpy as np

    import normet

    ns: dict[str, Any] = {
        "__name__": "__normet_assistant__",
        "normet": normet,
        "pd": pd,
        "np": np,
        "df": None if df is None else df.copy(),
        "df_prep": df_prep,
        "model": model,
    }
    given, table, out, failed = set(ns), ns["df"], io.StringIO(), ""
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            exec(compile(code, "<carry_out>", "exec"), ns)  # noqa: S102
        except Exception:  # noqa: BLE001
            failed = "".join(traceback.format_exc().splitlines(keepends=True)[-6:])
    parts = []
    if printed := out.getvalue().strip():
        parts.append("Output:\n" + printed)
    if tables := [
        _table_text(k, v)
        for k, v in ns.items()
        if isinstance(v, pd.DataFrame)
        and (k not in given or (k == "df" and v is not table))
        and not k.startswith("_")
    ]:
        parts.append("Tables made:\n" + "\n\n".join(tables))
    if failed:
        parts.append("Error:\n" + failed.strip())
    return _cut("\n\n".join(parts) or "It ran, and printed and made nothing.")
