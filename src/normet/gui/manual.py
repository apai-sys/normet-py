"""Locate the PDF user manual (local bundle/checkout or GitHub fallback)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QUrl

ONLINE = "https://github.com/apai-sys/normet-py/raw/main/docs/manual/{book}"


def manual_name(lang: str) -> str:
    return "normet_manual_zh.pdf" if lang == "zh" else "normet_manual.pdf"


def manual_path(lang: str) -> Path | None:
    book = manual_name(lang)
    roots = ([Path(b)] if (b := getattr(sys, "_MEIPASS", None)) else []) + [
        Path(__file__).resolve().parents[3]
    ]
    return next((p for r in roots if (p := r / "docs" / "manual" / book).is_file()), None)


def manual_location(lang: str) -> QUrl:
    path = manual_path(lang)
    return (
        QUrl.fromLocalFile(os.fspath(path))
        if path is not None
        else QUrl(ONLINE.format(book=manual_name(lang)))
    )
