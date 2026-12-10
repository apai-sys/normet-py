"""Format file-read error messages with filename header and clean reader detail."""

from __future__ import annotations

import os
from typing import Any


def read_error(path: Any, exc: BaseException) -> str:
    full, detail = str(path), str(exc)
    if detail.startswith(full):
        detail = detail[len(full) :].lstrip(": ")
    return f"Could not read {os.path.basename(full)}.\n{detail}"
