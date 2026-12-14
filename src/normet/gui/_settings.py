"""Per-user GUI state under ``~/.normet``: recent files and run history."""

from __future__ import annotations

import json
import os
from typing import Any


def config_dir() -> str:
    os.makedirs(d := os.path.join(os.path.expanduser("~"), ".normet"), exist_ok=True)
    return d


def _path(name: str) -> str:
    return os.path.join(config_dir(), name)


def read_recent() -> list[str]:
    try:
        with open(_path("gui_recent_files.json")) as f:
            return [p for p in json.load(f) if os.path.exists(p)]
    except Exception:
        return []


def add_recent(path: str, keep: int = 8) -> None:
    path = os.path.abspath(path)
    try:
        with open(_path("gui_recent_files.json"), "w") as f:
            json.dump([path, *(p for p in read_recent() if p != path)][:keep], f)
    except Exception:
        pass


def clear_recent() -> None:
    try:
        os.remove(_path("gui_recent_files.json"))
    except OSError:
        pass


def append_history(record: dict[str, Any]) -> None:
    try:
        with open(_path("gui_run_history.jsonl"), "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except Exception:
        pass


def read_history() -> list[dict[str, Any]]:
    try:
        with open(_path("gui_run_history.jsonl")) as f:
            return [json.loads(line) for line in f if line.strip()]
    except Exception:
        return []


def clear_history() -> None:
    try:
        open(_path("gui_run_history.jsonl"), "w").close()
    except OSError:
        pass
