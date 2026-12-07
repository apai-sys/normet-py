"""Persistent AI assistant conversation store shared by Qt and native macOS.

Sessions are stored as individual JSON files under ``~/.normet/assistant_sessions/``
(atomic rename writes, capped at 50 most recent conversations). Both the Qt dock and
the native macOS bridge read and write the exact same format so an analysis started in
one interface can be reviewed or exported from either.

The record and message field names are cume's, so a conversation exported from one
app stays comparable with the other: ``id``, ``title``, ``created_at``, ``updated_at``,
``provider``, ``model``, ``dataset``, ``results``, ``usage_in``, ``usage_out`` and
``messages``; a message carries ``role``, ``text``, ``reasoning``, ``steps``,
``figures`` and ``notes``.
"""

from __future__ import annotations

import base64
import copy
import json
import os
import re
import threading
import time
import uuid
import zipfile
from typing import Any

MAX_SESSIONS = 50
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_LOCK = threading.Lock()


def sessions_dir() -> str:
    """Directory holding saved assistant sessions.

    Follows ``NORMET_HOME`` (as the settings file does) and ``~``, so a test or a
    second profile stays isolated from the analyst's own conversations.
    """
    home = os.environ.get("NORMET_HOME") or os.path.join(os.path.expanduser("~"), ".normet")
    return os.path.abspath(os.path.expanduser(os.path.join(home, "assistant_sessions")))


def _session_path(session_id: str) -> str:
    clean = str(session_id or "").strip()
    if not _SAFE_ID.match(clean):
        raise ValueError(f"invalid session id {session_id!r}")
    return os.path.join(sessions_dir(), f"{clean}.json")


def _derive_title(messages: list[dict[str, Any]]) -> str:
    for m in messages:
        if m.get("role") == "user":
            first = " ".join(str(m.get("text") or "").split())
            if first:
                return (first[:61] + "…") if len(first) > 64 else first
    return "Untitled conversation"


def _slim_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """Strip inline base64 data URLs larger than 256 KiB while keeping file paths so
    saved history stays lightweight and reloads figures from disk when still present.

    ``messages`` is typed ``list[Any]`` on purpose: it arrives from the bridge's
    JSON and from history files on disk, either of which can hold a non-dict
    entry, and those are dropped rather than saved."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        item = dict(m)
        figs = item.get("figures")
        if isinstance(figs, list):
            slim_figs = []
            for f in figs:
                if not isinstance(f, dict):
                    continue
                fc = dict(f)
                url = str(fc.get("data_url") or "")
                if len(url) > 262_144 and fc.get("path"):
                    fc["data_url"] = ""
                slim_figs.append(fc)
            item["figures"] = slim_figs
        out.append(item)
    return out


def save_session(
    session_id: str | None = None,
    *,
    title: str = "",
    provider: str = "",
    model: str = "",
    dataset: str = "",
    results: str = "",
    messages: list[dict[str, Any]] | None = None,
    usage_in: int = 0,
    usage_out: int = 0,
) -> dict[str, Any]:
    """Save or update one conversation snapshot and prune sessions past MAX_SESSIONS."""
    msgs = _slim_messages(list(messages or []))
    sid = str(session_id or "").strip() or uuid.uuid4().hex[:12]
    if not _SAFE_ID.match(sid):
        sid = uuid.uuid4().hex[:12]
    now = time.time()
    folder = sessions_dir()
    with _LOCK:
        os.makedirs(folder, exist_ok=True)
        path = _session_path(sid)
        created = now
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    old = json.load(fh)
                if isinstance(old, dict) and isinstance(old.get("created_at"), (int, float)):
                    created = float(old["created_at"])
            except (OSError, ValueError):
                pass
        record: dict[str, Any] = {
            "id": sid,
            "title": str(title or "").strip() or _derive_title(msgs),
            "created_at": created,
            "updated_at": now,
            "provider": str(provider or ""),
            "model": str(model or ""),
            "dataset": str(dataset or ""),
            "results": str(results or ""),
            "usage_in": int(usage_in or 0),
            "usage_out": int(usage_out or 0),
            "messages": msgs,
        }
        tmp = path + ".part"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(record, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        _prune_locked(folder)
    return _summary(record)


def _summary(record: dict[str, Any]) -> dict[str, Any]:
    msgs = record.get("messages") or []
    turns = sum(1 for m in msgs if isinstance(m, dict) and m.get("role") in ("user", "assistant"))
    return {
        "id": str(record.get("id") or ""),
        "title": str(record.get("title") or "Untitled conversation"),
        "created_at": float(record.get("created_at") or 0.0),
        "updated_at": float(record.get("updated_at") or 0.0),
        "provider": str(record.get("provider") or ""),
        "model": str(record.get("model") or ""),
        "dataset": str(record.get("dataset") or ""),
        "results": str(record.get("results") or ""),
        "message_count": turns,
        "usage_in": int(record.get("usage_in") or 0),
        "usage_out": int(record.get("usage_out") or 0),
    }


def _prune_locked(folder: str) -> None:
    try:
        files = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.endswith(".json") and not f.endswith(".part") and not f.startswith("._")
        ]
    except OSError:
        return
    if len(files) <= MAX_SESSIONS:
        return
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    for old in files[MAX_SESSIONS:]:
        try:
            os.remove(old)
        except OSError:
            pass


def list_sessions(limit: int = MAX_SESSIONS) -> list[dict[str, Any]]:
    """Metadata summaries of saved conversations, newest first."""
    folder = sessions_dir()
    if not os.path.isdir(folder):
        return []
    items: list[dict[str, Any]] = []
    with _LOCK:
        for fname in os.listdir(folder):
            # exFAT volumes leave AppleDouble `._name.json` siblings; they are not sessions.
            if not fname.endswith(".json") or fname.startswith("._"):
                continue
            path = os.path.join(folder, fname)
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, dict) and data.get("id"):
                    items.append(_summary(data))
            except (OSError, ValueError):
                continue
    items.sort(key=lambda r: r.get("updated_at", 0.0), reverse=True)
    return items[: max(1, int(limit))]


def load_session(session_id: str) -> dict[str, Any]:
    """Load a full saved conversation by ID."""
    path = _session_path(session_id)
    with _LOCK, open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"corrupt session file {session_id!r}")
    return data


def rehydrate_figures(record: dict[str, Any]) -> dict[str, Any]:
    """Put back the data URL of each figure `_slim_messages` stripped, from its file.

    A figure saved while its PNG was on disk keeps only the path; loading the session
    reads the file again so the transcript draws the image without a re-render. A file
    that has since gone is left without a URL, and the card shows its title only.
    """
    for m in record.get("messages") or []:
        if not isinstance(m, dict):
            continue
        for f in m.get("figures") or []:
            if not isinstance(f, dict) or f.get("data_url") or not f.get("path"):
                continue
            fpath = str(f["path"])
            if not os.path.isfile(fpath):
                continue
            try:
                with open(fpath, "rb") as fh:
                    f["data_url"] = "data:image/png;base64," + base64.b64encode(fh.read()).decode(
                        "ascii"
                    )
            except OSError:
                pass
    return record


def delete_session(session_id: str) -> bool:
    """Remove a saved conversation by ID; returns True if deleted."""
    path = _session_path(session_id)
    with _LOCK:
        if os.path.isfile(path):
            os.remove(path)
            return True
    return False


def export_markdown(record: dict[str, Any]) -> str:
    """Format a saved conversation as a clean, reproducible Markdown document."""
    title = str(record.get("title") or "normet AI Assistant Conversation")
    updated = record.get("updated_at")
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(float(updated))) if updated else ""
    lines = [f"# {title}", ""]
    meta: list[str] = []
    if stamp:
        meta.append(f"- **Date**: {stamp}")
    prov = str(record.get("provider") or "")
    model = str(record.get("model") or "")
    if prov or model:
        meta.append(
            f"- **Model**: `{prov}:{model}`"
            if prov and model
            else f"- **Model**: `{prov or model}`"
        )
    if record.get("dataset"):
        meta.append(f"- **Dataset**: `{record['dataset']}`")
    if record.get("results"):
        meta.append(f"- **Active results**: `{record['results']}`")
    u_in, u_out = int(record.get("usage_in") or 0), int(record.get("usage_out") or 0)
    if u_in or u_out:
        meta.append(f"- **Tokens**: {u_in:,} input · {u_out:,} output")
    if meta:
        lines.extend(meta)
        lines.extend(["", "---", ""])
    for m in record.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        text = str(m.get("text") or "").strip()
        if role == "divider":
            if text:
                lines.extend([f"> *{text}*", ""])
            continue
        if role == "user":
            lines.extend(["## Analyst", "", text, ""])
            continue
        lines.extend(["## Assistant", ""])
        reasoning = str(m.get("reasoning") or "").strip()
        if reasoning:
            lines.extend(
                [
                    "<details><summary>Reasoning</summary>",
                    "",
                    reasoning,
                    "",
                    "</details>",
                    "",
                ]
            )
        for s in m.get("steps") or []:
            if isinstance(s, dict):
                call = s.get("call") or s.get("name") or ""
                lines.append(f"- Tool: `{call}`" + (" *(error)*" if s.get("error") else ""))
        if m.get("steps"):
            lines.append("")
        if text:
            lines.extend([text, ""])
        for f in m.get("figures") or []:
            if isinstance(f, dict) and f.get("path"):
                lines.extend(
                    [
                        f"![{f.get('title') or f.get('kind') or 'figure'}]({f['path']})",
                        "",
                    ]
                )
        for n in m.get("notes") or []:
            lines.append(f"> {n}")
        if m.get("notes"):
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def export_bundle(record: dict[str, Any], out_path: str) -> dict[str, Any]:
    """Export a self-contained portable `.zip` bundle containing `conversation.md`
    (rewritten with relative `figures/*.png` links), every figure PNG, and `metadata.json`."""
    dest = os.path.abspath(os.path.expanduser(str(out_path)))
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    rewritten = copy.deepcopy(record)
    bundled_files: list[tuple[str, bytes]] = []
    fig_idx = 0
    for m in rewritten.get("messages") or []:
        if not isinstance(m, dict):
            continue
        for f in m.get("figures") or []:
            if not isinstance(f, dict):
                continue
            raw_bytes: bytes | None = None
            src_path = str(f.get("path") or "").strip()
            if src_path and os.path.isfile(src_path):
                try:
                    with open(src_path, "rb") as fh:
                        raw_bytes = fh.read()
                except OSError:
                    raw_bytes = None
            if raw_bytes is None:
                url = str(f.get("data_url") or "")
                if url.startswith("data:") and ";base64," in url:
                    try:
                        raw_bytes = base64.b64decode(url.partition(";base64,")[2])
                    except ValueError:
                        raw_bytes = None
            if raw_bytes is None:
                continue
            fig_idx += 1
            base = os.path.basename(src_path) if src_path else ""
            safe_base = re.sub(r"[^A-Za-z0-9._-]", "_", base) if base else ""
            if not safe_base:
                kind = re.sub(r"[^A-Za-z0-9_-]", "_", str(f.get("kind") or "figure"))
                safe_base = f"{kind}.png"
            arcname = f"figures/{fig_idx:02d}_{safe_base}"
            bundled_files.append((arcname, raw_bytes))
            f["path"] = arcname

    markdown = export_markdown(rewritten)
    meta = {
        "id": str(record.get("id") or ""),
        "title": str(record.get("title") or _derive_title(record.get("messages") or [])),
        "provider": str(record.get("provider") or ""),
        "model": str(record.get("model") or ""),
        "dataset": str(record.get("dataset") or ""),
        "results": str(record.get("results") or ""),
        "usage_in": int(record.get("usage_in") or 0),
        "usage_out": int(record.get("usage_out") or 0),
        "figure_count": len(bundled_files),
        "exported_at": time.time(),
    }
    tmp = dest + ".part"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("conversation.md", markdown.encode("utf-8"))
        zf.writestr("metadata.json", json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"))
        for arcname, payload in bundled_files:
            zf.writestr(arcname, payload)
    os.replace(tmp, dest)
    return {"path": dest, "figures": len(bundled_files)}
