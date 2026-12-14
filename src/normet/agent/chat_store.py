"""Persistent AI assistant conversation store shared by Qt and native macOS."""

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
    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        item = dict(m)
        if isinstance(figs := item.get("figures"), list):
            slim = []
            for f in figs:
                if not isinstance(f, dict):
                    continue
                fc = dict(f)
                if len(str(fc.get("data_url") or "")) > 262_144 and fc.get("path"):
                    fc["data_url"] = ""
                slim.append(fc)
            item["figures"] = slim
        out.append(item)
    return out


def _summary(record: dict[str, Any]) -> dict[str, Any]:
    msgs = record.get("messages") or []
    return {
        "id": str(record.get("id") or ""),
        "title": str(record.get("title") or "Untitled conversation"),
        "created_at": float(record.get("created_at") or 0.0),
        "updated_at": float(record.get("updated_at") or 0.0),
        "provider": str(record.get("provider") or ""),
        "model": str(record.get("model") or ""),
        "dataset": str(record.get("dataset") or ""),
        "results": str(record.get("results") or ""),
        "message_count": sum(
            1 for m in msgs if isinstance(m, dict) and m.get("role") in ("user", "assistant")
        ),
        "usage_in": int(record.get("usage_in") or 0),
        "usage_out": int(record.get("usage_out") or 0),
    }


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
    msgs = _slim_messages(list(messages or []))
    sid = str(session_id or "").strip() or uuid.uuid4().hex[:12]
    if not _SAFE_ID.match(sid):
        sid = uuid.uuid4().hex[:12]
    now, folder = time.time(), sessions_dir()
    with _LOCK:
        os.makedirs(folder, exist_ok=True)
        path, created = _session_path(sid), now
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    old = json.load(fh)
                if isinstance(old, dict) and isinstance(old.get("created_at"), (int, float)):
                    created = float(old["created_at"])
            except (OSError, ValueError):
                pass
        record = {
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


def _prune_locked(folder: str) -> None:
    try:
        files = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.endswith(".json") and not f.endswith(".part") and not f.startswith("._")
        ]
    except OSError:
        return
    if len(files) > MAX_SESSIONS:
        files.sort(key=os.path.getmtime, reverse=True)
        for old in files[MAX_SESSIONS:]:
            try:
                os.remove(old)
            except OSError:
                pass


def list_sessions(limit: int = MAX_SESSIONS) -> list[dict[str, Any]]:
    folder = sessions_dir()
    if not os.path.isdir(folder):
        return []
    items: list[dict[str, Any]] = []
    with _LOCK:
        for fname in os.listdir(folder):
            if not fname.endswith(".json") or fname.startswith("._"):
                continue
            try:
                with open(os.path.join(folder, fname), encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, dict) and data.get("id"):
                    items.append(_summary(data))
            except (OSError, ValueError):
                continue
    items.sort(key=lambda r: r.get("updated_at", 0.0), reverse=True)
    return items[: max(1, int(limit))]


def load_session(session_id: str) -> dict[str, Any]:
    path = _session_path(session_id)
    with _LOCK, open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"corrupt session file {session_id!r}")
    return data


def rehydrate_figures(record: dict[str, Any]) -> dict[str, Any]:
    for m in record.get("messages") or []:
        if not isinstance(m, dict):
            continue
        for f in m.get("figures") or []:
            if not isinstance(f, dict) or f.get("data_url") or not f.get("path"):
                continue
            fpath = str(f["path"])
            if os.path.isfile(fpath):
                try:
                    with open(fpath, "rb") as fh:
                        f["data_url"] = "data:image/png;base64," + base64.b64encode(
                            fh.read()
                        ).decode("ascii")
                except OSError:
                    pass
    return record


def delete_session(session_id: str) -> bool:
    path = _session_path(session_id)
    with _LOCK:
        if os.path.isfile(path):
            os.remove(path)
            return True
    return False


def export_markdown(record: dict[str, Any]) -> str:
    title = str(record.get("title") or "normet AI Assistant Conversation")
    updated = record.get("updated_at")
    lines = [f"# {title}", ""]
    meta: list[str] = []
    if updated:
        meta.append(
            f"- **Date**: {time.strftime('%Y-%m-%d %H:%M', time.localtime(float(updated)))}"
        )
    prov, model = str(record.get("provider") or ""), str(record.get("model") or "")
    if prov or model:
        meta.append(f"- **Model**: `{f'{prov}:{model}' if prov and model else (prov or model)}`")
    if record.get("dataset"):
        meta.append(f"- **Dataset**: `{record['dataset']}`")
    if record.get("results"):
        meta.append(f"- **Active results**: `{record['results']}`")
    u_in, u_out = int(record.get("usage_in") or 0), int(record.get("usage_out") or 0)
    if u_in or u_out:
        meta.append(f"- **Tokens**: {u_in:,} input · {u_out:,} output")
    if meta:
        lines.extend([*meta, "", "---", ""])
    for m in record.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role, text = m.get("role"), str(m.get("text") or "").strip()
        if role == "divider":
            if text:
                lines.extend([f"> *{text}*", ""])
            continue
        if role == "user":
            lines.extend(["## Analyst", "", text, ""])
            continue
        lines.extend(["## Assistant", ""])
        if reasoning := str(m.get("reasoning") or "").strip():
            lines.extend(
                ["<details><summary>Reasoning</summary>", "", reasoning, "", "</details>", ""]
            )
        for s in m.get("steps") or []:
            if isinstance(s, dict):
                lines.append(
                    f"- Tool: `{s.get('call') or s.get('name') or ''}`"
                    + (" *(error)*" if s.get("error") else "")
                )
        if m.get("steps"):
            lines.append("")
        if text:
            lines.extend([text, ""])
        for f in m.get("figures") or []:
            if isinstance(f, dict) and f.get("path"):
                lines.extend([f"![{f.get('title') or f.get('kind') or 'figure'}]({f['path']})", ""])
        for n in m.get("notes") or []:
            lines.append(f"> {n}")
        if m.get("notes"):
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def export_bundle(record: dict[str, Any], out_path: str) -> dict[str, Any]:
    dest = os.path.abspath(os.path.expanduser(str(out_path)))
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    rewritten = copy.deepcopy(record)
    bundled: list[tuple[str, bytes]] = []
    for m in rewritten.get("messages") or []:
        if not isinstance(m, dict):
            continue
        for f in m.get("figures") or []:
            if not isinstance(f, dict):
                continue
            raw: bytes | None = None
            src = str(f.get("path") or "").strip()
            if src and os.path.isfile(src):
                try:
                    with open(src, "rb") as fh:
                        raw = fh.read()
                except OSError:
                    raw = None
            if (
                raw is None
                and (url := str(f.get("data_url") or "")).startswith("data:")
                and ";base64," in url
            ):
                try:
                    raw = base64.b64decode(url.partition(";base64,")[2])
                except ValueError:
                    raw = None
            if raw is None:
                continue
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(src)) if src else ""
            if not safe:
                safe = f"{re.sub(r'[^A-Za-z0-9_-]', '_', str(f.get('kind') or 'figure'))}.png"
            arc = f"figures/{len(bundled) + 1:02d}_{safe}"
            bundled.append((arc, raw))
            f["path"] = arc
    meta = {
        "id": str(record.get("id") or ""),
        "title": str(record.get("title") or _derive_title(record.get("messages") or [])),
        "provider": str(record.get("provider") or ""),
        "model": str(record.get("model") or ""),
        "dataset": str(record.get("dataset") or ""),
        "results": str(record.get("results") or ""),
        "usage_in": int(record.get("usage_in") or 0),
        "usage_out": int(record.get("usage_out") or 0),
        "figure_count": len(bundled),
        "exported_at": time.time(),
    }
    tmp = dest + ".part"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("conversation.md", export_markdown(rewritten).encode("utf-8"))
        zf.writestr("metadata.json", json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"))
        for arc, payload in bundled:
            zf.writestr(arc, payload)
    os.replace(tmp, dest)
    return {"path": dest, "figures": len(bundled)}
