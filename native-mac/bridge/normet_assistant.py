"""Headless conversational assistant for normet's native macOS bridge.

Drives subscription CLI agents (``normet.gui.assistant_cli``) or API/local models
(``normet.agent.llm``) over normet's engine tools with polling events, Full automatic, and cards.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

try:
    from PySide6.QtCore import Qt
except ImportError:  # pragma: no cover
    Qt = None

from normet.agent import assistant_kernel as _K
from normet.agent import assistant_loop as _loop
from normet.agent import assistant_shared as _S
from normet.agent import assistant_state as _ST
from normet.core.i18n import written_language
from normet.gui import assistant_cli as C

# Re-exported shared constants & helpers.
KERNEL_SLASH_COMMANDS = _K.KERNEL_SLASH_COMMANDS
AUTO_STALLS, AUTO_NUDGES, AUTO_RETRIES, AUTO_RETRY_WAIT = _S.AUTO_STALLS, _S.AUTO_NUDGES, _S.AUTO_RETRIES, _S.AUTO_RETRY_WAIT
CHAIN, KEYCHAIN_SERVICE, REPLY_IN, SETTINGS_NAME, UNPARSED = _S.CHAIN, _S.KEYCHAIN_SERVICE, _S.REPLY_IN, _S.SETTINGS_NAME, _S.UNPARSED
TOOL_ENVELOPE, TOOL_SYNONYMS, _PROVIDER_NAME_RE = _S.TOOL_ENVELOPE, _S.TOOL_SYNONYMS, _S.PROVIDER_NAME_RE
split_next, _visible_part, _filter_kwargs = _S.split_next, _S.visible_part, _S.filter_kwargs
reply_language_text, _format_args, settings_path = _S.format_reply_language, _S.format_tool_args, _S.settings_path

# -- assistant brief & workflow constants ------------------------------------------------
_SETUP_RULE = "- Put a target and predictors to the analyst with propose_setup: a card whose Apply ticks them in the panel and starts training. Predictors are meteorological columns (wind, temperature, humidity, pressure, boundary layer height, radiation, cloud, rain); normet adds the time features itself. Say what you left out and why. "
_ASKED = _SETUP_RULE + "After proposing, stop and let the analyst answer: their Apply trains the model, and their next message says so -- do not train it again.\n"
_AUTO = (
    _SETUP_RULE + "Full automatic is on: the set-up is applied the moment you propose it, and no one is asked.\n"
    "- Work the chain to its end without waiting for a click: look at the data, propose the set-up, train, normalise and decompose, reading each result as it comes (a step returns its reading once it has ended). Say what ran and where it stands.\n"
)
SYSTEM = (
    "You are an assistant to an analyst using normet, which removes the effect of weather from air-quality time series (meteorological normalisation, or de-weathering): a machine-learning model of the pollutant is trained on meteorology and time, then the meteorology is resampled so that what remains is the change weather does not explain. You work beside normet's window, with the table the analyst has open; your tools read what the window holds and run its steps as its buttons do.\n\n"
    "Work in the window's order, as the analyst asks: look at the data (inspect_data, with the target), agree the target and predictors (propose_setup), train (train), normalise (normalise), decompose (decompose), and test a series for a trend (trend).\n\n"
    "Which tool does what:\n"
    "- inspect_data reads the table on screen: its size and span, the time step and gaps, each column's role, missing values and range, and its correlation with the target.\n"
    "- propose_setup(target, predictors, reasons, confidence) puts the set-up to the analyst as a card whose Apply ticks it in the panel and starts training.\n"
    "- train, normalise and decompose run the window's steps as jobs of normet's engine and return the reading once the step has ended; each can take minutes. train fits the model from the set-up on screen; normalise applies a trained run's model (the active archive, or the one train just wrote); decompose splits the series by time scale (method 'emission') or the weather's part by variable (method 'meteorology').\n"
    "- jobs lists this session's jobs and job_status(job_id) says where one is: a step still running when its tool returned is read with job_status once it has ended.\n"
    "- read_result reads a result file as its kind says (normalised, decomposition, cv, ...); trend tests one column of a result table; list_examples names the bundled tables.\n"
    "- propose_save(items, reasons) offers to write the report, the result tables, the script and the session into a folder the analyst picks. propose_open(path, reasons) offers to open a saved session, a run archive or a table on screen.\n\n"
    "Where you help most is what to model and how to read the result. RECOMMEND, with your reasons and how sure you are; the analyst decides.\n"
    + _ASKED
    + "- Train, normalise or decompose only when the analyst has asked or agreed: each takes time (training can take minutes), so say what you start before starting it.\n"
    "- Judge a model on the 'testing' rows (R2, RMSE, FAC2) and say plainly where it is weak.\n"
    "- Describe the normalised series by the means the reading gives; do not claim a trend or a cause the numbers do not show.\n"
    "Quote normet's numbers as the tools give them; do not compute or invent others.\n"
    "Each message starts with the window as it stands ([Window now: ...]).\n"
    "Answer in the language the analyst writes in. The panel shows Markdown; keep it short.\n"
    "End every reply with one line of its own, <!-- next: ... -->, holding the message the analyst is most likely to send next: in their language, as they would type it, following from what you just said -- an offer you made, its acceptance; a question you asked, its likely answer. The panel puts it in their box as a suggestion, not in your reply.\n"
)

MAX_ROUNDS, TOOL_WAIT, JOB_POLL, MAX_SESSION_EVENTS = 30, 600.0, 0.5, 2048
CHAIN_TEXT = {
    "wait": "the step under way: job_status", "data": "the data looked at: inspect_data, with the target",
    "setup": "the target and predictors: propose_setup (applied at once)", "train": "the model: train, and say how well it fits the testing rows",
    "normalise": "the normalisation: normalise", "decompose": "the decomposition: decompose",
}
NEXT_TEXT = {"inspect_data": "propose_setup -- the target and the meteorological predictors, with your reasons (what you left out and why)", "train": "normalise", "normalise": "decompose", "decompose": "propose_save([...])"}
SAVE_ITEMS = ("report", "results", "script", "session")
SAVE_TEXT = {"report": "an HTML report of the run or the result tables", "results": "each result table as CSV", "script": "the app's commands as a Python script that repeats the session", "session": "the table and the run as a .normet bundle (the Qt window's File -> Load Results opens it)"}
_VISIBLE_EVENTS = frozenset({"text", "error", "proposal", "open", "save", "results", "names", "interpretation", "constraints", "figure", "claim_audit"})
_EXT_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif"}
_MIME_EXT, _INTERPRETATION_ID, _REPORT_LOCK, _session_keys = {v: k for k, v in _EXT_MIME.items()}, "assistant-interpretation", threading.Lock(), {}


def _mod(name: str) -> Any:
    return importlib.import_module(name)


def _s(value: Any, default: str = "") -> str:
    return str(value or default).strip()


def _write_asset(subdir: str, filename: str, data: bytes) -> str:
    try:
        folder = os.path.join(_S.config_dir(), subdir)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, filename)
        with open(path, "wb") as fh:
            fh.write(data)
        return path
    except OSError:
        return ""


def _write_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def check_arguments(t: Any, args: dict[str, Any]) -> str | None:
    """Sanitise CLI envelope fields, remap synonyms, and validate against the schema."""
    return _S.validate_tool_arguments(t, args, synonyms=TOOL_SYNONYMS, envelope=TOOL_ENVELOPE)


def _ctx_lock(session: Any) -> Any:
    return getattr(session, "_lock", None) or contextlib.nullcontext()


def _resolve_existing(raw: str, label: str = "file") -> str:
    txt = _s(raw)
    path = os.path.abspath(os.path.expanduser(txt)) if txt else ""
    if not path or not os.path.exists(path):
        raise ValueError(f"no such {label}: {raw!r}")
    return path


def _terminate_proc(process: Any) -> None:
    with contextlib.suppress(OSError):
        process.terminate()
        try:
            process.wait(timeout=2)
        except Exception:  # noqa: BLE001
            process.kill()


# -- settings, keychain & model resolution -----------------------------------------------
def keychain_store(provider: str, key: str) -> bool:
    """Store *key* in the macOS Keychain via hex stdin (hidden from ``ps``)."""
    if sys.platform != "darwin" or _S.is_test_home() or not provider or any(c.isspace() or c in "\"'\\" or ord(c) < 32 for c in provider):
        return False
    cmd = f"add-generic-password -U -s {KEYCHAIN_SERVICE} -a {provider} -X {key.encode().hex()}\n"
    try:
        return subprocess.run(["security", "-i"], input=cmd, text=True, capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _servers() -> dict[str, dict[str, Any]]:
    return {
        str(n): {"address": _s(e["address"]).rstrip("/"), "key": bool(e.get("key"))}
        for n, e in (_S.load_settings().get("servers") or {}).items()
        if isinstance(e, dict) and _s(e.get("address"))
    }


def load_servers() -> None:
    """Register persisted custom servers with ``normet.agent.llm``."""
    _S.load_servers({"servers": _servers()})


def find_key(provider: str) -> str | None:
    """Resolve a provider's API key: session -> Keychain -> ~/.zshrc -> env."""
    return _S.find_key(provider, _session_keys, reload_servers=True, settings_loader=lambda: {"servers": _servers()})


def auto_folder(ctx: dict[str, Any] | None = None) -> str:
    """Destination folder for save cards under Full automatic."""
    chosen = _s(_S.load_settings().get("save_folder"))
    return os.path.abspath(os.path.expanduser(chosen)) if chosen and os.path.isdir(os.path.expanduser(chosen)) else _S.auto_save_folder(_table_path(ctx or {}), settings={})


def get_settings() -> dict[str, Any]:
    """Return persisted preferences, prompt history, servers, and boolean key status."""
    load_servers()
    saved, servers, known = _S.load_settings(), _servers(), []
    with contextlib.suppress(Exception):
        known = list(_mod("normet.agent.llm").known_providers())
    raw_zoom = saved.get("text_zoom", 0.0)
    return {
        "model_spec": str(saved.get("model") or ""), "effort": str(saved.get("effort") or "medium"),
        "effort_api": str(saved.get("effort_api") or "auto"),
        "typed": [t for t in (saved.get("typed") or []) if isinstance(t, str)][-50:],
        "address": {str(k): str(v) for k, v in (saved.get("address") or {}).items() if isinstance(v, str) and v.strip()},
        "servers": {n: {"address": e["address"], "key": e["key"]} for n, e in servers.items()},
        "text_zoom": max(-4.0, min(8.0, float(raw_zoom) if isinstance(raw_zoom, (int, float)) else 0.0)),
        "save_folder": str(saved.get("save_folder") or ""), "auto": bool(saved.get("auto")),
        "has_key": {p: bool(find_key(p)) for p in dict.fromkeys([*known, *servers])},
    }


def _store_key(name: str, key: str) -> None:
    if key and not keychain_store(name, key):
        _session_keys[name] = key


def update_settings(params: dict[str, Any]) -> dict[str, Any]:
    """Update preferences, history, API keys, or custom servers and return new settings."""
    llm, saved = _mod("normet.agent.llm"), dict(_S.load_settings())
    for src, dst in (("model_spec", "model"), ("effort", "effort"), ("effort_api", "effort_api")):
        if src in params and (val := _s(params.get(src))):
            saved[dst] = val
    if "typed_append" in params and (msg := _s(params.get("typed_append"))):
        typed = [t for t in (saved.get("typed") or []) if isinstance(t, str)]
        saved["typed"] = ([*typed, msg] if not typed or typed[-1] != msg else typed)[-50:]
    if "text_zoom" in params and isinstance(params.get("text_zoom"), (int, float)):
        saved["text_zoom"] = max(-4.0, min(8.0, float(params["text_zoom"])))
    for k, fn in (("save_folder", _s), ("auto", bool)):
        if k in params:
            saved[k] = fn(params.get(k))
    if dropped := _s(params.get("drop_server")):
        saved["servers"] = {k: v for k, v in (saved.get("servers") or {}).items() if k != dropped}
        llm.forget_provider(dropped)
        _session_keys.pop(dropped, None)
    if name := _s(params.get("server_name")):
        address = _s(params.get("server_address")).rstrip("/")
        if not _PROVIDER_NAME_RE.match(name):
            raise ValueError(f"invalid server name {name!r}: use letters, digits, _, . or -")
        if not address:
            raise ValueError(f"give an address for server {name!r}")
        key = _s(params.get("api_key"))
        needs_key = bool(params.get("server_needs_key")) or bool(key)
        saved["servers"] = {**dict(saved.get("servers") or {}), name: {"address": address, "key": needs_key}}
        llm.register_provider(name, address, key_env=_S.key_variable(name) if needs_key else None)
        _store_key(name, key)
    if provider := _s(params.get("provider")):
        if "base_url" in params:
            addrs = dict(saved.get("address") or {})
            addrs[provider] = addr if (addr := _s(params.get("base_url")).rstrip("/")) else ""
            saved["address"] = {k: v for k, v in addrs.items() if v}
        if "api_key" in params:
            _store_key(provider, _s(params.get("api_key")))
    _S.save_settings(saved)
    return get_settings()


def model_for(provider: str, model: str, base_url: str = "", api_key: str = "", effort: str = "") -> Any:
    """Build an ``llm.Model`` for *provider*/*model*, applying saved server addresses."""
    llm = _mod("normet.agent.llm")
    load_servers()
    name = str(model or "")
    name = name[len(provider) + 1 :] if name.startswith(provider + ":") else name
    if (entry := _servers().get(provider)) is not None:
        with contextlib.suppress(ValueError):
            llm.register_provider(provider, entry["address"], key_env=_S.key_variable(provider) if entry["key"] else None)
        spec, resolved_url = f"{provider}:{name}", base_url or entry["address"]
    else:
        saved_url = str((_S.load_settings().get("address") or {}).get(provider) or "")
        spec, resolved_url = (f"{provider}:{name}" if name else provider), (base_url or saved_url or None)
    built = llm.Model(spec, base_url=resolved_url, api_key=api_key or find_key(provider) or None, effort=None if effort in ("", "auto") else effort)
    llm.ca_bundle()
    return built


# -- window state & workflow chain -------------------------------------------------------
def _table_path(ctx: dict[str, Any]) -> str:
    table = ctx.get("table") if isinstance(ctx.get("table"), dict) else {}
    return _s(table.get("path")) or _s(ctx.get("data"))


def _run_path(ctx: dict[str, Any]) -> str:
    run = ctx.get("run")
    return _s(run.get("path") if isinstance(run, dict) else run)


def _has_running_job(ctx: dict[str, Any]) -> bool:
    if ctx.get("pending"):
        return True
    jobs = ctx.get("active_jobs")
    if isinstance(jobs, list):
        return bool(jobs)
    with contextlib.suppress(TypeError, ValueError):
        return int(jobs or 0) > 0
    return False


def state_parts(ctx: dict[str, Any], tools: Any = None) -> list[str]:
    """Concise summary items of what the window holds, for the model's state line."""
    table, parts = (ctx.get("table") if isinstance(ctx.get("table"), dict) else {}), []
    if path := _table_path(ctx):
        said = f"table {str(table.get('name') or os.path.basename(path) or 'table')!r}"
        with contextlib.suppress(TypeError, ValueError):
            if rows := int(table.get("rows") or 0):
                said += f" ({rows:,} rows)"
        if isinstance(cols := table.get("columns"), list) and cols:
            said += f", {len(cols)} columns"
        parts.append(f"{said} at {path}")
    else:
        parts.append("no table open")
    if target := _s(ctx.get("target")):
        preds = [c for x in (ctx.get("predictors") or []) if (c := _s(x))]
        parts.append(f"target {target!r}" + (f", predictors {', '.join(preds)}" if preds else ""))
    for val, fmt in ((_s(ctx.get("backend")), "backend {}"), (_run_path(ctx), "run archive {b} at {v}"), (_s(ctx.get("results")), "normalised table {b} at {v}")):
        if val:
            parts.append(fmt.format(val, v=val, b=os.path.basename(val)))
    for key, label in (("dataset_summary", "dataset summary"), ("results_summary", "result summary"), ("panel", "panel"), ("scan_summary", "scan summary")):
        if (val := ctx.get(key)) not in (None, ""):
            txt = " ".join(str(val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, default=str)).split())
            parts.append(f"{label}: {(txt[:239] + '…') if len(txt) > 240 else txt}")
    raw_jobs = ctx.get("active_jobs")
    jobs = [str(j.get("kind") or j.get("label") or j.get("id") or "job") for j in raw_jobs if isinstance(j, dict)] if isinstance(raw_jobs, list) else (_ST.active_store_jobs_brief(tools) if tools is not None else [])
    if not jobs and tools is not None and isinstance(raw_jobs, list):
        jobs = _ST.active_store_jobs_brief(tools)
    if jobs:
        parts.append(f"active jobs: {', '.join(jobs[:6])}")
    if _has_running_job(ctx):
        parts.append("a job is still running")
    return parts


def state_text(ctx: dict[str, Any], tools: Any = None) -> str:
    return "[Window now: " + "; ".join(state_parts(ctx, tools=tools)) + ".]"


def state_brief(parts: list[str]) -> str:
    """Abbreviated state line when nothing changed since the previous turn."""
    said = "; ".join(x for x in (parts[0] if parts else "no table open", parts[1] if len(parts) > 1 else "") if x)
    return f"[Window now: as before -- {said}; unchanged since the last message.]"


def chain_left(ctx: dict[str, Any], called: set) -> list[str]:
    """Steps of Full automatic's chain not yet completed."""
    if not _table_path(ctx) and not _run_path(ctx):
        return []
    done = {"data": "inspect_data" in called, "setup": "propose_setup" in called, "train": bool(_run_path(ctx)) or "train" in called, "normalise": bool(_s(ctx.get("results"))) or "normalise" in called, "decompose": "decompose" in called}
    left = [step for step in CHAIN if not done[step]]
    return ["wait", *left] if _has_running_job(ctx) else left


def nudge_text(left: list[str], state: str, talk: str | None = None, ui_lang: str = "en") -> str:
    """Prompt nudging a model that paused before Full automatic's chain finished."""
    return _S.format_nudge(left, state, CHAIN_TEXT, "the step under way: job_status", reply_language_text(talk, ui_lang))


def _columns(ctx: dict[str, Any], session: Any = None) -> list[str]:
    table = ctx.get("table") if isinstance(ctx.get("table"), dict) else {}
    if isinstance(sent := table.get("columns"), list) and sent:
        return [str(c) for c in sent]
    if not (path := _table_path(ctx)):
        raise ValueError("no table is open: open one in the window, or name the file")
    try:
        stamp = os.path.getmtime(path)
    except OSError:
        stamp = 0.0
    cache = getattr(session, "_columns_cache", None) if session is not None else None
    if cache and cache[0] == path and cache[1] == stamp:
        return list(cache[2])
    columns = [str(c) for c in _mod("normet.io.tables").read_table(path).columns]
    if session is not None:
        session._columns_cache = (path, stamp, columns)
    return columns


# -- saving deliverables & applying cards ------------------------------------------------
def _result_frames(results_path: str) -> list[tuple[str, Any]]:
    if not (path := _s(results_path)):
        return []
    read_table = _mod("normet.io.tables").read_table
    if os.path.isdir(path):
        return [(os.path.splitext(n)[0], read_table(os.path.join(path, n))) for n in sorted(os.listdir(path)) if os.path.isfile(os.path.join(path, n)) and n.lower().endswith(".csv")]
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no result {path}")
    if path.endswith(".joblib"):
        res = _mod("normet").load_run(path).result
        return [("normalise", res)] if isinstance(res, _mod("pandas").DataFrame) else []
    return [(os.path.splitext(os.path.basename(path))[0] or "result", read_table(path))]


def _native_jobs() -> list[dict[str, Any]]:
    home = os.environ.get("NORMET_JOBS") or os.path.join(os.path.expanduser("~"), ".normet", "native-jobs")
    try:
        names = sorted(os.listdir(home), reverse=True)
    except OSError:
        return []
    records: list[dict[str, Any]] = []
    for name in names:
        with contextlib.suppress(OSError, ValueError), open(os.path.join(home, name, "job.json"), encoding="utf-8") as fh:
            if isinstance(meta := json.load(fh), dict):
                records.append({**meta, "folder": os.path.join(home, name)})
    return records


def _command_entries(jobs: list[dict[str, Any]] | None) -> list[Any]:
    cl = _mod("normet.gui.commandlog")
    entries: list[Any] = []
    for meta in jobs or []:
        if not isinstance(meta, dict) or not isinstance(argv := meta.get("argv"), list) or not argv:
            continue
        folder, state = str(meta.get("folder") or ""), str(meta.get("state") or "")
        code = f"subprocess.run({cl.literal(['normet', *[str(a) for a in argv]])}{f', cwd={cl.literal(folder)}' if folder else ''}, check=True)"
        note = f"job {meta.get('id', '')}" + (f" ({state})" if state else "")
        entries.append(cl.Entry(f"normet {meta.get('label') or argv[0] or 'job'}", code, notes=(note,) if note.strip() else (), imports=("import subprocess",)))
    return entries


def save_items(
    folder: str, items: list[str], data_path: str = "", results_path: str = "",
    *, jobs: list[dict[str, Any]] | None = None, lang: str = "en",
) -> dict[str, Any]:
    """Write requested save-card items into *folder*, skipping unavailable parts."""
    dest, written, skipped = (os.path.abspath(os.path.expanduser(d)) if (d := _s(folder)) else auto_folder({"data": data_path})), [], []
    os.makedirs(dest, exist_ok=True)
    for item in dict.fromkeys(_s(i).lower() for i in (items or [])):
        try:
            if item in ("results", "report"):
                if not (tables := _result_frames(results_path)):
                    skipped.append(f"{item} (no result table yet)")
                    continue
                for kind, frame in tables:
                    if item == "results":
                        path = os.path.join(dest, f"normet_{kind}.csv")
                        frame.to_csv(path)
                    else:
                        nm, path = _mod("normet"), os.path.join(dest, f"normet_{kind}_report.html")
                        run = nm.load_run(results_path) if str(results_path or "").endswith(".joblib") else None
                        if run is None or not hasattr(run.result, "columns"):
                            run = nm.make_run(frame, kind=kind, config={}, df=_mod("normet.io.tables").read_table(data_path) if data_path and os.path.isfile(data_path) else None)
                        with _REPORT_LOCK:
                            nm.generate_html_report(run, path, lang=lang)
                    written.append(path)
            elif item == "script":
                if not (entries := _command_entries(jobs if jobs is not None else _native_jobs())):
                    skipped.append("script (nothing in the job history yet)")
                    continue
                path = os.path.join(dest, "normet_session.py")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(_mod("normet.gui.commandlog").CommandLog(entries).script(title="A normet session, from the app's job history"))
                written.append(path)
            elif item == "session":
                if not data_path or not os.path.isfile(data_path):
                    skipped.append("session (no table is open)")
                    continue
                run = None
                if str(results_path or "").endswith(".joblib"):
                    with contextlib.suppress(Exception):
                        run = _mod("normet").load_run(results_path)
                cfg = dict((getattr(run, "metadata", None) or {}).get("config") or {})
                if "covariates" in cfg and "features" not in cfg:
                    cfg["features"] = cfg.pop("covariates")
                path = os.path.join(dest, "normet_session.normet")
                _mod("joblib").dump({"version": _mod("normet.gui._saved").VERSION, "saved": _mod("datetime").datetime.now().isoformat(timespec="seconds"), "label": os.path.basename(data_path), "df_raw": _mod("normet.io.tables").read_table(data_path), "config": cfg, "df_prep": getattr(run, "df_prep", None), "model": getattr(run, "model", None), "chronos": False, "trained_features": list(cfg.get("features") or []), "results": {"normalise": run.result} if run is not None and isinstance(run.result, _mod("pandas").DataFrame) else {}, "multiscale": None, "commands": list(_command_entries(jobs)), "ran": {}}, path, compress=3)
                written.append(path)
            else:
                skipped.append(f"{item} (not one of {', '.join(SAVE_ITEMS)})")
        except Exception as exc:  # noqa: BLE001
            skipped.append(f"{item} ({type(exc).__name__}: {exc})")
    return {"written": written, "skipped": skipped, "folder": dest}


def apply_names(results: str, names: list[str], session: Any = None) -> dict[str, Any]:
    """Persist analyst-confirmed factor names beside *results* and update *session*."""
    path, wanted = _resolve_existing(results, "result file"), [_s(n) for n in (names or [])]
    if not wanted or any(not n for n in wanted):
        raise ValueError("give one non-empty name per factor, in their order")
    sidecar = os.path.splitext(path)[0] + ".names.json"
    _write_json(sidecar, {"results": path, "names": wanted, "when": time.strftime("%Y-%m-%d %H:%M")})
    if session is not None:
        with _ctx_lock(session):
            session.ctx["names"] = session.ctx["factor_names"] = wanted
            session._named = True
    return {"ok": True, "path": sidecar, "results": path, "names": wanted, "text": f"Named the result's {len(wanted)} factor(s)."}


def apply_interpretation(
    results: str, text: str, lang: str = "en", model: str = "", provider: str = "", session: Any = None
) -> dict[str, Any]:
    """Persist an interpretation sidecar beside *results* and rebuild the HTML report."""
    path = _resolve_existing(results, "result file")
    if not (body := _s(text)):
        raise ValueError("the interpretation is empty")
    sidecar = os.path.splitext(path)[0] + ".interpretation.json"
    _write_json(sidecar, {"text": body, "source": {"model": str(model or ""), "provider": str(provider or ""), "when": time.strftime("%Y-%m-%d %H:%M")}})
    report = ""
    if path.endswith(".joblib") and session is not None:
        html_mod, re_mod = _mod("html"), _mod("re")
        session._engine().write_report(path)
        report = os.path.splitext(path)[0] + "_report.html"
        with open(report, encoding="utf-8") as fh:
            page = fh.read()
        heading = "Interpretation" if str(lang).lower().startswith("en") else "结果解读"
        paras = "".join(f"<p>{html_mod.escape(p.strip())}</p>" for p in body.split("\n\n") if p.strip())
        section = f'<section id="{_INTERPRETATION_ID}">\n<h2>{html_mod.escape(heading)}</h2>\n{paras}\n</section>'
        page = re_mod.sub(rf'<section id="{_INTERPRETATION_ID}">.*?</section>', lambda _: section, page, flags=re_mod.S)
        page = page if f'id="{_INTERPRETATION_ID}"' in page else page.replace("</body>", section + "\n</body>", 1)
        with open(report, "w", encoding="utf-8") as fh:
            fh.write(page)
    if session is not None:
        with _ctx_lock(session):
            session.ctx["interpretation"], session._interpreted = body, True
    return {"ok": True, "path": report or sidecar, "sidecar": sidecar, "report": report, "results": path, "text": f"Wrote the interpretation into {report}." if report else f"Saved the interpretation beside {os.path.basename(path)}."}


# -- engine toolset ----------------------------------------------------------------------
class _Stopped(Exception):
    """Raised when the analyst stops a turn while a tool waits on a job."""


def _wait(job_id: str, tools: Any, session: Any, kind: str = "") -> dict[str, Any]:
    """Poll a job until completion or TOOL_WAIT, emitting progress events on changes."""
    deadline, last_line = time.monotonic() + TOOL_WAIT, ""
    while True:
        job = tools.store.status(job_id)
        if session is not None:
            state, ahead, tail = str(job.get("state") or "running"), job.get("ahead"), ""
            said = state + (f", {ahead} ahead" if ahead else "")
            with contextlib.suppress(Exception):
                tail = tools.store.text(str(job.get("id") or ""), "stderr.txt", tail=300).strip()
            line = f"{said}: {tail.splitlines()[-1].strip()[-140:]}" if tail else said
            if line != last_line:
                last_line = line
                session._emit("progress", job_id=job_id, kind=kind or str(job.get("kind") or ""), text=line)
        if str(job.get("state") or "") in ("done", "failed", "cancelled") or time.monotonic() >= deadline:
            return job
        if session is not None and session._cancelled():
            raise _Stopped("stopped by the analyst")
        time.sleep(JOB_POLL)


def build_tools(
    tools: Any, ctx: dict[str, Any],
    publish: Callable[[str, str, str | None, dict[str, Any]], None] | None = None,
    session: Any = None, *, state_gated: bool = False,
) -> list[Any]:
    """Build the tool list exposed to the model: engine readings, jobs, audits, and cards."""
    L = _mod("normet.agent.llm")
    _auto = lambda: bool(getattr(session, "auto", False))  # noqa: E731
    _next_hint = lambda k: f"\nThen: {NEXT_TEXT[k]}." if session is not None and k in NEXT_TEXT else ""  # noqa: E731

    def _emit(kind: str, /, **data: Any) -> None:
        if (emit := getattr(session, "_emit", None)) is not None:
            emit(kind, **data)

    def _require_table() -> str:
        if not (path := _table_path(ctx)):
            raise ValueError("no table is open: open one in the window, or name the file")
        return path

    def _setup() -> tuple[str, list[str]]:
        _require_table()
        target, predictors = _s(ctx.get("target")), [c for x in (ctx.get("predictors") or []) if (c := _s(x))]
        if not target or not predictors:
            raise ValueError("no target and predictors are set: call propose_setup first, or name them")
        return target, predictors

    def _run_step(kind: str, argv: list[str], opts: list[tuple[str, Any]], label: str, out_name: str, missing: str, reader: Callable[[str], str], ctx_key: str, pub_kind: str, pub_extra: dict[str, Any], tail_fn: Callable[[str], str]) -> str:
        argv += [x for f, v in opts if v not in (None, "") for x in (f, str(v))]
        if not (job_id := str(tools.store.submit(kind, argv, label=label).get("id") or "")):
            raise RuntimeError(f"the job store did not name the {kind} job")
        ctx["pending"] = job_id
        try:
            job = _wait(job_id, tools, session, kind=kind)
        finally:
            ctx.pop("pending", None)
        state, jid = str(job.get("state") or ""), str(job.get("id") or "")
        if state != "done":
            if state == "failed":
                return f"job {jid} failed ({tools.store.text(jid, 'stderr.txt', tail=1500).strip() or 'see its log'})"
            return f"job {jid} was cancelled" if state == "cancelled" else f"Job {jid} is still {state or 'running'}; read it with job_status({jid!r}) once it has ended, then go on."
        if not os.path.isfile(out := os.path.join(str(job.get("folder") or ""), out_name)):
            raise RuntimeError(f"job {jid} wrote no {missing}")
        reading = reader(out)
        ctx[ctx_key] = out
        if session is not None:
            session._called.add(kind)
            if kind == "train":
                session._last_run = out
        if publish is not None:
            publish(out, pub_kind, None, pub_extra)
        return reading + tail_fn(out) + _next_hint(kind)

    def inspect_data(target: str | None = None) -> str:
        """Inspect the open table: size, span, cadence, gaps, column roles, missingness, range, and target correlations."""
        return tools.inspect_data(_require_table(), target=target or _s(ctx.get("target")) or None) + _next_hint("inspect_data")

    def job_status(job_id: str) -> str:
        """Check a submitted job's state, elapsed time, files, and reading once finished."""
        return tools.job_status(job_id)

    def train(backend: str | None = None, split_method: str | None = None, train_fraction: float | None = None, seed: int | None = None) -> str:
        """Train the model from the target and predictors on screen and return its fit reading and run archive."""
        table, (target, preds) = _table_path(ctx), _setup()
        return _run_step("train", ["train", table, "--target", target, "--covariates", ",".join(preds), "--run-path", "run"], [("--backend", backend or _s(ctx.get("backend")) or None), ("--split-method", split_method), ("--train-fraction", train_fraction), ("--seed", seed)], f"train {target}", "run.joblib", "run archive", tools.read_run, "run", "run", {"data": table}, lambda out: f"\nRun archive: {out}\nThe model's job is this session's; say how it fits the testing rows.")

    def normalise(n_samples: int | None = None, seed: int | None = None) -> str:
        """Normalise the trained model's record using the active run archive and return its reading."""
        run = _run_path(ctx) or (getattr(session, "_last_run", "") if session else "")
        if not run or not os.path.isfile(run):
            raise ValueError(f"no run archive {run}: train first, or open it on screen" if run else "no model has been trained yet: call train first")
        return _run_step("normalise", ["normalise", run, "--out", "normalised.csv"], [("--n-samples", n_samples), ("--seed", seed)], "normalise", "normalised.csv", "normalised table", lambda p: tools.read_result(p, "normalised"), "results", "normalise", {"data": _table_path(ctx), "run": run}, lambda out: f"\nNormalised table: {out}\nRun archive: {run}")

    def decompose(method: str = "emission", n_samples: int | None = None, seed: int | None = None) -> str:
        """Decompose the series by time scale ('emission') or weather variable ('meteorology')."""
        table, (target, preds) = _table_path(ctx), _setup()
        return _run_step("decompose", ["analyse", "decompose", table, "--target", target, "--covariates", ",".join(preds), "--method", str(method or "emission"), "--out", "decomposition.csv"], [("--n-samples", n_samples), ("--seed", seed)], f"decompose {method}", "decomposition.csv", "decomposition", lambda p: tools.read_result(p, "decomposition"), "decomposition", "decompose", {"data": table}, lambda out: f"\nDecomposition table: {out}")

    def propose_setup(target: str, predictors: list[str], reasons: str, confidence: float, change_if: str = "") -> str:
        """Recommend target and meteorological predictors as an interactive Apply card."""
        if not (wanted := _s(target)):
            raise ValueError("name the target column")
        if not (features := [c for x in (predictors or []) if (c := _s(x))]):
            raise ValueError("name the predictor columns")
        if wanted in features:
            raise ValueError("the target cannot also be a predictor")
        if missing := [c for c in [wanted, *features] if c not in _columns(ctx, session)]:
            raise ValueError(f"the table has no column {', '.join(missing)}")
        try:
            sure = f"{max(0.0, min(1.0, float(confidence))):.2f}"
        except (TypeError, ValueError):
            sure = str(confidence).strip()
        ctx["target"], ctx["predictors"], bend = wanted, features, None
        if bool(getattr(session, "arbiter", False)):
            raw = ctx.get("bend", ctx.get("count_bend"))
            b_sum, raw = (str(raw.get("summary") or ""), raw.get("value") or raw.get("k") or raw.get("factors")) if isinstance(raw, dict) else ("", raw)
            with contextlib.suppress(TypeError, ValueError):
                bend = {"n": int(raw), "summary": b_sum}
        carried = _auto()
        _emit("proposal", factors=len(features), target=wanted, predictors=features, confidence=sure, reasons=str(reasons), change_if=str(change_if or ""), carried_out=carried, **({"bend": bend["n"], "bend_summary": bend["summary"]} if bend else {}))
        arbiter = f" The window's own reading names {bend['n']}: the card says so beside yours." if bend else ""
        return ("Applied at once (full automatic is on): the panel has the target and predictors ticked. Go on with the chain; do not propose the same set-up again." if carried else "Shown to the analyst as a card; its Apply ticks the set-up and starts training. Stop here and let them answer.") + arbiter

    def propose_save(items: list[str], reasons: str = "") -> str:
        """Offer to save any of report, results, script, or session via a Save card."""
        wanted = list(dict.fromkeys(_s(i).lower() for i in (items or [])))
        if bad := [k for k in wanted if k not in SAVE_ITEMS]:
            raise ValueError(f"items: any of {', '.join(SAVE_ITEMS)} ({bad[0]!r} given)")
        if not wanted:
            raise ValueError(f"items: any of {', '.join(SAVE_ITEMS)}")
        if not (target := _run_path(ctx) or _s(ctx.get("results")) or _table_path(ctx)):
            raise ValueError("nothing is on screen to save: open a table or train a model")
        if session is not None:
            session._saved = True
        if _auto():
            folder = auto_folder(ctx)
            _emit("save", items=wanted, reasons=str(reasons), results=target, carried_out=True, auto_folder=folder)
            return f"Saving {', '.join(wanted)} automatically into {folder} (full automatic is on)."
        _emit("save", items=wanted, reasons=str(reasons), results=target)
        return "Shown to the analyst with a Save button: they pick the folder, and the files are written there. Nothing is written until they do."

    def propose_open(path: str, reasons: str = "") -> str:
        """Offer to open a saved session (.normet), run archive (.joblib), or table file."""
        resolved = _resolve_existing(path, "file")
        carried, revealed = _auto(), resolved.lower().endswith(".normet")
        _emit("open", path=resolved, reasons=str(reasons), carried_out=carried)
        if carried:
            return f"Revealed in Finder: {resolved}. The Qt window's File -> Load Results opens it; say what it holds." if revealed else f"Opened on screen: {resolved}. Read it with the tools."
        return "Shown to the analyst with an Open button; it is revealed in Finder (the Qt window's File -> Load Results opens the bundle). Say what it holds and stop." if revealed else "Shown to the analyst with an Open button; the file opens when they click it. Say what it holds and stop."

    def view_figure(kind: str = "normalised", dpi: int = 110) -> str:
        """Render a diagnostic figure (normalised, model, importance, decomposition, scm, imputation) into the chat."""
        figures = _mod("normet.agent.tools").FIGURES
        chosen = "importance" if (raw := _s(kind, "normalised").lower()) == "feature_importance" else raw
        if chosen not in figures:
            raise ValueError(f"kind is one of {', '.join(figures)}")
        run, res, tbl = _run_path(ctx) or (getattr(session, "_last_run", "") if session else ""), _s(ctx.get("results")), _table_path(ctx)
        if not (source := {"model": run, "importance": run, "decomposition": str(ctx.get("decomposition") or "") or res or tbl, "scm": res or tbl, "imputation": res or tbl}.get(chosen, run or res or tbl)):
            raise ValueError("nothing is on screen to draw: open a table or train a model")
        kw = _filter_kwargs(tools.figure, {"cutoff": _s(ctx.get("cutoff")) or None, "dpi": max(72, min(int(dpi or 110), 150))})
        try:
            caption, png = tools.figure(source, chosen, **kw)
        except TypeError:
            caption, png = tools.figure(source, chosen)
        b64, path = _mod("base64").b64encode(png).decode("ascii"), _write_asset("assistant_figures", f"{chosen}_{uuid.uuid4().hex[:8]}.png", png)
        _emit("figure", kind=chosen, title=caption, data_url="data:image/png;base64," + b64, **({"path": path} if path else {}))
        if isinstance(pending := getattr(session, "_pending_tool_images", None), list):
            with _ctx_lock(session):
                pending.append(b64)
        return caption

    def _run_audit(attr: str, label: str, target: str | None) -> str:
        path, wanted = _require_table(), target or _s(ctx.get("target"))
        if not wanted:
            raise ValueError(f"name the target column for {label}")
        return str(getattr(tools, attr)(path, target=wanted))

    def audit_mediation(target: str | None = None) -> str:
        """Audit thermal bidirectional causality (T -> E -> Y heating/BVOC mediation) on the open table."""
        return _run_audit("audit_mediation", "mediation audit", target)

    def audit_eiv(target: str | None = None) -> str:
        """Audit diurnal reanalysis BLH errors-in-variables (nocturnal proxy leakage) on the open table."""
        return _run_audit("audit_eiv", "EIV audit", target)

    def full_diagnosis(include_figures: bool = False) -> str:
        """Run model fit, normalised summary, trend, thermal mediation audit, and diurnal BLH EIV audit concurrently."""
        return _ST.run_full_diagnosis(tools, ctx, last_run=str(getattr(session, "_last_run", "") or ""), render_figure=view_figure if callable(getattr(tools, "figure", None)) else None, include_figures=bool(include_figures), is_multimodal_api=str(getattr(session, "provider", "") or "").lower() in _ST.MULTIMODAL_API_PROVIDERS)

    specs: list[Any] = [
        L.as_tool(inspect_data),
        *(L.as_tool(fn, name=n) for n, fn in (("list_examples", getattr(tools, "list_examples", None)), ("read_result", getattr(tools, "read_result", None)), ("trend", getattr(tools, "trend", None)), ("jobs", getattr(tools, "list_jobs", None) or getattr(tools, "jobs", None))) if callable(fn)),
        *(L.as_tool(w) for a, w in (("audit_mediation", audit_mediation), ("audit_eiv", audit_eiv)) if callable(getattr(tools, a, None))),
        *(L.as_tool(fn) for fn in (full_diagnosis, job_status, propose_setup, train, normalise, decompose, propose_save, propose_open, view_figure)),
    ]
    return _ST.filter_tools_by_stage(specs, ctx=ctx, last_run=str(getattr(session, "_last_run", "") or "")) if state_gated else specs


# -- conversation session ----------------------------------------------------------------
def _cli_env(chat: Any) -> dict[str, str]:
    env, hosts = C._env_with(chat.command, chat.env()), "127.0.0.1,localhost,::1"
    for key in ("NO_PROXY", "no_proxy"):
        env[key] = hosts + ("," + old if (old := str(env.get(key) or "")) else "")
    return env


def _cli_parts(provider: str, model: str) -> tuple[str, str]:
    agent = provider[4:] if provider.startswith("cli:") else provider
    if agent not in C.AGENTS:
        raise ValueError(f"unknown command-line agent {agent!r}; the agents are {', '.join(C.AGENTS)}")
    name = _s(model, "default")
    return agent, (name[4:].split(":", 1)[1] or "default") if name.startswith("cli:") and ":" in name[4:] else name


def _not_offered_msg(name: str, by_name: dict[str, Any]) -> str:
    close = _mod("difflib").get_close_matches(name, list(by_name), n=3)
    hint = f"; did you mean {', '.join(close)}?" if close else ""
    return f"no tool {name!r}{hint} -- the tool list names them"


def _empty_reply_msg(reason: str, reasoning_text: str) -> str:
    why = reason or "unknown"
    return (
        "The model reached its output token limit before producing a reply (finish_reason=length). Lower Effort or ask a shorter follow-up." if reason == "length"
        else f"The model returned only internal reasoning and no final answer (finish_reason={why}). Try asking again or lowering Effort." if reasoning_text.strip()
        else f"The model returned an empty reply (finish_reason={why})."
    )


class Session:
    """One analyst conversation: agent driver, engine tools, turn thread, and event buffer."""

    _finish_reason = staticmethod(_loop.extract_finish_reason)

    def __init__(
        self, provider: str, model: str = "", effort: str = "", context: dict[str, Any] | None = None,
        base_url: str = "", api_key: str = "", auto: bool = False, arbiter: bool = False,
        tools: Any = None, on_event: Callable[[str], None] | None = None, history: list[dict[str, Any]] | None = None,
    ) -> None:
        self.id, self.provider = uuid.uuid4().hex[:12], _s(provider)
        if not self.provider:
            raise ValueError("name a provider: a provider id, cli:<agent>, or a server")
        self.model, self.effort, self.auto, self.arbiter = _s(model), _s(effort), bool(auto), bool(arbiter)
        self.ctx, self._lock, self._on_event, self._last_push = dict(context or {}), threading.Lock(), on_event, 0.0
        self._events, self._messages, self._pending_tool_images, self._cli_turn_tool_outputs = [], [], [], []
        self._active = self._turn_visible = self._turn_errored = self._cancel_requested = self._cli_interrupted = self._saved = False
        self._kind, self._given_tools, self._base_url, self._api_key, self._called = ("cli" if self.provider.startswith("cli:") else "api"), tools, base_url, api_key, set()
        self._engine_cache = self._engine_key = self._columns_cache = self._server = self._chat = self._talk = self._last_state = None
        self._seed_history_prompt = self._cli_turn_text = self._cli_shown = self._last_run = ""
        if history:
            self._load_prior_history(history)
        if self._kind == "cli":
            agent, name = _cli_parts(self.provider, self.model)
            self._server = C.ToolServer(lambda: build_tools(self._engine(), self.ctx, self._publish, self), instructions=SYSTEM, check=check_arguments, on_call=lambda tool, args: self._emit("step", name=tool, args=_format_args(args)), on_result=self._on_cli_tool_result)
            self._chat = C.make_chat(agent, name, self.effort, self._server)
            if self._chat is None:
                raise RuntimeError(f"{agent} is not installed")
            for sig, slot in ((self._chat.text, self._on_cli_text), (self._chat.step, lambda s: self._emit("step", name=s)), (self._chat.turn_done, self._emit_usage), (self._chat.failed, self._on_cli_failed)):
                sig.connect(slot) if Qt is None else sig.connect(slot, Qt.ConnectionType.DirectConnection)

    def _engine(self) -> Any:
        if self._given_tools is not None:
            return self._given_tools
        roots = [os.path.expanduser("~")]
        for path in (_table_path(self.ctx), _run_path(self.ctx), _s(self.ctx.get("results"))):
            if path and (folder := path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))) not in roots:
                roots.append(folder)
        key = tuple(roots)
        if self._engine_cache is None or self._engine_key != key:
            self._engine_cache, self._engine_key = _mod("normet.agent.tools").Tools(roots=roots), key
        return self._engine_cache

    def _load_prior_history(self, history: list[dict[str, Any]]) -> None:
        summary: list[str] = []
        for item in history[-24:]:
            if not isinstance(item, dict) or not (txt := _s(item.get("text"))):
                continue
            role = item.get("role")
            if role == "user":
                self._messages.append({"role": "user", "content": txt})
                summary.append(f"Analyst: {txt[:300]}")
            elif role == "assistant":
                self._messages.append({"role": "assistant", "text": txt, "calls": []})
                summary.append(f"Assistant: {txt[:400]}")
        if self._messages and self._messages[-1]["role"] == "user":
            self._messages.pop()
        if summary:
            self._seed_history_prompt = "[Resumed conversation summary]\n" + "\n".join(summary[-10:])

    def _on_cli_text(self, delta: str) -> None:
        self._cli_turn_text += str(delta or "")
        vis = _visible_part(self._cli_turn_text)
        start, self._cli_shown = (len(self._cli_shown) if vis.startswith(self._cli_shown) else len(os.path.commonprefix([self._cli_shown, vis]))), vis
        if new := vis[start:]:
            self._emit("text", text=new)

    def _on_cli_tool_result(self, name: str, text: Any, error: bool) -> None:
        if not error:
            self._called.add(name)
            if hasattr(self, "_cli_turn_tool_outputs"):
                self._cli_turn_tool_outputs.append(str(text or ""))
        self._emit("tool_result", name=name, text=str(text or "")[:4000], error=bool(error))

    def _on_cli_failed(self, text: str) -> None:
        if C.stream_interrupted(str(text or "")):
            self._cli_interrupted = True
        else:
            self._emit("error", text=text)

    def _emit_usage(self, usage: Any) -> None:
        if isinstance(usage, dict) and ((inp := int(usage.get("input", 0) or 0)) | (out := int(usage.get("output", 0) or 0))):
            self._emit("usage", input=inp, output=out)

    @property
    def system(self) -> str:
        return SYSTEM.replace(_ASKED, _AUTO) if self.auto else SYSTEM

    def set_mode(self, auto: bool | None = None, arbiter: bool | None = None) -> dict[str, Any]:
        self.auto = self.auto if auto is None else bool(auto)
        self.arbiter = self.arbiter if arbiter is None else bool(arbiter)
        return {"auto": self.auto, "arbiter": self.arbiter}

    def _notify_push(self, force: bool = False) -> None:
        cb, now = getattr(self, "_on_event", None), time.monotonic()
        if cb is None or (not force and (now - getattr(self, "_last_push", 0.0)) < 0.04):
            return
        self._last_push = now
        with contextlib.suppress(Exception):
            cb(self.id)

    def _append_event_locked(self, event: dict[str, Any]) -> None:
        if len(self._events) >= MAX_SESSION_EVENTS:
            del self._events[: MAX_SESSION_EVENTS // 4]
        self._events.append(event)

    def _emit(self, kind: str, /, **data: Any) -> None:
        with self._lock:
            if kind in ("text", "reasoning_delta") and self._events and self._events[-1].get("type") == kind:
                self._events[-1]["text"] = str(self._events[-1].get("text") or "") + str(data.get("text") or "")
            elif kind == "progress" and self._events and self._events[-1].get("type") == "progress":
                self._events[-1] = {"type": "progress", **data}
            else:
                self._append_event_locked({"type": kind, **data})
            self._turn_visible = self._turn_visible or (kind in _VISIBLE_EVENTS)
            self._turn_errored = self._turn_errored or (kind == "error")
        self._notify_push(force=(kind not in ("text", "reasoning_delta", "progress")))

    def poll(self) -> dict[str, Any]:
        with self._lock:
            events, self._events = self._events, []
            return {"events": events, "active": self._active}

    def set_context(self, context: dict[str, Any]) -> None:
        ctx = dict(context or {})
        with self._lock:
            active = bool(getattr(self, "_active", False))
            for k, typ in (("table", dict), ("data", str), ("run", str), ("results", str)):
                v = ctx.pop(k, None)
                if isinstance(v, typ) and (v.strip() if isinstance(v, str) else v):
                    self.ctx[k] = v
                elif not active:
                    self.ctx.pop(k, None)
            for k in ("dataset_summary", "results_summary", "panel", "active_jobs", "scan_summary"):
                if v := ctx.pop(k, None):
                    self.ctx[k] = v
                else:
                    self.ctx.pop(k, None)
            self.ctx.update(ctx)
        self._engine_key = None

    def _publish(self, results: str, kind: str, bundle: str | None, table: dict[str, Any]) -> None:
        event = {"type": "results", "results": results, "kind": kind, "bundle": bundle or "", **{k: table[k] for k in ("example", "data", "normalised", "run") if table.get(k)}}
        if derived := self.ctx.pop("_derived_from", None):
            event["derived_from"] = derived
        with self._lock:
            self._append_event_locked(event)
            self._turn_visible = True
        self._notify_push(force=True)

    def _sleep_cancellable(self, seconds: float) -> bool:
        deadline = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < deadline and not self._cancelled():
            time.sleep(min(0.2, max(0.01, deadline - time.monotonic())))
        return self._cancelled()

    @staticmethod
    def _prepare_attachments(attachments: list[dict[str, Any]] | None) -> tuple[list[str], list[dict[str, str]]]:
        b64m, lines, images = _mod("base64"), [], []
        for item in (attachments or [])[:8]:
            if not isinstance(item, dict):
                continue
            kind, path = _s(item.get("kind"), "file").lower(), _s(item.get("path"))
            name = _s(item.get("name")) or (os.path.basename(path) if path else "attachment")
            if kind != "image":
                if path:
                    lines.append(f"[Attached file: {name} ({path})]")
                continue
            mt, raw, b64 = _s(item.get("media_type")), _s(item.get("data") or item.get("data_url")), ""
            if raw.startswith("data:") and ";base64," in raw:
                head, _, b64 = raw.partition(";base64,")
                mt = mt or head[5:]
            elif raw:
                b64 = raw
            elif path and os.path.isfile(path):
                mt = mt or _EXT_MIME.get(os.path.splitext(path)[1].lower(), "image/png")
                with contextlib.suppress(OSError), open(path, "rb") as fh:
                    if len(raw_bytes := fh.read()) <= 8 * 1024 * 1024:
                        b64 = b64m.b64encode(raw_bytes).decode("ascii")
            mt = mt or "image/png"
            if b64:
                images.append({"media_type": mt, "data": b64})
                if not path:
                    with contextlib.suppress(ValueError):
                        path = _write_asset("assistant_uploads", f"upload_{uuid.uuid4().hex[:8]}{_MIME_EXT.get(mt, '.png')}", b64m.b64decode(b64))
            lines.append(f"[Attached image: {name} ({path})]" if path else f"[Attached image: {name}]")
        return lines, images

    def send(self, text: str, notes: list[str] | None = None, attachments: list[dict[str, Any]] | None = None) -> None:
        expanded = _K.expand_kernel_slash_command(text)
        lang, parts = written_language(expanded), state_parts(self.ctx, tools=self._given_tools)
        prefix = [state_brief(parts) if getattr(self, "_last_state", None) == parts else state_text(self.ctx, tools=self._given_tools)]
        if self._kind == "cli" and getattr(self, "_seed_history_prompt", ""):
            prefix.append(self._seed_history_prompt)
            self._seed_history_prompt = ""
        att_lines, att_images = self._prepare_attachments(attachments)
        framed = "\n".join([*prefix, *(n for x in (notes or []) if (n := _s(x))), *att_lines]) + "\n\n" + expanded
        with self._lock:
            if self._active:
                raise RuntimeError("the assistant is still answering the last message")
            self._active, self._cancel_requested, self._turn_visible, self._turn_errored, self._cli_interrupted = True, False, False, False, False
            self._cli_turn_text, self._cli_shown, self._cli_turn_tool_outputs, self._last_state = "", "", [], list(parts)
            self._talk = lang or self._talk
        threading.Thread(target=self._run_turn, args=(framed, att_images), daemon=True).start()

    def _cancelled(self) -> bool:
        with self._lock:
            return self._cancel_requested

    def _mend_messages(self, note: str = "(stopped by the analyst)") -> None:
        if not self._messages:
            return
        last = self._messages[-1]
        if last.get("role") == "assistant" and last.get("calls"):
            self._messages.append({"role": "tool", "results": [{"id": c.id, "text": note, "error": True} for c in last["calls"]]})
        elif last.get("role") == "user":
            self._messages.append({"role": "assistant", "text": note, "calls": []})

    def _run_turn(self, text: str, images: list[dict[str, str]] | None = None) -> None:
        try:
            self._run_cli(text) if self._kind == "cli" else self._run_api(text, images=images)
        except Exception as exc:  # noqa: BLE001
            if self._kind == "api":
                self._mend_messages(f"(error: {type(exc).__name__})")
            self._emit("error", text=f"{type(exc).__name__}: {exc}")
        finally:
            with self._lock:
                self._active = False
            self._emit("done")

    def _emit_claim_audit(self, reply_text: str, outputs: list[str]) -> None:
        if reply_text and outputs and (audit := _K.verify_reply_numeric_claims(reply_text, outputs)).get("checked", 0) > 0:
            self._emit("claim_audit", **audit)

    def _run_cli(self, text: str) -> None:
        chat, current_text, code, tail_lines = self._chat, text, 0, []
        for attempt in range(3):
            self._cli_interrupted = False
            chat.before()
            if self._cancelled():
                chat.after()
                return
            system, tail_lines = self.system, []
            message = chat.message(current_text, system)
            process = chat.proc = subprocess.Popen(chat.argv(system), cwd=chat.workspace, env=_cli_env(chat), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            if self._cancelled():
                _terminate_proc(process)
            try:
                if message is not None:
                    process.stdin.write((message if isinstance(message, str) else json.dumps(message)) + "\n")
                process.stdin.close()
            except (OSError, ValueError) as exc:
                self._emit("error", text=str(exc))
            assert process.stdout is not None
            for raw in process.stdout:
                if (line := raw.strip()).startswith("{"):
                    with contextlib.suppress(ValueError):
                        chat.parse(json.loads(line))
                    continue
                if line:
                    tail_lines = [*tail_lines[-4:], line]
                if C.stream_interrupted(line):
                    self._cli_interrupted = True
                elif line.lower().startswith("error"):
                    self._emit("error", text=line)
            code = process.wait()
            chat.after()
            if getattr(self, "_cli_interrupted", False) and not self._cancelled():
                if attempt < 2:
                    self._emit("note", text=f"The stream was interrupted; continuing (attempt {attempt + 1} of 2).")
                    current_text = C.STREAM_INTERRUPTED
                    continue
                self._emit("error", text=C.STREAM_INTERRUPTED)
            break
        clean_cli, next_said = split_next(getattr(self, "_cli_turn_text", ""))
        self._emit_claim_audit(clean_cli, getattr(self, "_cli_turn_tool_outputs", []))
        if next_said:
            self._emit("suggestion", text=next_said)
        if not self._cancelled():
            detail = (": " + " | ".join(tail_lines[-3:])) if tail_lines else ""
            if code != 0 and not self._turn_errored:
                self._emit("error", text=f"{self.provider} exited with status {code}{detail}")
            elif not self._turn_visible:
                self._emit("error", text=f"{self.provider} finished without a reply{detail}")

    def _drain_images(self) -> list[str]:
        with _ctx_lock(self):
            imgs = list(self._pending_tool_images)
            self._pending_tool_images.clear()
            return imgs

    def _run_api(self, text: str, images: list[dict[str, str]] | None = None) -> None:
        policy = _mod("normet.agent.llm").ContextPolicy(keep=4, pinned=("inspect_data", "read_result", "full_diagnosis"), reset_on_tools=("train", "normalise", "decompose"))
        saved = str((_S.load_settings().get("address") or {}).get(self.provider) or "")
        model = model_for(self.provider, self.model, self._base_url or saved, self._api_key or find_key(self.provider) or "", self.effort)
        self._messages.append({"role": "user", "content": text, **({"images": list(images)} if images else {})})
        if (called := getattr(self, "_called", None)) is None:
            called = self._called = set()
        ui_lang, turn_tool_outputs, last_reply = str(self.ctx.get("ui_lang") or "en"), [], [""]

        def _on_reply(_r: Any, clean: str, reasoning: str, s_txt: bool, s_r: bool) -> None:
            if reasoning.strip() and not s_r:
                self._emit("reasoning", text=reasoning.strip())
            if clean:
                if not s_txt:
                    self._emit("text", text=clean)
                last_reply[0] = clean

        def _build_nudge(left: list[str]) -> str:
            with self._lock:
                snap = dict(self.ctx)
            return nudge_text(left, state_text(snap, tools=self._given_tools), getattr(self, "_talk", None), ui_lang)

        _loop.run_agentic_turn(
            _loop.AgenticLoopConfig(
                model=model, system_prompt=lambda: self.system, messages=self._messages, prepare_payload=policy.prepare,
                get_tools=lambda: build_tools(self._engine(), self.ctx, self._publish, self, state_gated=True),
                is_cancelled=self._cancelled, mend_messages=lambda note: self._mend_messages(note) if note else None,
                check_arguments=check_arguments, not_offered=_not_offered_msg, pop_images=self._drain_images,
                called=called, auto=self.auto, chain_left=lambda: chain_left(self.ctx, getattr(self, "_called", set())), build_nudge=_build_nudge,
                build_empty_retry_prompt=lambda why: f"[Your reply was empty (finish reason: {why or 'unknown'}). Full automatic: go on with the analysis, a step at a time. {reply_language_text(getattr(self, '_talk', None), ui_lang)}]",
                sleep_cancellable=self._sleep_cancellable, wait_tool_names=frozenset({"job_status"}), read_only_tools=_ST.READ_ONLY_TOOLS,
                max_parallel_tools=4, max_rounds=MAX_ROUNDS, free_waits=0, retry_wait=AUTO_RETRY_WAIT, strip_next_from_messages=True,
                cancel_tool_text="(cancelled by the analyst)", reraise_on_exception=True, mutate_call_arguments=False, reset_round_on_retry=True,
                retry_note_template="Model call failed ({exc_type}); retrying ({failures} of {max_retries})…",
                empty_retry_note_template="Empty reply (finish_reason={reason}); retrying ({failures} of {max_retries})…",
                nudge_note_template="Full automatic: continuing — {left} left.", max_rounds_error_template="Stopped after {max_rounds} tool-call rounds without a final answer.",
            ),
            _loop.LoopCallbacks(
                on_text_delta=lambda ch: self._emit("text", text=ch), on_reasoning_delta=lambda ch: self._emit("reasoning_delta", text=ch),
                on_reply=_on_reply, on_usage=self._emit_usage, on_call=lambda c, a: (self._drain_images(), self._emit("step", id=c.id, name=c.name, args=_format_args(a))),
                on_tool_result=lambda c, txt, err: (None if err else turn_tool_outputs.append(str(txt or "")), self._emit("tool_result", id=c.id, name=c.name, text=txt[:4000], error=err)),
                on_note=lambda txt: self._emit("note", text=txt), on_error=lambda txt: self._emit("error", text=txt),
                on_done=lambda sug: (self._emit_claim_audit(last_reply[0], turn_tool_outputs), self._emit("suggestion", text=sug) if sug else None),
                on_empty_reply_fatal=lambda why, r: (self._mend_messages("(empty reply)"), None if self._turn_visible else self._emit("error", text=_empty_reply_msg(why, r))),
            ),
        )

    def _cancel_pending_job(self) -> None:
        with self._lock:
            pending = self.ctx.pop("pending", None)
        if pending:
            with contextlib.suppress(Exception):
                tools = self._engine()
                if (store := getattr(tools, "store", None)) is not None and hasattr(store, "cancel"):
                    store.cancel(str(pending))
                elif hasattr(tools, "cancel_job"):
                    tools.cancel_job(str(pending))

    def cancel(self) -> dict[str, Any]:
        """Stop an in-flight turn (CLI process, API stream, and pending engine job)."""
        with self._lock:
            self._cancel_requested, ui_lang = True, str(self.ctx.get("ui_lang") or "en")
        self._cancel_pending_job()
        proc = getattr(self._chat, "proc", None) if self._chat is not None else None
        if proc is not None and getattr(proc, "poll", None) and proc.poll() is None:
            _terminate_proc(proc)
        with self._lock:
            self._append_event_locked({"type": "text", "text": "\n（分析师已中止）" if ui_lang == "zh" else "\n(stopped by the analyst)"})
        self._notify_push(force=True)
        return {"cancelled": True}

    def close(self) -> None:
        self._cancel_requested = True
        self._cancel_pending_job()
        try:
            if self._chat is not None:
                try:
                    self._chat.close()
                finally:
                    with contextlib.suppress(Exception):
                        if callable(after := getattr(self._chat, "after", None)):
                            after()
        finally:
            if self._server is not None:
                self._server.close()
