"""A headless conversational assistant for normet's native macOS bridge.

Ported from cume's ``native-mac/bridge/cume_assistant.py`` (Apache-2.0, cume
2026-12-05), adapted to normet's engine: de-weathering -- a model of a pollutant
trained on meteorology and time, then normalised, decomposed and tested -- rather
than PMF source apportionment. The five layers it keeps are cume's: settings and
provider/model discovery, a toolset over the *unchanged* engine, a ``Session``
with a turn thread and an event buffer the app drains by polling, Full automatic's
chain nudges and retries, and the ``<!-- next: ... -->`` suggestion.

The assistant drives either a command-line agent signed in to the analyst's own
subscription -- Claude Code, Codex, Antigravity's ``agy`` or GitHub Copilot's CLI
-- or a model reached by API key / local server (``normet.agent.llm``). Both are
given normet's engine tools: the read-only readings already offered by the
bridge's ``ask``/``ask_stream``, the steps' own jobs (``train``, ``normalise``,
``decompose``), and the cards (``propose_setup``, ``propose_save``,
``propose_open``). No science is implemented here: every number the model quotes
comes out of a tool call of the engine.

The subscription-CLI drivers live in ``normet.gui.assistant_cli`` as ``QObject``
subclasses emitting Qt signals; that module imports only ``PySide6.QtCore``, so it
loads with no display. Each driver's ``text``/``step``/``turn_done``/``failed``
signals are connected with ``Qt.DirectConnection`` (the slot runs synchronously in
the emitting thread, needing no event loop), and each message's subprocess is read
on the turn's own thread instead of the module's ``QThread``.

The reply of ``assistant_poll`` is ``{"events": [...], "active": bool}``; an
event is one of

    {"type": "text",  "text": str}          the answer, as it arrives
    {"type": "step",  "id"?, "name", "args"?}
                                             a tool the agent called
    {"type": "tool_result", "id"?, "name", "text", "error"}
                                             what the tool answered
    {"type": "note",  "text": str}          a quiet session note (continuation, retry)
    {"type": "usage", "input": int, "output": int}
    {"type": "suggestion", "text": str}     from the trailing <!-- next: ... -->
    {"type": "results", "results": str, "kind": "run"|"normalise"|"decompose",
     "bundle"?, "data"?, "normalised"?, "run"?}  a step the tools ran
    {"type": "proposal", "factors": int, "target": str, "predictors": [str],
     "confidence": str, "reasons": str, "change_if": str, "bend"?, "bend_summary"?,
     "carried_out": bool}                   a recommended set-up; its card's Apply
                                             ticks it in the panel and trains
    {"type": "open", "path": str, "reasons": str, "carried_out": bool}
    {"type": "save", "items": [...], "reasons": str, "results": str,
     "carried_out"?: bool, "auto_folder"?: str}
    {"type": "error", "text": str}          a failure, in words
    {"type": "done"}                        the turn is over

The ``context`` sent with ``assistant_start`` / ``assistant_send`` /
``assistant_context`` is the app's own, taken as sent: ``{"table": {name, path,
rows, columns}, "target", "predictors", "backend", "ui_lang", "data"?,
"run"?, "results"?}`` -- ``data`` is the table's file, ``run`` the active run
archive, ``results`` the normalised table on screen. A key a message leaves out
clears what it named before, as the app's "nothing open" does.

``auto`` and ``arbiter`` (with ``assistant_start``, or later through
``assistant_set_mode``) are the Qt window's Full automatic and its Arbiter:
Auto replaces the "stop and let the analyst answer" paragraph of the brief with
one that carries the chain out, and nudges a model that pauses before the chain
is done; Arbiter has a set-up card show a ``bend`` the *context* supplies -- there
is no factor scan in normet, so none is ever invented.

Settings live in ``~/.normet/assistant.json`` (``NORMET_HOME`` moves the folder
for tests) and keys in the macOS Keychain under service ``"normet"``, account =
provider id -- the Qt assistant's own convention; ``NORMET_NO_KEYCHAIN=1`` skips
it. The settings file is this window's own; the Keychain service is shared with
the Qt window's assistant, which keeps its preferences in ``QSettings``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

try:  # the bundled bridge may run without Qt; the signal slots are plain callables
    from PySide6.QtCore import Qt
except ImportError:  # pragma: no cover - a Qt-less bridge still answers API models
    Qt = None

from normet.core.i18n import written_language
from normet.gui import assistant_cli as C

# -- the assistant's brief ---------------------------------------------------------------
SYSTEM = """\
You are an assistant to an analyst using normet, which removes the effect of weather
from air-quality time series (meteorological normalisation, or de-weathering): a
machine-learning model of the pollutant is trained on meteorology and time, then the
meteorology is resampled so that what remains is the change weather does not explain.
You work beside normet's window, with the table the analyst has open; your tools read
what the window holds and run its steps as its buttons do.

Work in the window's order, as the analyst asks: look at the data (inspect_data, with
the target), agree the target and predictors (propose_setup), train (train), normalise
(normalise), decompose (decompose), and test a series for a trend (trend).

Which tool does what:
- inspect_data reads the table on screen: its size and span, the time step and gaps,
  each column's role, missing values and range, and its correlation with the target.
- propose_setup(target, predictors, reasons, confidence) puts the set-up to the analyst
  as a card whose Apply ticks it in the panel and starts training.
- train, normalise and decompose run the window's steps as jobs of normet's engine and
  return the reading once the step has ended; each can take minutes. train fits the
  model from the set-up on screen; normalise applies a trained run's model (the active
  archive, or the one train just wrote); decompose splits the series by time scale
  (method 'emission') or the weather's part by variable (method 'meteorology').
- jobs lists this session's jobs and job_status(job_id) says where one is: a step still
  running when its tool returned is read with job_status once it has ended.
- read_result reads a result file as its kind says (normalised, decomposition, cv, ...);
  trend tests one column of a result table; list_examples names the bundled tables.
- propose_save(items, reasons) offers to write the report, the result tables, the script
  and the session into a folder the analyst picks. propose_open(path, reasons) offers to
  open a saved session, a run archive or a table on screen.

Where you help most is what to model and how to read the result. RECOMMEND, with your
reasons and how sure you are; the analyst decides.
_ASKED
- Train, normalise or decompose only when the analyst has asked or agreed: each takes
  time (training can take minutes), so say what you start before starting it.
- Judge a model on the 'testing' rows (R2, RMSE, FAC2) and say plainly where it is weak.
- Describe the normalised series by the means the reading gives; do not claim a trend or
  a cause the numbers do not show.
Quote normet's numbers as the tools give them; do not compute or invent others.
Each message starts with the window as it stands ([Window now: ...]).
Answer in the language the analyst writes in. The panel shows Markdown; keep it short.
End every reply with one line of its own, <!-- next: ... -->, holding the message the
analyst is most likely to send next: in their language, as they would type it, following
from what you just said -- an offer you made, its acceptance; a question you asked, its
likely answer. The panel puts it in their box as a suggestion, not in your reply.
"""

#: The one paragraph of SYSTEM that Full automatic replaces: waiting for a click that
#: never comes left the chain unfinished (the Qt window replaces the same paragraph).
_ASKED = """\
- Put a target and predictors to the analyst with propose_setup: a card whose Apply
  ticks them in the panel and starts training. Predictors are meteorological columns
  (wind, temperature, humidity, pressure, boundary layer height, radiation, cloud,
  rain); normet adds the time features itself. Say what you left out and why. After
  proposing, stop and let the analyst answer: their Apply trains the model, and their
  next message says so -- do not train it again.
"""

#: The paragraph Full automatic puts in its place: every card is applied at once and
#: the chain runs to its end without a click.
_AUTO = """\
- Put a target and predictors to the analyst with propose_setup: a card whose Apply
  ticks them in the panel and starts training. Predictors are meteorological columns
  (wind, temperature, humidity, pressure, boundary layer height, radiation, cloud,
  rain); normet adds the time features itself. Say what you left out and why. Full
  automatic is on: the set-up is applied the moment you propose it, and no one is
  asked.
- Work the chain to its end without waiting for a click: look at the data, propose the
  set-up, train, normalise and decompose, reading each result as it comes (a step
  returns its reading once it has ended). Say what ran and where it stands.
"""

# The brief is one text with one paragraph to swap: a plain string cannot interpolate
# the constant defined below it, so SYSTEM carries the token ``_ASKED`` and it is
# expanded here (``Session.system`` swaps it for ``_AUTO`` when Full automatic is on).
SYSTEM = SYSTEM.replace("_ASKED", _ASKED)

# -- workflow guidance, window state & full-automatic chain ------------------------------
#: Told to a model whose tool call arguments were cut off / invalid JSON (Qt panel).
UNPARSED = (
    "Your call's arguments were not valid JSON -- most likely cut off at your output "
    "limit. Call the tool again with shorter text."
)

#: Full automatic continuation bounds, cume's Session's. The retry wait is cume's 4 s
#: (the Qt panel waits 20 s between its own retries; the native session retries at
#: once, and a provider's own backoff is already behind it).
AUTO_STALLS = 2
AUTO_NUDGES = 8
AUTO_RETRIES = 2
AUTO_RETRY_WAIT = 4.0

#: Rounds of tool calls one message may take before the model is stopped.
MAX_ROUNDS = 30

#: Seconds a step's tool waits for its job before saying it is still running; the
#: model reads it on with job_status. Training can take minutes.
TOOL_WAIT = 600.0
#: How often a waiting tool looks at its job.
JOB_POLL = 0.5

#: The workflow chain Full automatic checks when the model pauses early (the window's
#: order: the data, the set-up, the model, the normalisation, the decomposition).
CHAIN = ("data", "setup", "train", "normalise", "decompose")
CHAIN_TEXT = {
    "wait": "the step under way: job_status",
    "data": "the data looked at: inspect_data, with the target",
    "setup": "the target and predictors: propose_setup (applied at once)",
    "train": "the model: train, and say how well it fits the testing rows",
    "normalise": "the normalisation: normalise",
    "decompose": "the decomposition: decompose",
}

#: What a tool that ends a step points at next (the window's reading order).
NEXT_TEXT = {
    "inspect_data": "propose_setup -- the target and the meteorological predictors, with "
    "your reasons (what you left out and why)",
    "train": "normalise",
    "normalise": "decompose",
    "decompose": "propose_save([...])",
}

REPLY_IN = {"en": "English", "zh": "Simplified Chinese (简体中文)"}

#: The save card's items, and what each is (the Qt window's own words; copied here
#: because ``normet.gui.assistant`` imports QtWidgets).
SAVE_ITEMS = ("report", "results", "script", "session")
SAVE_TEXT = {
    "report": "an HTML report of the run or the result tables",
    "results": "each result table as CSV",
    "script": "the app's commands as a Python script that repeats the session",
    "session": "the table and the run as a .normet bundle (the Qt window's File -> Load Results opens it)",
}

# One report at a time: matplotlib's parser is not thread-safe, and the bridge answers
# other requests while a save writes.
_REPORT_LOCK = threading.Lock()


def _next(key: str) -> str:
    return "\nThen: " + NEXT_TEXT[key] + "." if key in NEXT_TEXT else ""


# -- settings helpers; the Keychain convention matches the Qt window's --------------------
KEYCHAIN_SERVICE = "normet"
SETTINGS_NAME = "assistant.json"
_PROVIDER_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_NEXT_RE = re.compile(r"\s*<!--\s*next:\s*(.*?)\s*-->\s*", re.S | re.I)
#: Keys typed in this session and not yet in the Keychain (or with none available).
_session_keys: dict[str, str] = {}


def split_next(text: str) -> tuple[str, str | None]:
    """Separate a reply from its trailing ``<!-- next: ... -->`` suggestion."""
    found = list(_NEXT_RE.finditer(text or ""))
    if not found:
        return text or "", None
    said = " ".join(found[-1].group(1).split()) or None
    return _NEXT_RE.sub("\n", text or "").strip(), said


def _visible_part(text: str) -> str:
    """The reply as it should stream: complete `next` comments removed, and an unclosed
    trailing one held back so the analyst never sees the machinery."""
    out = _NEXT_RE.sub("\n", text or "")
    at = out.find("<!--")
    return out[:at] if at >= 0 else out


def _format_args(args: Any) -> str:
    """Compact ``k=v`` preview of tool arguments for the transcript's tool step row."""
    if not isinstance(args, dict) or not args:
        return ""
    parts: list[str] = []
    for key, value in args.items():
        if value is None or value == "" or value == [] or value == {}:
            continue
        rep = repr(value)
        if len(rep) > 48:
            rep = rep[:45] + "…"
        parts.append(f"{key}={rep}")
    joined = ", ".join(parts)
    return (joined[:117] + "…") if len(joined) > 120 else joined


def config_dir() -> str:
    """``~/.normet``, where the Qt window keeps its settings and sessions.

    ``NORMET_HOME`` moves it for a test or a second profile; the Qt window itself
    follows ``$HOME``, so the two share one folder on the analyst's Mac.
    """
    folder = os.environ.get("NORMET_HOME") or os.path.join(os.path.expanduser("~"), ".normet")
    return os.path.abspath(os.path.expanduser(folder))


def settings_path() -> str:
    return os.path.join(config_dir(), SETTINGS_NAME)


def _is_test_home() -> bool:
    return os.environ.get("NORMET_NO_KEYCHAIN") == "1"


def _keychain_get(provider: str) -> str | None:
    if sys.platform != "darwin" or _is_test_home():
        return None
    try:
        out = subprocess.run(
            ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-a", provider, "-w"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return (out.stdout.strip() or None) if out.returncode == 0 else None


def keychain_store(provider: str, key: str) -> bool:
    """The key kept in the macOS Keychain; False where it could not be written.

    The secret goes over stdin as hex (``security -i``, ``-X``) so it never appears
    in process arguments, which any local process reads with ``ps``.
    """
    if sys.platform != "darwin" or _is_test_home():
        return False
    if not provider or any(c.isspace() or c in "\"'\\" or ord(c) < 32 for c in provider):
        return False
    command = (
        f"add-generic-password -U -s {KEYCHAIN_SERVICE} -a {provider} "
        f"-X {key.encode('utf-8').hex()}\n"
    )
    try:
        out = subprocess.run(
            ["security", "-i"], input=command, text=True, capture_output=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0


def _zshrc_key(env: str, path: str = os.path.join("~", ".zshrc")) -> str | None:
    """The value of the last ``export ENV=...`` line of ~/.zshrc, as a shell leaves it."""
    try:
        with open(os.path.expanduser(path), encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return None
    value = None
    for line in lines:
        match = re.match(rf"\s*export\s+{re.escape(env)}=(\S+)\s*(#.*)?$", line)
        if match:
            value = match.group(1).strip().strip("'\"")
    return value or None


def load_settings() -> dict[str, Any]:
    try:
        with open(settings_path(), encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(data: dict[str, Any]) -> None:
    """Write the settings whole, through a temporary file of their own."""
    path = settings_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".part"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except OSError:
        pass


def _key_variable(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "_", name).upper() + "_API_KEY"


def _servers() -> dict[str, dict[str, Any]]:
    """The custom OpenAI-compatible servers kept in the settings file, by name."""
    out: dict[str, dict[str, Any]] = {}
    for name, entry in (load_settings().get("servers") or {}).items():
        if isinstance(entry, dict) and str(entry.get("address") or "").strip():
            out[str(name)] = {
                "address": str(entry["address"]).strip().rstrip("/"),
                "key": bool(entry.get("key")),
            }
    return out


def load_servers() -> None:
    """Name the servers of earlier sessions to the model loop (a bad entry is skipped).

    Idempotent: a name already registered is written again with the same address.
    """
    from normet.agent import llm

    for name, entry in _servers().items():
        try:
            llm.register_provider(
                name, entry["address"], key_env=_key_variable(name) if entry["key"] else None
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            continue


def find_key(provider: str) -> str | None:
    """Resolve a provider's key without exposing it: session -> Keychain -> ~/.zshrc -> env.

    A custom server carries no environment variable of its own; its key was typed for
    that name and lives in the Keychain (or this session where the Keychain refused it).
    """
    if not provider:
        return None
    from normet.agent import llm

    load_servers()
    spec = llm.provider_spec(provider)
    env = spec[2] if spec else None
    return (
        _session_keys.get(provider)
        or _keychain_get(provider)
        or (_zshrc_key(env) if env else None)
        or (os.environ.get(env) if env else None)
    )


def _shipped(folder: str) -> bool:
    """A folder inside the application or the package -- where the shipped examples are:
    a file written there is lost to the analyst inside the app, and breaks a signed
    app's seal."""
    import normet

    real = os.path.realpath(folder) + os.sep
    roots = [os.path.dirname(os.path.abspath(normet.__file__)), getattr(sys, "_MEIPASS", None)]
    return ".app" + os.sep + "Contents" + os.sep in real or any(
        root and real.startswith(os.path.realpath(root) + os.sep) for root in roots
    )


def documents_folder() -> str:
    """Documents/normet/normet-auto: full automatic's folder where the data's own cannot
    take it (the Qt window's own)."""
    return os.path.join(os.path.expanduser("~"), "Documents", "normet", "normet-auto")


def auto_folder(ctx: dict[str, Any] | None = None) -> str:
    """Where a save card's files go under full automatic: the folder chosen in Auto's
    setting; else beside the data, its folder's normet-auto/, where that is the
    analyst's own and can be written; else Documents/normet/normet-auto."""
    chosen = str(load_settings().get("save_folder") or "").strip()
    if chosen and os.path.isdir(os.path.expanduser(chosen)):
        return os.path.abspath(os.path.expanduser(chosen))
    data = _table_path(ctx or {})
    folder = os.path.dirname(os.path.abspath(data)) if data else ""
    if folder and os.path.isdir(folder) and os.access(folder, os.W_OK) and not _shipped(folder):
        return os.path.join(folder, "normet-auto")
    return documents_folder()


def get_settings() -> dict[str, Any]:
    """The persisted preferences, prompt history, servers and key status."""
    from normet.agent import llm

    load_servers()
    saved = load_settings()
    has_key: dict[str, bool] = {}
    try:
        for provider in llm.known_providers():
            has_key[provider] = bool(find_key(provider))
    except Exception:  # noqa: BLE001 - a provider that cannot be asked has no key
        pass
    for name in _servers():
        has_key[name] = bool(find_key(name))
    raw_zoom = saved.get("text_zoom", 0.0)
    zoom = float(raw_zoom) if isinstance(raw_zoom, (int, float)) else 0.0
    typed = [t for t in (saved.get("typed") or []) if isinstance(t, str)][-50:]
    addresses = {
        str(k): str(v)
        for k, v in (saved.get("address") or {}).items()
        if isinstance(v, str) and v.strip()
    }
    return {
        "model_spec": str(saved.get("model") or ""),
        "effort": str(saved.get("effort") or "medium"),
        "effort_api": str(saved.get("effort_api") or "auto"),
        "typed": typed,
        "address": addresses,
        "servers": {
            name: {"address": entry["address"], "key": entry["key"]}
            for name, entry in _servers().items()
        },
        "text_zoom": max(-4.0, min(8.0, zoom)),
        "save_folder": str(saved.get("save_folder") or ""),
        "auto": bool(saved.get("auto")),
        "has_key": has_key,
    }


def update_settings(params: dict[str, Any]) -> dict[str, Any]:
    """Update preferences, history, a key or a custom server; the settings after it."""
    from normet.agent import llm

    saved = dict(load_settings())
    if "model_spec" in params:
        spec = str(params.get("model_spec") or "").strip()
        if spec:
            saved["model"] = spec
    if "effort" in params and str(params.get("effort") or "").strip():
        saved["effort"] = str(params["effort"]).strip()
    if "effort_api" in params and str(params.get("effort_api") or "").strip():
        saved["effort_api"] = str(params["effort_api"]).strip()
    if "typed_append" in params:
        message = str(params.get("typed_append") or "").strip()
        if message:
            typed = [t for t in (saved.get("typed") or []) if isinstance(t, str)]
            if not typed or typed[-1] != message:
                typed.append(message)
            saved["typed"] = typed[-50:]
    if "text_zoom" in params and isinstance(params.get("text_zoom"), (int, float)):
        saved["text_zoom"] = max(-4.0, min(8.0, float(params["text_zoom"])))
    if "save_folder" in params:
        saved["save_folder"] = str(params.get("save_folder") or "").strip()
    if "auto" in params:
        saved["auto"] = bool(params.get("auto"))
    if params.get("drop_server"):
        dropped = str(params["drop_server"]).strip()
        servers = dict(saved.get("servers") or {})
        servers.pop(dropped, None)
        saved["servers"] = servers
        llm.forget_provider(dropped)
        _session_keys.pop(dropped, None)
    if params.get("server_name"):
        name = str(params["server_name"]).strip()
        address = str(params.get("server_address") or "").strip().rstrip("/")
        if not _PROVIDER_NAME_RE.match(name):
            raise ValueError(f"invalid server name {name!r}: use letters, digits, _, . or -")
        if not address:
            raise ValueError(f"give an address for server {name!r}")
        key = str(params.get("api_key") or "").strip()
        needs_key = bool(params.get("server_needs_key")) or bool(key)
        servers = dict(saved.get("servers") or {})
        servers[name] = {"address": address, "key": needs_key}
        saved["servers"] = servers
        llm.register_provider(name, address, key_env=_key_variable(name) if needs_key else None)
        if key and not keychain_store(name, key):
            _session_keys[name] = key
    provider = str(params.get("provider") or "").strip()
    if provider:
        if "base_url" in params:
            addresses = dict(saved.get("address") or {})
            address = str(params.get("base_url") or "").strip().rstrip("/")
            if address:
                addresses[provider] = address
            else:
                addresses.pop(provider, None)
            saved["address"] = addresses
        if "api_key" in params:
            key = str(params.get("api_key") or "").strip()
            if key and not keychain_store(provider, key):
                _session_keys[provider] = key
    save_settings(saved)
    return get_settings()


def model_for(
    provider: str,
    model: str,
    base_url: str = "",
    api_key: str = "",
    effort: str = "",
) -> Any:
    """The API model a session talks to: a custom server at the address the panel kept,
    anything else by its own provider."""
    from normet.agent import llm

    load_servers()
    eff = None if effort in ("", "auto") else effort
    name = str(model or "")
    if name.startswith(provider + ":"):
        name = name[len(provider) + 1 :]
    servers = _servers()
    if provider in servers:
        entry = servers[provider]
        try:
            llm.register_provider(
                provider,
                entry["address"],
                key_env=_key_variable(provider) if entry["key"] else None,
            )
        except ValueError:  # already named by another address this session
            pass
        built = llm.Model(
            f"{provider}:{name}",
            base_url=base_url or entry["address"],
            api_key=api_key or find_key(provider) or None,
            effort=eff,
        )
    else:
        saved = str((load_settings().get("address") or {}).get(provider) or "")
        built = llm.Model(
            f"{provider}:{name}" if name else provider,
            base_url=base_url or saved or None,
            api_key=api_key or find_key(provider) or None,
            effort=eff,
        )
    llm.ca_bundle()  # certificates for the provider's HTTPS where the system has none
    return built


# -- the window as the tools read it ------------------------------------------------------
def _table_path(ctx: dict[str, Any]) -> str:
    """The file of the table on screen: the app's summary of it, else its data path."""
    table = ctx.get("table") if isinstance(ctx.get("table"), dict) else {}
    path = str(table.get("path") or "").strip()
    return path or str(ctx.get("data") or "").strip()


def _run_path(ctx: dict[str, Any]) -> str:
    run = ctx.get("run")
    if isinstance(run, dict):
        run = run.get("path")
    return str(run or "").strip()


def _results_path(ctx: dict[str, Any]) -> str:
    return str(ctx.get("results") or "").strip()


def _predictors(ctx: dict[str, Any]) -> list[str]:
    return [str(c).strip() for c in (ctx.get("predictors") or []) if str(c).strip()]


def state_parts(ctx: dict[str, Any]) -> list[str]:
    """Concise summary of what the window holds, for the model's state line."""
    table = ctx.get("table") if isinstance(ctx.get("table"), dict) else {}
    path = _table_path(ctx)
    parts: list[str] = []
    if path:
        name = str(table.get("name") or os.path.basename(path) or "table")
        said = f"table {name!r}"
        try:
            rows = int(table.get("rows") or 0)
        except (TypeError, ValueError):
            rows = 0
        if rows:
            said += f" ({rows:,} rows)"
        columns = table.get("columns")
        if isinstance(columns, list) and columns:
            said += f", {len(columns)} columns"
        parts.append(said + f" at {path}")
    else:
        parts.append("no table open")
    target = str(ctx.get("target") or "").strip()
    if target:
        said = f"target {target!r}"
        predictors = _predictors(ctx)
        if predictors:
            said += f", predictors {', '.join(predictors)}"
        parts.append(said)
    backend = str(ctx.get("backend") or "").strip()
    if backend:
        parts.append(f"backend {backend}")
    run = _run_path(ctx)
    if run:
        parts.append(f"run archive {os.path.basename(run)} at {run}")
    results = _results_path(ctx)
    if results:
        parts.append(f"normalised table {os.path.basename(results)} at {results}")
    if ctx.get("busy"):
        parts.append("a step is still running")
    return parts


def state_text(ctx: dict[str, Any]) -> str:
    return "[Window now: " + "; ".join(state_parts(ctx)) + ".]"


def state_brief(parts: list[str]) -> str:
    """The state line for a message when nothing changed since the last one: the model
    that has seen the whole summary need not be sent it again every turn."""
    first = parts[0] if parts else "no table open"
    rest = parts[1] if len(parts) > 1 else ""
    said = "; ".join(x for x in (first, rest) if x)
    return f"[Window now: as before -- {said}; unchanged since the last message.]"


def reply_language_text(talk: str | None = None, ui_lang: str = "en") -> str:
    """Tell an automated nudge which language to reply in."""
    if talk in REPLY_IN:
        return (
            f"Reply in {REPLY_IN[talk]}, the language the analyst writes to you in: "
            "no one typed this, the window asks it."
        )
    code = ui_lang if ui_lang in REPLY_IN else "en"
    return (
        f"Reply in {REPLY_IN[code]}, the window's language: "
        "no one typed this, the window asks it."
    )


def chain_left(ctx: dict[str, Any], called: set) -> list[str]:
    """Steps of Full automatic's chain not yet done.

    ``called`` is every tool that answered without error this session; the window's
    own state -- a run archive, a normalised table -- counts a step done where it
    already shows its outcome, so a model that starts from an analysis the analyst
    made is not asked to redo it. ``[]`` where no table or run is open: there is
    nothing to start from.
    """
    if not _table_path(ctx) and not _run_path(ctx):
        return []
    done = {
        "data": "inspect_data" in called,
        "setup": "propose_setup" in called,
        "train": bool(_run_path(ctx)) or "train" in called,
        "normalise": bool(_results_path(ctx)) or "normalise" in called,
        "decompose": "decompose" in called,
    }
    left = [step for step in CHAIN if not done[step]]
    if ctx.get("busy"):
        left.insert(0, "wait")
    return left


def nudge_text(left: list[str], state: str, talk: str | None = None, ui_lang: str = "en") -> str:
    """Message nudging a model that paused before Full automatic's chain finished."""
    steps = [("the step under way: job_status" if s == "wait" else CHAIN_TEXT[s]) for s in left]
    return (
        "[Full automatic: the analysis is not finished, and no one will answer -- go "
        "on. Still to do, in order: " + "; ".join(steps) + ". " + state + " Carry on "
        "with the first. Where a step cannot be done, say why in a line and go to the "
        "next; end once every step is done or cannot be. "
        + reply_language_text(talk, ui_lang) + "]"
    )


def _bend_reading(session: Any, ctx: dict[str, Any]) -> dict[str, Any] | None:
    """The alternate count the window's own reading supplies, where the Arbiter is on.

    normet has no factor scan: only a ``bend`` (or ``count_bend``) in the context is
    shown -- a count the app read elsewhere -- and none is ever invented.
    """
    if not bool(getattr(session, "arbiter", False)):
        return None
    raw = ctx.get("bend", ctx.get("count_bend"))
    summary = ""
    if isinstance(raw, dict):
        summary = str(raw.get("summary") or "")
        raw = raw.get("value") or raw.get("k") or raw.get("factors")
    try:
        count = int(raw)
    except (TypeError, ValueError):
        return None
    return {"n": count, "summary": summary}


def _columns(ctx: dict[str, Any], session: Any = None) -> list[str]:
    """The table's columns: the app's summary where it sent one, else read from its file.

    Read once per (path, mtime) so a proposal checks names without reading a large
    table again on every round of a turn.
    """
    table = ctx.get("table") if isinstance(ctx.get("table"), dict) else {}
    sent = table.get("columns")
    if isinstance(sent, list) and sent:
        return [str(c) for c in sent]
    path = _table_path(ctx)
    if not path:
        raise ValueError("no table is open: open one in the window, or name the file")
    try:
        stamp = os.path.getmtime(path)
    except OSError:
        stamp = 0.0
    cache = getattr(session, "_columns_cache", None) if session is not None else None
    if cache and cache[0] == path and cache[1] == stamp:
        return list(cache[2])
    from normet.io.tables import read_table

    frame = read_table(path)
    columns = [str(c) for c in frame.columns]
    if session is not None:
        session._columns_cache = (path, stamp, columns)
    return columns


# -- saving what the window holds ----------------------------------------------------------
def _read_table(path: str) -> Any:
    from normet.io.tables import read_table

    return read_table(path)


def _table_or_none(path: str) -> Any:
    path = str(path or "").strip()
    if not path or not os.path.isfile(path):
        return None
    return _read_table(path)


def _load_run(path: str) -> Any:
    from normet import load_run

    return load_run(str(path))


def _result_frames(results_path: str) -> list[tuple[str, Any]]:
    """The result tables a path names: a run archive's normalised result, a result
    CSV, or the CSVs of a job folder."""
    import pandas as pd

    path = str(results_path or "").strip()
    if not path:
        return []
    if os.path.isdir(path):
        tables: list[tuple[str, Any]] = []
        for name in sorted(os.listdir(path)):
            full = os.path.join(path, name)
            if os.path.isfile(full) and name.lower().endswith(".csv"):
                tables.append((os.path.splitext(name)[0], _read_table(full)))
        return tables
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no result {path}")
    if path.endswith(".joblib"):
        result = _load_run(path).result
        return [("normalise", result)] if isinstance(result, pd.DataFrame) else []
    return [(os.path.splitext(os.path.basename(path))[0] or "result", _read_table(path))]


def _write_report(
    source: str, kind: str, frame: Any, out: str, data_path: str, lang: str
) -> None:
    from normet import generate_html_report, make_run

    if str(source or "").endswith(".joblib"):
        run = _load_run(source)
        if not hasattr(run.result, "columns"):
            run = make_run(frame, kind=kind, config={}, df=_table_or_none(data_path))
    else:
        run = make_run(frame, kind=kind, config={}, df=_table_or_none(data_path))
    with _REPORT_LOCK:
        generate_html_report(run, out, lang=lang)


def _native_jobs() -> list[dict[str, Any]]:
    """The app's job records on disk (a fallback for a caller that does not pass them)."""
    home = os.environ.get("NORMET_JOBS") or os.path.join(
        os.path.expanduser("~"), ".normet", "native-jobs"
    )
    records: list[dict[str, Any]] = []
    try:
        names = sorted(os.listdir(home), reverse=True)
    except OSError:
        return records
    for name in names:
        try:
            with open(os.path.join(home, name, "job.json"), encoding="utf-8") as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict):
            records.append({**meta, "folder": os.path.join(home, name)})
    return records


def _command_entries(jobs: list[dict[str, Any]] | None) -> list[Any]:
    """The app's jobs as command-log entries: each finished job's own argv, run again."""
    from normet.gui.commandlog import Entry, literal

    entries: list[Any] = []
    for meta in jobs or []:
        argv = meta.get("argv") if isinstance(meta, dict) else None
        if not isinstance(argv, list) or not argv:
            continue
        label = str(meta.get("label") or argv[0] or "job")
        folder = str(meta.get("folder") or "")
        state = str(meta.get("state") or "")
        code = f"subprocess.run({literal(['normet', *[str(a) for a in argv]])}"
        if folder:
            code += f", cwd={literal(folder)}"
        code += ", check=True)"
        notes = [f"job {meta.get('id', '')}" + (f" ({state})" if state else "")]
        entries.append(
            Entry(
                f"normet {label}",
                code,
                notes=tuple(n for n in notes if n.strip()),
                imports=("import subprocess",),
            )
        )
    return entries


def _script_text(jobs: list[dict[str, Any]] | None) -> str:
    entries = _command_entries(jobs)
    if not entries:
        return ""
    from normet.gui.commandlog import CommandLog

    return CommandLog(entries).script(title="A normet session, from the app's job history")


def _session_bundle(
    frame: Any, data_path: str, results_path: str, jobs: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """A minimal ``.normet`` bundle the window's File -> Load Results reads back: the
    table as loaded, the run's model and prepared rows, and its normalised result."""
    import datetime

    from normet.gui._saved import VERSION

    run = None
    if str(results_path or "").endswith(".joblib"):
        try:
            run = _load_run(results_path)
        except Exception:  # noqa: BLE001 - a session without its model still opens
            run = None
    config = dict((getattr(run, "metadata", None) or {}).get("config") or {})
    if "covariates" in config and "features" not in config:
        config["features"] = config.pop("covariates")
    results: dict[str, Any] = {}
    import pandas as pd

    if run is not None and isinstance(run.result, pd.DataFrame):
        results["normalise"] = run.result
    return {
        "version": VERSION,
        "saved": datetime.datetime.now().isoformat(timespec="seconds"),
        "label": os.path.basename(data_path),
        "df_raw": frame,
        "config": config,
        "df_prep": getattr(run, "df_prep", None),
        "model": getattr(run, "model", None),
        "chronos": False,
        "trained_features": list(config.get("features") or []),
        "results": results,
        "multiscale": None,
        "commands": list(_command_entries(jobs)),
        "ran": {},
    }


def save_items(
    folder: str,
    items: list[str],
    data_path: str = "",
    results_path: str = "",
    *,
    jobs: list[dict[str, Any]] | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Write the save card's items into *folder*: the paths written and what was skipped.

    The four are the Qt window's own (``SAVE_ITEMS``). A part the data or the run does
    not hold -- a report before any step ran, a session with no table -- is *skipped*
    and named, never raised: the four are one call. A bad item name is skipped too.
    ``folder`` empty means full automatic's folder for the data.
    """
    folder = str(folder or "").strip()
    folder = (
        os.path.abspath(os.path.expanduser(folder))
        if folder
        else auto_folder({"data": data_path})
    )
    os.makedirs(folder, exist_ok=True)
    written: list[str] = []
    skipped: list[str] = []
    wanted = [str(i).strip().lower() for i in (items or [])]
    for item in dict.fromkeys(wanted):
        try:
            if item == "results":
                tables = _result_frames(results_path)
                if not tables:
                    skipped.append("results (no result table yet)")
                    continue
                for kind, frame in tables:
                    path = os.path.join(folder, f"normet_{kind}.csv")
                    frame.to_csv(path)
                    written.append(path)
            elif item == "report":
                tables = _result_frames(results_path)
                if not tables:
                    skipped.append("report (no result table yet)")
                    continue
                for kind, frame in tables:
                    path = os.path.join(folder, f"normet_{kind}_report.html")
                    _write_report(results_path, kind, frame, path, data_path, lang)
                    written.append(path)
            elif item == "script":
                text = _script_text(jobs if jobs is not None else _native_jobs())
                if not text:
                    skipped.append("script (nothing in the job history yet)")
                    continue
                path = os.path.join(folder, "normet_session.py")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(text)
                written.append(path)
            elif item == "session":
                frame = _table_or_none(data_path)
                if frame is None:
                    skipped.append("session (no table is open)")
                    continue
                bundle = _session_bundle(frame, data_path, results_path, jobs)
                path = os.path.join(folder, "normet_session.normet")
                import joblib

                joblib.dump(bundle, path, compress=3)
                written.append(path)
            else:
                skipped.append(f"{item} (not one of {', '.join(SAVE_ITEMS)})")
        except Exception as exc:  # noqa: BLE001 - a part this file does not hold
            skipped.append(f"{item} ({type(exc).__name__}: {exc})")
    return {"written": written, "skipped": skipped, "folder": folder}


# -- the toolset the model is given -------------------------------------------------------
class _Stopped(Exception):
    """The analyst stopped the turn while a tool waited on a job."""


def _wait(job_id: str, tools: Any, session: Any) -> dict[str, Any]:
    """The job's status once it has ended, or its last status after TOOL_WAIT."""
    deadline = time.monotonic() + TOOL_WAIT
    while True:
        job = tools.store.status(job_id)
        if str(job.get("state") or "") in ("done", "failed", "cancelled"):
            return job
        if session is not None and session._cancelled():
            raise _Stopped("stopped by the analyst")
        if time.monotonic() >= deadline:
            return job
        time.sleep(JOB_POLL)


def _ended_or_said(job: dict[str, Any], tools: Any) -> str | None:
    """None once the job ended well; otherwise why the tool cannot read it (or says it
    is still running)."""
    state = str(job.get("state") or "")
    job_id = str(job.get("id") or "")
    if state == "failed":
        tail = tools.store.text(job_id, "stderr.txt", tail=1500).strip()
        return f"job {job_id} failed ({tail or 'see its log'})"
    if state == "cancelled":
        return f"job {job_id} was cancelled"
    if state == "done":
        return None
    return (
        f"Job {job_id} is still {state or 'running'}; read it with job_status({job_id!r}) "
        "once it has ended, then go on."
    )


def build_tools(
    tools: Any,
    ctx: dict[str, Any],
    publish: Callable[[str, str, str | None, dict[str, Any]], None] | None = None,
    session: Any = None,
) -> list[Any]:
    """The tool list the model is given: the engine's readings, its steps' jobs, and
    the cards.

    The read-only readings are ``normet.agent.tools.Tools``' own, the same the
    bridge's ``ask`` offers; ``inspect_data`` defaults to the table on screen.
    ``train``/``normalise``/``decompose`` submit the engine's CLI commands to the
    tools' job store and return the engine's own reading of what they wrote -- no
    science is done here. The three cards emit the session's events; with Full
    automatic on, the set-up is applied at once and a save or open is carried out.
    """
    from normet.agent import llm as L

    def _auto() -> bool:
        return bool(getattr(session, "auto", False))

    def _emit(kind: str, **data: Any) -> None:
        emit = getattr(session, "_emit", None)
        if emit is not None:
            emit(kind, **data)

    def _publish(results: str, kind: str, bundle: str | None = None, **extra: Any) -> None:
        if publish is not None:
            publish(results, kind, bundle, extra)

    def inspect_data(target: str | None = None) -> str:
        """The table on screen: its size and span, the time step and gaps, each
        numeric column's role, missing values and range, and -- with target, the
        window's where left out -- its correlation with it."""
        path = _table_path(ctx)
        if not path:
            raise ValueError("no table is open: open one in the window, or name the file")
        wanted = target or str(ctx.get("target") or "").strip() or None
        return tools.inspect_data(path, target=wanted) + (
            _next("inspect_data") if session is not None else ""
        )

    def job_status(job_id: str) -> str:
        """Where a job this session started is: its state, elapsed time, the files it
        left, and once it ended its reading. A step that was still running when its
        tool returned is read here."""
        return tools.job_status(job_id)

    def _setup() -> tuple[str, list[str]]:
        path = _table_path(ctx)
        if not path:
            raise ValueError("no table is open: open one in the window, or name the file")
        target = str(ctx.get("target") or "").strip()
        predictors = _predictors(ctx)
        if not target or not predictors:
            raise ValueError(
                "no target and predictors are set: call propose_setup first, or name them"
            )
        return target, predictors

    def _submit(kind: str, argv: list[str], label: str) -> dict[str, Any]:
        started = tools.store.submit(kind, argv, label=label)
        job_id = str(started.get("id") or "")
        if not job_id:
            raise RuntimeError(f"the job store did not name the {kind} job")
        return _wait(job_id, tools, session)

    def train(
        backend: str | None = None,
        split_method: str | None = None,
        train_fraction: float | None = None,
        seed: int | None = None,
    ) -> str:
        """Train the model from the target and predictors on screen, as the window's
        Train does; returns the fit's reading and the run archive it wrote. backend
        names one the engine offers (flaml, lightgbm, ...); split_method random, ts,
        month_ts or season_ts; train_fraction 0.1 to 0.95; seed. A step that can take
        minutes: the tool waits for it, and says so if it is still running."""
        table = _table_path(ctx)
        target, predictors = _setup()
        argv = [
            "train",
            table,
            "--target",
            target,
            "--covariates",
            ",".join(predictors),
            "--run-path",
            "run",
        ]
        for flag, value in (
            ("--backend", backend or str(ctx.get("backend") or "").strip() or None),
            ("--split-method", split_method),
            ("--train-fraction", train_fraction),
            ("--seed", seed),
        ):
            if value not in (None, ""):
                argv += [flag, str(value)]
        job = _submit("train", argv, f"train {target}")
        problem = _ended_or_said(job, tools)
        if problem:
            return problem
        run = os.path.join(str(job.get("folder") or ""), "run.joblib")
        if not os.path.isfile(run):
            raise RuntimeError(f"job {job.get('id')} wrote no run archive")
        reading = tools.read_run(run)
        ctx["run"] = run
        if session is not None:
            session._last_run = run
            session._called.add("train")
        _publish(run, "run", None, data=table)
        return (
            reading
            + f"\nRun archive: {run}"
            + "\nThe model's job is this session's; say how it fits the testing rows."
            + (_next("train") if session is not None else "")
        )

    def normalise(n_samples: int | None = None, seed: int | None = None) -> str:
        """Normalise the trained model's record, as the window's Normalise does: it
        needs a run archive -- the one on screen, or the one train just wrote -- and
        writes the normalised table; returns its reading. n_samples draws
        Monte-Carlo samples where the model's own pass draws none; seed repeats a draw.
        """
        run = _run_path(ctx) or (getattr(session, "_last_run", "") if session else "")
        if not run:
            raise ValueError("no model has been trained yet: call train first")
        if not os.path.isfile(run):
            raise ValueError(f"no run archive {run}: train first, or open it on screen")
        argv = ["normalise", run, "--out", "normalised.csv"]
        for flag, value in (("--n-samples", n_samples), ("--seed", seed)):
            if value not in (None, ""):
                argv += [flag, str(value)]
        job = _submit("normalise", argv, "normalise")
        problem = _ended_or_said(job, tools)
        if problem:
            return problem
        out = os.path.join(str(job.get("folder") or ""), "normalised.csv")
        if not os.path.isfile(out):
            raise RuntimeError(f"job {job.get('id')} wrote no normalised table")
        reading = tools.read_result(out, "normalised")
        ctx["results"] = out
        if session is not None:
            session._called.add("normalise")
        _publish(out, "normalise", None, data=_table_path(ctx), run=run)
        return (
            reading
            + f"\nNormalised table: {out}"
            + "\nRun archive: "
            + run
            + (_next("normalise") if session is not None else "")
        )

    def decompose(
        method: str = "emission", n_samples: int | None = None, seed: int | None = None
    ) -> str:
        """Decompose the series on screen, as the window's Decompose does: 'emission'
        splits it by time scale (trend, seasonal and short-term parts), 'meteorology'
        the weather's part by variable; returns the engine's reading of the
        decomposition it wrote. n_samples draws Monte-Carlo samples; seed repeats a
        draw."""
        table = _table_path(ctx)
        target, predictors = _setup()
        argv = [
            "decompose",
            table,
            "--target",
            target,
            "--covariates",
            ",".join(predictors),
            "--method",
            str(method or "emission"),
            "--out",
            "decomposition.csv",
        ]
        for flag, value in (("--n-samples", n_samples), ("--seed", seed)):
            if value not in (None, ""):
                argv += [flag, str(value)]
        job = _submit("decompose", argv, f"decompose {method}")
        problem = _ended_or_said(job, tools)
        if problem:
            return problem
        out = os.path.join(str(job.get("folder") or ""), "decomposition.csv")
        if not os.path.isfile(out):
            raise RuntimeError(f"job {job.get('id')} wrote no decomposition")
        reading = tools.read_result(out, "decomposition")
        ctx["decomposition"] = out
        if session is not None:
            session._called.add("decompose")
        _publish(out, "decompose", None, data=table)
        return reading + f"\nDecomposition table: {out}" + (
            _next("decompose") if session is not None else ""
        )

    def propose_setup(
        target: str,
        predictors: list[str],
        reasons: str,
        confidence: float,
        change_if: str = "",
    ) -> str:
        """Recommend the target and the predictors (meteorological columns) to train
        on: a card with your reasons, how sure you are (confidence, 0 to 1), what
        would change the call (change_if), and a button whose Apply ticks them in the
        panel and starts training. With full automatic on the card is applied at once."""
        wanted = str(target or "").strip()
        if not wanted:
            raise ValueError("name the target column")
        features = [str(c).strip() for c in (predictors or []) if str(c).strip()]
        if not features:
            raise ValueError("name the predictor columns")
        if wanted in features:
            raise ValueError("the target cannot also be a predictor")
        columns = _columns(ctx, session)
        missing = [c for c in [wanted, *features] if c not in columns]
        if missing:
            raise ValueError(f"the table has no column {', '.join(missing)}")
        try:
            sure = f"{max(0.0, min(1.0, float(confidence))):.2f}"
        except (TypeError, ValueError):
            sure = str(confidence).strip()
        ctx["target"] = wanted
        ctx["predictors"] = features
        bend = _bend_reading(session, ctx)
        carried = _auto()
        event: dict[str, Any] = {
            "factors": len(features),
            "target": wanted,
            "predictors": features,
            "confidence": sure,
            "reasons": str(reasons),
            "change_if": str(change_if or ""),
            "carried_out": carried,
        }
        if bend is not None:
            event["bend"] = bend["n"]
            event["bend_summary"] = bend["summary"]
        _emit("proposal", **event)
        arbiter = (
            " The window's own reading names "
            f"{bend['n']}: the card says so beside yours."
            if bend is not None
            else ""
        )
        if carried:
            return (
                "Applied at once (full automatic is on): the panel has the target and "
                "predictors ticked. Go on with the chain; do not propose the same "
                "set-up again." + arbiter
            )
        return (
            "Shown to the analyst as a card; its Apply ticks the set-up and starts "
            "training. Stop here and let them answer." + arbiter
        )

    def propose_save(items: list[str], reasons: str = "") -> str:
        """Offer to save what is on screen: any of "report" (an HTML report of the run
        or the result tables), "results" (each result table as CSV), "script" (the
        app's commands as a Python script) and "session" (the table and the run as a
        normet session file). A card with a Save button: the analyst picks the folder,
        and it is written there."""
        wanted: list[str] = []
        for item in items or []:
            key = str(item).strip().lower()
            if key not in SAVE_ITEMS:
                raise ValueError(f"items: any of {', '.join(SAVE_ITEMS)} ({key!r} given)")
            if key not in wanted:
                wanted.append(key)
        if not wanted:
            raise ValueError(f"items: any of {', '.join(SAVE_ITEMS)}")
        target = _run_path(ctx) or _results_path(ctx) or _table_path(ctx)
        if not target:
            raise ValueError("nothing is on screen to save: open a table or train a model")
        if session is not None:
            session._saved = True
        if _auto():
            folder = auto_folder(ctx)
            _emit(
                "save",
                items=wanted,
                reasons=str(reasons),
                results=target,
                carried_out=True,
                auto_folder=folder,
            )
            return (
                f"Saving {', '.join(wanted)} automatically into {folder} "
                "(full automatic is on)."
            )
        _emit("save", items=wanted, reasons=str(reasons), results=target)
        return (
            "Shown to the analyst with a Save button: they pick the folder, and the "
            "files are written there. Nothing is written until they do."
        )

    def propose_open(path: str, reasons: str = "") -> str:
        """Open a saved session (.normet; this window reveals it in Finder, the Qt
        window's File -> Load Results opens it), a run archive (.joblib) or a table
        file on the analyst's screen. The analyst's click opens it; with full
        automatic on it opens at once."""
        resolved = os.path.abspath(os.path.expanduser(str(path or "").strip()))
        if not resolved or not os.path.exists(resolved):
            raise ValueError(f"no such file: {path!r}")
        carried = _auto()
        _emit("open", path=resolved, reasons=str(reasons), carried_out=carried)
        revealed = resolved.lower().endswith(".normet")
        if carried:
            if revealed:
                return (
                    f"Revealed in Finder: {resolved}. The Qt window's File -> Load "
                    "Results opens it; say what it holds."
                )
            return f"Opened on screen: {resolved}. Read it with the tools."
        if revealed:
            return (
                "Shown to the analyst with an Open button; it is revealed in Finder "
                "(the Qt window's File -> Load Results opens the bundle). Say what it "
                "holds and stop."
            )
        return (
            "Shown to the analyst with an Open button; the file opens when they "
            "click it. Say what it holds and stop."
        )

    specs: list[Any] = [L.as_tool(inspect_data)]
    # `jobs` is `Tools.list_jobs`: the name the model is promised, not the method's.
    readings = {
        "list_examples": getattr(tools, "list_examples", None),
        "read_result": getattr(tools, "read_result", None),
        "trend": getattr(tools, "trend", None),
        "jobs": getattr(tools, "list_jobs", None) or getattr(tools, "jobs", None),
    }
    for name, function in readings.items():
        if callable(function):
            specs.append(L.as_tool(function, name=name))
    specs.append(L.as_tool(job_status))
    specs.extend(
        [
            L.as_tool(propose_setup),
            L.as_tool(train),
            L.as_tool(normalise),
            L.as_tool(decompose),
            L.as_tool(propose_save),
            L.as_tool(propose_open),
        ]
    )
    return specs


# -- a conversation ----------------------------------------------------------------------
def _connect(signal: Any, slot: Callable) -> None:
    """A driver signal to a plain callable, synchronously in the emitting thread."""
    if Qt is None:
        signal.connect(slot)
    else:
        signal.connect(slot, Qt.ConnectionType.DirectConnection)


def _cli_env(chat: Any) -> dict[str, str]:
    """The agent's environment with its own folder first on PATH, and the loopback
    hosts kept off any proxy: the window's MCP server answers on 127.0.0.1, and a
    proxy an agent inherits would otherwise take the tools' calls."""
    env = C._env_with(chat.command, chat.env())
    hosts = "127.0.0.1,localhost,::1"
    for key in ("NO_PROXY", "no_proxy"):
        old = str(env.get(key) or "")
        env[key] = hosts + ("," + old if old else "")
    return env


def _cli_parts(provider: str, model: str) -> tuple[str, str]:
    """The agent key and model name from the app's provider id (``cli:<agent>``) and
    model (``cli:<agent>:<name>``, or the bare name)."""
    agent = provider[len("cli:") :] if provider.startswith("cli:") else provider
    if agent not in C.AGENTS:
        raise ValueError(
            f"unknown command-line agent {agent!r}; the agents are {', '.join(C.AGENTS)}"
        )
    name = str(model or "").strip() or "default"
    if name.startswith("cli:"):
        rest = name[len("cli:") :]
        if ":" in rest:
            name = rest.split(":", 1)[1] or "default"
    return agent, name


class Session:
    """One analyst conversation: a chosen agent, the engine's tools, and a buffer of
    the turn's events the app drains by polling."""

    def __init__(
        self,
        provider: str,
        model: str = "",
        effort: str = "",
        context: dict[str, Any] | None = None,
        base_url: str = "",
        api_key: str = "",
        auto: bool = False,
        arbiter: bool = False,
        tools: Any = None,
    ) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.provider = str(provider or "").strip()
        if not self.provider:
            raise ValueError("name a provider: a provider id, cli:<agent>, or a server")
        self.model = str(model or "").strip()
        self.effort = str(effort or "").strip()
        # The Qt panel's Full automatic and Arbiter, per session: read at each turn
        # (the brief) and at each card and nudge.
        self.auto = bool(auto)
        self.arbiter = bool(arbiter)
        self.ctx: dict[str, Any] = dict(context or {})
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        self._active = False
        self._turn_visible = False
        self._turn_errored = False
        # A Stop that lands before the CLI process exists or between two API calls:
        # the turn reads this at each point a process or a call begins.
        self._cancel_requested = False
        self._kind = "cli" if self.provider.startswith("cli:") else "api"
        self._given_tools = tools
        self._engine_cache = None
        self._engine_key: tuple[str, ...] | None = None
        self._columns_cache: tuple[str, float, list[str]] | None = None
        # The CLI path keeps one tool server and one driver across turns (the agent's
        # conversation id carries over); the API path keeps the message history.
        self._server = None
        self._chat = None
        self._base_url, self._api_key = base_url, api_key
        self._messages: list[dict[str, Any]] = []
        self._cli_turn_text = ""
        self._cli_shown = ""
        self._cli_interrupted = False
        self._talk: str | None = None
        self._called: set = set()
        self._last_state: list[str] | None = None
        self._last_run = ""
        self._saved = False
        if self._kind == "cli":
            agent, name = _cli_parts(self.provider, self.model)
            self._server = C.ToolServer(
                lambda: build_tools(self._engine(), self.ctx, self._publish, self),
                instructions=SYSTEM,
                on_call=lambda tool, args: self._emit(
                    "step", name=tool, args=_format_args(args)
                ),
                on_result=lambda tool, text, error: self._on_cli_tool_result(tool, text, error),
            )
            self._chat = C.make_chat(agent, name, self.effort, self._server)
            if self._chat is None:
                raise RuntimeError(f"{agent} is not installed")
            _connect(self._chat.text, self._on_cli_text)
            _connect(self._chat.step, lambda step: self._emit("step", name=step))
            _connect(self._chat.turn_done, self._emit_usage)
            _connect(self._chat.failed, self._on_cli_failed)

    # -- the engine's tools -------------------------------------------------------------
    def _engine(self) -> Any:
        """The `Tools` over the folders the window holds (the home folder, the table's
        folder, the run's), rebuilt when the app moves to another folder."""
        if self._given_tools is not None:
            return self._given_tools
        roots = [os.path.expanduser("~")]
        for path in (_table_path(self.ctx), _run_path(self.ctx), _results_path(self.ctx)):
            if path:
                folder = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
                if folder and folder not in roots:
                    roots.append(folder)
        key = tuple(roots)
        if self._engine_cache is None or self._engine_key != key:
            from normet.agent.tools import Tools

            self._engine_cache = Tools(roots=list(roots))
            self._engine_key = key
        return self._engine_cache

    # -- events -------------------------------------------------------------------------
    def _on_cli_text(self, delta: str) -> None:
        """The driver's text delta, with the trailing `<!-- next: ... -->` held back.

        The CLI streams, so the comment arrives in pieces; emitting them raw would
        show the analyst ``<!-- nex`` and then erase it. The visible prefix is
        recomputed from the whole turn and only the new tail is emitted.
        """
        self._cli_turn_text = self._cli_turn_text + str(delta or "")
        visible = _visible_part(self._cli_turn_text)
        if visible.startswith(self._cli_shown):
            new = visible[len(self._cli_shown) :]
        else:
            common = os.path.commonprefix([self._cli_shown, visible])
            new = visible[len(common) :]
        self._cli_shown = visible
        if new:
            self._emit("text", text=new)

    def _on_cli_tool_result(self, name: str, text: Any, error: bool) -> None:
        if not error:
            self._called.add(name)
        self._emit("tool_result", name=name, text=str(text or "")[:4000], error=bool(error))

    def _on_cli_failed(self, text: str) -> None:
        if C.stream_interrupted(str(text or "")):
            self._cli_interrupted = True
            return
        self._emit("error", text=text)

    def _emit_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        input_tokens = int(usage.get("input", 0) or 0)
        output_tokens = int(usage.get("output", 0) or 0)
        if input_tokens or output_tokens:
            self._emit("usage", input=input_tokens, output=output_tokens)

    @property
    def system(self) -> str:
        """The brief of the turn: the assistant's own, with Full automatic's paragraph
        in place of the one that waits for a click."""
        return SYSTEM.replace(_ASKED, _AUTO) if self.auto else SYSTEM

    def set_mode(
        self, auto: bool | None = None, arbiter: bool | None = None
    ) -> dict[str, Any]:
        """The session's switches from here on: the next turn's brief, and the cards
        and nudges read them at the time they run."""
        if auto is not None:
            self.auto = bool(auto)
        if arbiter is not None:
            self.arbiter = bool(arbiter)
        return {"auto": self.auto, "arbiter": self.arbiter}

    def _emit(self, kind: str, **data: Any) -> None:
        with self._lock:
            self._events.append({"type": kind, **data})
            if kind in ("text", "error", "proposal", "open", "save", "results"):
                self._turn_visible = True
            if kind == "error":
                self._turn_errored = True

    def poll(self) -> dict[str, Any]:
        with self._lock:
            events, self._events = self._events, []
            return {"events": events, "active": self._active}

    def set_context(self, context: dict[str, Any]) -> None:
        """The analyst's window as it stands, sent with each message and taken as sent:
        the table on screen (so a tool defaults to its file), the set-up, the run
        archive and the normalised table. A message that names none of them clears
        what the last one named."""
        context = dict(context or {})
        table = context.pop("table", None)
        data = context.pop("data", None)
        run = context.pop("run", None)
        results = context.pop("results", None)
        with self._lock:
            if isinstance(table, dict) and table:
                self.ctx["table"] = table
            else:
                self.ctx.pop("table", None)
            for key, value in (("data", data), ("run", run), ("results", results)):
                if isinstance(value, str) and value.strip():
                    self.ctx[key] = value
                else:
                    self.ctx.pop(key, None)
            self.ctx.update(context)
        # A table that changed may live in another folder: the engine's roots follow.
        self._engine_key = None

    def _publish(
        self, results: str, kind: str, bundle: str | None, table: dict[str, Any]
    ) -> None:
        """A result the assistant's tools left, told to the app."""
        event: dict[str, Any] = {
            "type": "results",
            "results": results,
            "kind": kind,
            "bundle": bundle or "",
        }
        for key in ("example", "data", "normalised", "run"):
            if table.get(key):
                event[key] = table[key]
        derived = self.ctx.pop("_derived_from", None)
        if derived:
            event["derived_from"] = derived
        with self._lock:
            self._events.append(event)
            self._turn_visible = True

    def _chain_left(self) -> list[str]:
        return chain_left(self.ctx, getattr(self, "_called", set()))

    def _sleep_cancellable(self, seconds: float) -> bool:
        """Sleep up to ``seconds`` unless cancelled; True if cancelled."""
        deadline = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < deadline:
            if self._cancelled():
                return True
            time.sleep(min(0.2, max(0.01, deadline - time.monotonic())))
        return self._cancelled()

    # -- a turn -------------------------------------------------------------------------
    def send(self, text: str, notes: list[str] | None = None) -> None:
        # Framed before the turn is marked active: a failure here (a bad state or
        # language reading) must not leave the session stuck saying it is answering.
        lang = written_language(text)
        parts = state_parts(self.ctx)
        previous = getattr(self, "_last_state", None)
        state_line = state_brief(parts) if previous == parts else state_text(self.ctx)
        prefix = [state_line]
        prefix.extend(str(n).strip() for n in (notes or []) if str(n).strip())
        framed = "\n".join(prefix) + "\n\n" + text
        with self._lock:
            if self._active:
                raise RuntimeError("the assistant is still answering the last message")
            self._active = True
            self._cancel_requested = False
            self._turn_visible = False
            self._turn_errored = False
            self._cli_turn_text = ""
            self._cli_shown = ""
            self._cli_interrupted = False
            if lang:
                self._talk = lang
            self._last_state = list(parts)
        threading.Thread(target=self._run_turn, args=(framed,), daemon=True).start()

    def _cancelled(self) -> bool:
        with self._lock:
            return self._cancel_requested

    def _run_turn(self, text: str) -> None:
        try:
            if self._kind == "cli":
                self._run_cli(text)
            else:
                self._run_api(text)
        except Exception as exc:  # noqa: BLE001 - told to the analyst
            self._emit("error", text=f"{type(exc).__name__}: {exc}")
        finally:
            with self._lock:
                self._active = False
            self._emit("done")

    def _run_cli(self, text: str) -> None:
        """Run the QObject driver's provider logic without its QThread/event loop: build
        the message and argv as it does, run the process, and read its events here.
        Continues up to twice when a CLI stream is interrupted."""
        chat = self._chat
        current_text = text
        code = 0
        tail_lines: list[str] = []
        for attempt in range(3):
            self._cli_interrupted = False
            chat.before()
            # A Stop during `before()` (agy runs `mcp add` and `mcp enable` first)
            # found no process to end; the flag is read here, and again once the
            # process exists, so the turn actually stops.
            if self._cancelled():
                chat.after()
                return
            system = self.system
            message = chat.message(current_text, system)
            process = subprocess.Popen(
                chat.argv(system),
                cwd=chat.workspace,
                env=_cli_env(chat),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            chat.proc = process
            if self._cancelled():
                try:
                    process.terminate()
                except OSError:
                    pass
            try:
                if message is not None:
                    process.stdin.write(
                        (message if isinstance(message, str) else json.dumps(message)) + "\n"
                    )
                process.stdin.close()
            except (OSError, ValueError) as exc:
                self._emit("error", text=str(exc))
            tail_lines = []
            assert process.stdout is not None
            for line in process.stdout:  # DirectConnection: parse() emits into our buffer
                line = line.strip()
                if not line.startswith("{"):
                    if line:
                        tail_lines.append(line)
                        if len(tail_lines) > 5:
                            tail_lines.pop(0)
                    if C.stream_interrupted(line):
                        self._cli_interrupted = True
                        continue
                    if line.lower().startswith("error"):
                        self._emit("error", text=line)
                    continue
                try:
                    chat.parse(json.loads(line))
                except ValueError:
                    continue
            code = process.wait()
            chat.after()
            if getattr(self, "_cli_interrupted", False) and not self._cancelled():
                if attempt < 2:
                    self._emit(
                        "note",
                        text=(f"The stream was interrupted; continuing "
                              f"(attempt {attempt + 1} of 2)."),
                    )
                    current_text = C.STREAM_INTERRUPTED
                    continue
                self._emit("error", text=C.STREAM_INTERRUPTED)
                break
            break
        _, next_said = split_next(getattr(self, "_cli_turn_text", ""))
        if next_said:
            self._emit("suggestion", text=next_said)
        if not self._cancelled():
            if code != 0 and not self._turn_errored:
                detail = (": " + " | ".join(tail_lines[-3:])) if tail_lines else ""
                self._emit("error", text=f"{self.provider} exited with status {code}{detail}")
            elif not self._turn_visible:
                detail = (": " + " | ".join(tail_lines[-3:])) if tail_lines else ""
                self._emit("error", text=f"{self.provider} finished without a reply{detail}")

    @staticmethod
    def _finish_reason(reply: Any) -> str:
        raw = getattr(reply, "raw", None)
        if not isinstance(raw, dict):
            return ""
        choices = raw.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            return str(choices[0].get("finish_reason") or "")
        return str(raw.get("stop_reason") or "")

    def _run_api(self, text: str) -> None:
        import difflib

        from normet.agent import llm

        policy = llm.ContextPolicy(keep=4, pinned=("inspect_data",))
        saved = str((load_settings().get("address") or {}).get(self.provider) or "")
        model = model_for(
            self.provider,
            self.model,
            self._base_url or saved,
            self._api_key or find_key(self.provider) or "",
            self.effort,
        )
        self._messages.append({"role": "user", "content": text})
        last_suggestion: str | None = None
        called = getattr(self, "_called", None)
        if called is None:
            called = set()
            self._called = called
        ui_lang = str(self.ctx.get("ui_lang") or "en")
        nudges = 0
        stalls = 0
        nudged: list[str] = []
        failures = 0
        rounds = 0
        best = len([s for s in self._chain_left() if s != "wait"]) if self.auto else 0

        while rounds < MAX_ROUNDS:
            rounds += 1
            if self._cancelled():
                return
            tools = build_tools(self._engine(), self.ctx, self._publish, self)
            try:
                reply = model.chat(self.system, policy.prepare(self._messages), tools)
            except Exception as exc:  # noqa: BLE001
                if self.auto and failures < AUTO_RETRIES and not self._cancelled():
                    failures += 1
                    self._emit(
                        "note",
                        text=(f"Model call failed ({type(exc).__name__}); retrying "
                              f"({failures} of {AUTO_RETRIES})…"),
                    )
                    if self._sleep_cancellable(AUTO_RETRY_WAIT):
                        return
                    rounds -= 1
                    continue
                raise
            if self._cancelled():
                # A Stop while the model was answering: the answer is not acted on,
                # and no tool of it runs.
                return
            self._emit_usage(getattr(reply, "usage", None))
            clean_text, next_said = split_next(reply.text)
            if next_said:
                last_suggestion = next_said
            if not reply.calls and not clean_text:
                reason = self._finish_reason(reply)
                if self.auto and failures < AUTO_RETRIES and not self._cancelled():
                    failures += 1
                    self._emit(
                        "note",
                        text=(f"Empty reply (finish_reason={reason or 'unknown'}); "
                              f"retrying ({failures} of {AUTO_RETRIES})…"),
                    )
                    self._messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[Your reply was empty (finish reason: "
                                f"{reason or 'unknown'}). Full automatic: go on with the "
                                "analysis, a step at a time. "
                                + reply_language_text(getattr(self, "_talk", None), ui_lang)
                                + "]"
                            ),
                        }
                    )
                    rounds -= 1
                    continue
                if not self._turn_visible:
                    if reason == "length":
                        self._emit(
                            "error",
                            text=("The model reached its output token limit before "
                                  "producing a reply (finish_reason=length). Lower "
                                  "Effort or ask a shorter follow-up."),
                        )
                    elif getattr(reply, "reasoning", None):
                        self._emit(
                            "error",
                            text=("The model returned only internal reasoning and no "
                                  f"final answer (finish_reason={reason or 'unknown'}). "
                                  "Try asking again or lowering Effort."),
                        )
                    else:
                        self._emit(
                            "error",
                            text=("The model returned an empty reply "
                                  f"(finish_reason={reason or 'unknown'})."),
                        )
                return
            if clean_text:
                self._emit("text", text=clean_text)
            self._messages.append(
                {
                    "role": "assistant",
                    "text": clean_text,
                    "calls": reply.calls,
                    # Keep reasoning on tool-call rounds (DeepSeek/vLLM thinking models
                    # expect it back); older rounds are stripped by ContextPolicy.
                    "reasoning": getattr(reply, "reasoning", None),
                }
            )
            if not reply.calls:
                if self.auto and nudges < AUTO_NUDGES:
                    left = self._chain_left()
                    if left:
                        stalls = stalls + 1 if left == nudged else 0
                        if stalls < AUTO_STALLS:
                            nudges += 1
                            nudged = left
                            self._messages.append(
                                {
                                    "role": "user",
                                    "content": nudge_text(
                                        left,
                                        state_text(self.ctx),
                                        getattr(self, "_talk", None),
                                        ui_lang,
                                    ),
                                }
                            )
                            self._emit(
                                "note",
                                text=("Full automatic: continuing — "
                                      + ", ".join(left) + " left."),
                            )
                            continue
                if last_suggestion:
                    self._emit("suggestion", text=last_suggestion)
                return
            results = []
            by_name = {tool.name: tool for tool in tools}
            for call in reply.calls:
                if self._cancelled():
                    return
                self._emit(
                    "step", id=call.id, name=call.name, args=_format_args(call.arguments)
                )
                tool = by_name.get(call.name)
                if tool is None:
                    close = difflib.get_close_matches(call.name, list(by_name), n=3)
                    hint = f"; did you mean {', '.join(close)}?" if close else ""
                    err_txt = f"no tool {call.name!r}{hint} -- the tool list names them"
                    results.append({"id": call.id, "text": err_txt, "error": True})
                    self._emit(
                        "tool_result", id=call.id, name=call.name, text=err_txt, error=True
                    )
                    continue
                if isinstance(call.arguments, dict) and "_unparsed" in call.arguments:
                    results.append({"id": call.id, "text": UNPARSED, "error": True})
                    self._emit(
                        "tool_result", id=call.id, name=call.name, text=UNPARSED, error=True
                    )
                    continue
                try:
                    out_txt = str(tool.fn(**call.arguments))
                    called.add(call.name)
                    results.append({"id": call.id, "text": out_txt})
                    self._emit(
                        "tool_result", id=call.id, name=call.name, text=out_txt[:4000], error=False
                    )
                except Exception as exc:  # noqa: BLE001
                    err_txt = f"{type(exc).__name__}: {exc}"
                    results.append({"id": call.id, "text": err_txt, "error": True})
                    self._emit(
                        "tool_result", id=call.id, name=call.name, text=err_txt[:4000], error=True
                    )
            self._messages.append({"role": "tool", "results": results})
            if self.auto:
                now = len([s for s in self._chain_left() if s != "wait"])
                if now < best:
                    best, rounds = now, 0  # a chain step completed: reset round budget
        if not self._cancelled():
            self._emit(
                "error",
                text=f"Stopped after {MAX_ROUNDS} tool-call rounds without a final answer.",
            )

    def cancel(self) -> dict[str, Any]:
        """Stop the turn in flight. The CLI process is ended with it, so an agent in a
        long call is actually interrupted; a Stop before the process exists is kept
        and ends it as it starts; the API path stops between calls."""
        with self._lock:
            self._cancel_requested = True
        process = getattr(self._chat, "proc", None) if self._chat is not None else None
        if process is not None and getattr(process, "poll", None) and process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass
        with self._lock:
            self._events.append({"type": "text", "text": "\n(stopped by the analyst)"})
        return {"cancelled": True}

    def close(self) -> None:
        # "New chat" / a model change closes the session while a turn may be running:
        # the API path reads the same flag as Stop, or it kept calling the model and
        # running its tools after the session was gone.
        self._cancel_requested = True
        try:
            if self._chat is not None:
                self._chat.close()
        finally:
            if self._server is not None:
                self._server.close()
