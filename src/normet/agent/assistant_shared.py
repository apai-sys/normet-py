"""Shared pure-Python helpers and constants for both normet desktop assistants.

Used by both the cross-platform Qt window (`normet.gui.assistant`) and the native
macOS bridge (`native-mac/bridge/normet_assistant.py`) so keychain lookup,
`~/.normet/assistant.json` settings, custom OpenAI-compatible servers, CA bundle
fallback, Full-Automatic constants/nudges, reply `<!-- next: ... -->` parsing,
and tool-envelope sanitisation have a single implementation.

Architecture aligned 1:1 with `cume.agent.assistant_shared`.
"""

from __future__ import annotations

import difflib
import inspect
import itertools
import json
import os
import re
import ssl
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

KEYCHAIN_SERVICE = "normet"
SETTINGS_NAME = "assistant.json"
PROVIDER_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
NEXT_RE = re.compile(r"\s*<!--\s*next:\s*(.*?)\s*-->\s*", re.S | re.I)

#: Full automatic continuation bounds shared by Qt and native macOS assistants.
AUTO_STALLS = 2
AUTO_NUDGES = 8
AUTO_RETRIES = 2
AUTO_RETRY_WAIT = 4.0
DEFAULT_MAX_ROUNDS = 40
DEFAULT_OUTPUT_LIMIT = 12000

#: De-weathering workflow chain checked by Full automatic when the model pauses early.
CHAIN = ("data", "setup", "train", "normalise", "decompose")

#: Languages a model is asked to reply in when a turn is started by the window.
REPLY_IN = {"en": "English", "zh": "Simplified Chinese (简体中文)"}

#: Told to a model whose tool call arguments were cut off / invalid JSON.
UNPARSED = (
    "Your call's arguments were not valid JSON -- most likely cut off at your output "
    "limit. Call the tool again with shorter text (reasons in a few sentences)."
)

#: Envelope keys an agent may attach to tool calls, matched without case/underscores.
TOOL_ENVELOPE = frozenset({"servername", "toolname", "toolaction", "toolsummary"})

#: Common argument synonyms remapped before schema validation.
TOOL_SYNONYMS: dict[str, dict[str, str]] = {
    "inspect_data": {"column": "target", "y": "target"},
    "propose_setup": {"features": "predictors", "covariates": "predictors", "y": "target"},
    "job_status": {"id": "job_id", "job": "job_id"},
    "propose_open": {"file": "path"},
    "view_figure": {"figure": "kind", "chart": "kind"},
    "audit_mediation": {"column": "target", "y": "target"},
    "audit_eiv": {"column": "target", "y": "target"},
}

#: Preset fallback models per API provider (synced with cume).
API_PRESETS: dict[str, list[str]] = {
    "deepseek": ["deepseek-chat", "deepseek-reasoner"],
    "anthropic": ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"],
    "gemini": ["gemini-3.8-flash"],
    "openai": ["gpt-5-mini", "gpt-5"],
    "lmstudio": ["local-model"],
    "ollama": ["qwen3:8b", "llama3.2"],
}

PRESETS = (
    "anthropic:claude-sonnet-5-5",
    "anthropic:claude-opus-5-5",
    "anthropic:claude-haiku-5-5",
    "deepseek:deepseek-chat",
    "gemini:gemini-3.8-flash",
    "lmstudio:local-model",
    "ollama:qwen3:8b",
)


def config_dir() -> str:
    """User configuration directory: ``NORMET_HOME`` if set, else ``~/.normet``."""
    env = os.environ.get("NORMET_HOME")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    return os.path.join(os.path.expanduser("~"), ".normet")


def settings_path() -> str:
    """Path to the persisted assistant settings JSON file."""
    return os.path.join(config_dir(), SETTINGS_NAME)


def is_test_home() -> bool:
    """True under ``NORMET_NO_KEYCHAIN=1`` or pytest's isolated temporary ``HOME``."""
    return os.environ.get("NORMET_NO_KEYCHAIN") == "1" or os.path.basename(
        os.path.expanduser("~")
    ).startswith("normet-tests-home-")


def keychain_get(provider: str, *, skip_test_home: bool = True) -> str | None:
    """Read an API key for ``provider`` from the macOS Keychain."""
    if sys.platform != "darwin" or (skip_test_home and is_test_home()):
        return None
    try:
        out = subprocess.run(
            [
                "security",
                "find-generic-password",
                "-s",
                KEYCHAIN_SERVICE,
                "-a",
                provider,
                "-w",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return (out.stdout.strip() or None) if out.returncode == 0 else None


def keychain_store(provider: str, key: str, *, skip_test_home: bool = True) -> bool:
    """Store an API key for ``provider`` in the macOS Keychain."""
    if sys.platform != "darwin" or (skip_test_home and is_test_home()):
        return False
    try:
        out = subprocess.run(
            [
                "security",
                "add-generic-password",
                "-U",
                "-s",
                KEYCHAIN_SERVICE,
                "-a",
                provider,
                "-w",
                key,
            ],
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0


def keychain_delete(provider: str, *, skip_test_home: bool = True) -> None:
    """Delete an API key for ``provider`` from the macOS Keychain, if present."""
    if sys.platform != "darwin" or (skip_test_home and is_test_home()):
        return
    try:
        subprocess.run(
            [
                "security",
                "delete-generic-password",
                "-s",
                KEYCHAIN_SERVICE,
                "-a",
                provider,
            ],
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def zshrc_key(env: str, path: str = os.path.join("~", ".zshrc")) -> str | None:
    """Value of the last ``export ENV=...`` line in ``~/.zshrc``."""
    try:
        with open(os.path.expanduser(path), encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return None
    value = None
    for line in lines:
        m = re.match(rf"\s*export\s+{re.escape(env)}=(\S+)\s*(#.*)?$", line)
        if m:
            value = m.group(1).strip().strip("'\"")
    return value or None


def key_variable(name: str) -> str:
    """Default environment variable name for a custom OpenAI-compatible server."""
    return re.sub(r"[^A-Za-z0-9]", "_", name).upper() + "_API_KEY"


def ensure_ca_bundle() -> None:
    """Point bundled OpenSSL at certifi's CA bundle when its default path is absent."""
    if os.environ.get("SSL_CERT_FILE") or os.path.exists(
        ssl.get_default_verify_paths().cafile or ""
    ):
        return
    try:
        import certifi
    except ImportError:
        return
    os.environ["SSL_CERT_FILE"] = certifi.where()


def load_settings(path: str | None = None) -> dict[str, Any]:
    """Load persisted assistant settings from ``~/.normet/assistant.json``."""
    target = settings_path() if path is None else os.path.expanduser(path)
    try:
        with open(target, encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(
    data: dict[str, Any], path: str | None = None, *, atomic: bool = True
) -> None:
    """Persist assistant settings to ``~/.normet/assistant.json``."""
    full = settings_path() if path is None else os.path.expanduser(path)
    try:
        os.makedirs(os.path.dirname(full), exist_ok=True)
        if atomic:
            tmp = full + ".part"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
            os.replace(tmp, full)
        else:
            with open(full, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
    except OSError:
        pass


def load_servers(settings: dict[str, Any] | None = None) -> None:
    """Register custom OpenAI-compatible servers stored in assistant settings."""
    try:
        from normet.agent import llm
    except Exception:  # noqa: BLE001
        return
    cfg = load_settings() if settings is None else settings
    for name, entry in (cfg.get("servers") or {}).items():
        if not isinstance(entry, dict):
            continue
        try:
            llm.register_provider(
                str(name),
                str(entry["address"]),
                key_variable(str(name)) if entry.get("key") else None,
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            continue


def find_key(
    provider: str,
    session_keys: dict[str, str] | None = None,
    *,
    keychain_getter: Callable[[str], str | None] = keychain_get,
    zshrc_getter: Callable[[str], str | None] = zshrc_key,
    reload_servers: bool = False,
    settings_loader: Callable[[], dict[str, Any]] | None = None,
) -> str | None:
    """Resolve an API key in precedence order: session -> keychain -> ~/.zshrc -> env."""
    if not provider:
        return None
    sess = session_keys or {}
    try:
        from normet.agent import llm

        if reload_servers:
            load_servers(settings_loader() if settings_loader is not None else None)
        spec = llm.provider_spec(provider)
        custom = provider in llm.custom_providers()
    except Exception:  # noqa: BLE001
        spec, custom = None, False
    env = spec[2] if spec else None
    if env is None:
        if custom:
            return sess.get(provider) or keychain_getter(provider)
        return None
    return (
        sess.get(provider)
        or keychain_getter(provider)
        or zshrc_getter(env)
        or os.environ.get(env)
        or None
    )


def shipped_folder(folder: str) -> bool:
    """True when ``folder`` sits inside a signed app bundle or normet's shipped package."""
    real = os.path.realpath(folder) + os.sep
    roots: list[str | None] = [getattr(sys, "_MEIPASS", None)]
    try:
        import normet

        roots.append(os.path.dirname(os.path.abspath(normet.__file__)))
    except Exception:  # noqa: BLE001
        pass
    return ".app" + os.sep + "Contents" + os.sep in real or any(
        r and real.startswith(os.path.realpath(r) + os.sep) for r in roots
    )


def documents_folder() -> str:
    """Fallback Full-Automatic save folder: ``~/Documents/normet/normet-auto``."""
    return os.path.join(os.path.expanduser("~"), "Documents", "normet", "normet-auto")


def auto_save_folder(
    data_path: str | None,
    *,
    settings: dict[str, Any] | None = None,
    require_existing_chosen: bool = False,
) -> str:
    """Where Full automatic writes deliverables: configured folder, ``<data>/normet-auto``,
    or ``~/Documents/normet/normet-auto``."""
    cfg = load_settings() if settings is None else settings
    kept = str(cfg.get("save_folder") or "").strip()
    if kept:
        if require_existing_chosen:
            if os.path.isdir(kept):
                return kept
        else:
            return os.path.abspath(os.path.expanduser(kept))
    raw = str(data_path or "").strip()
    if raw:
        parent = os.path.dirname(os.path.abspath(os.path.expanduser(raw)))
        if (
            parent
            and os.path.isdir(parent)
            and os.access(parent, os.W_OK)
            and not shipped_folder(parent)
        ):
            return os.path.join(parent, "normet-auto")
    return documents_folder()


def split_next(text: str) -> tuple[str, str | None]:
    """Separate a reply from its trailing ``<!-- next: ... -->`` suggestion."""
    found = list(NEXT_RE.finditer(text or ""))
    if not found:
        return text or "", None
    said = " ".join(found[-1].group(1).split()) or None
    return NEXT_RE.sub("\n", text or "").strip(), said


def visible_part(text: str) -> str:
    """The streamed reply prefix with any complete or in-progress ``<!-- next: ...`` hidden."""
    clean, _ = split_next(text or "")
    idx = clean.rfind("<!--")
    if idx != -1 and "-->" not in clean[idx:]:
        tail = clean[idx:].lstrip()
        if "<!-- next:".startswith(tail.lower()[:10]) or tail.lower().startswith("<!-- next"):
            clean = clean[:idx].rstrip()
    return clean


def text_head(path: str, lines: int = 8, *, ignore_oserror: bool = False) -> str:
    """First lines of a file that could not be parsed as a data table."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            head = [ln.rstrip("\r\n") for ln in itertools.islice(fh, lines)]
    except OSError:
        if ignore_oserror:
            return ""
        raise
    return ("The file's first lines:\n" + "\n".join(head)) if head else "(the file is empty)"


def format_reply_language(talk: str | None = None, ui_lang: str = "en") -> str:
    """Language directive for turns started automatically by the window."""
    if talk in REPLY_IN:
        return (
            f"Reply in {REPLY_IN[talk]}, the language the analyst writes to you in: "
            "no one typed this, the window asks it."
        )
    lang_code = ui_lang if ui_lang in REPLY_IN else "en"
    return (
        f"Reply in {REPLY_IN[lang_code]}, the window's language: "
        "no one typed this, the window asks it."
    )


def format_nudge(
    left: list[str],
    state: str,
    chain_text: Mapping[str, str],
    wait_text: str,
    reply_lang_text: str,
) -> str:
    """Message nudging a model that paused before Full automatic's chain finished."""
    steps = [(wait_text if s == "wait" else chain_text[s]) for s in left]
    return (
        "[Full automatic: the analysis is not finished, and no one will answer -- go "
        "on. Still to do, in order: "
        + "; ".join(steps)
        + ". "
        + state
        + " Carry on with the first. Where a step cannot be done, say why in a line "
        "and go to the next; end once every step is done or cannot be. "
        + reply_lang_text
        + "]"
    )


def strip_tool_envelope_and_synonyms(
    tool_name: str,
    props: Mapping[str, Any],
    args: dict[str, Any],
    synonyms: Mapping[str, Mapping[str, str]] = TOOL_SYNONYMS,
    envelope: frozenset[str] = TOOL_ENVELOPE,
) -> None:
    """Drop agent metadata envelope keys and remap known argument synonyms in-place."""
    for key in [
        k for k in list(args) if k not in props and k.lower().replace("_", "") in envelope
    ]:
        del args[key]
    for alias, canonical in synonyms.get(tool_name, {}).items():
        if alias in args and canonical not in args:
            args[canonical] = args.pop(alias)


def validate_tool_arguments(
    tool_obj: Any,
    args: Any,
    *,
    synonyms: Mapping[str, Mapping[str, str]] = TOOL_SYNONYMS,
    envelope: frozenset[str] = TOOL_ENVELOPE,
    beyond: Mapping[str, str] | None = None,
    close_matcher: Callable[[str, Sequence[str]], str] | None = None,
    describe_missing: bool = False,
) -> str | None:
    """Sanitise envelope keys, remap argument synonyms, and validate against ``tool_obj.schema``."""
    name = getattr(tool_obj, "name", "tool")
    if not isinstance(args, dict):
        return f"{name}: arguments must be a JSON object"
    schema = getattr(tool_obj, "schema", None) or {}
    props = schema.get("properties", {})
    strip_tool_envelope_and_synonyms(name, props, args, synonyms, envelope)
    need = schema.get("required", [])
    unknown = [k for k in args if k not in props]
    missing = [k for k in need if k not in args]
    if not unknown and not missing:
        return None
    said: list[str] = []
    for k in unknown:
        if close_matcher is not None:
            hint = close_matcher(k, list(props))
            said.append(f"{k!r} is not one of its arguments{hint}")
        else:
            close = difflib.get_close_matches(k, list(props), n=2)
            hint = f" (did you mean {', '.join(close)}?)" if close else ""
            said.append(f"{k!r} is not an argument{hint}")
    if missing:
        if describe_missing:
            said.append(
                "it needs "
                + "; ".join(
                    k
                    + (
                        f" ({props[k]['description']})"
                        if props.get(k, {}).get("description")
                        else ""
                    )
                    for k in missing
                )
            )
        else:
            said.append("missing required: " + ", ".join(missing))
    takes = ", ".join(p + ("" if p in need else " (optional)") for p in props) or "nothing"
    tail = f" {beyond[name]}." if (beyond and name in beyond) else ""
    return f"{name} takes {takes}: " + "; ".join(said) + "." + tail


def cut_text(text: str, limit: int = DEFAULT_OUTPUT_LIMIT) -> str:
    """Truncate overly long tool outputs while noting how many characters were omitted."""
    s = str(text or "")
    if len(s) <= limit:
        return s
    return s[:limit] + f"\n... ({len(s) - limit} chars omitted)"


def format_tool_args(args: Any) -> str:
    """Compact ``k=v`` preview of tool arguments for a transcript's tool-step row."""
    if not isinstance(args, dict) or not args:
        return ""
    parts: list[str] = []
    for k, v in args.items():
        if v is None or v == "" or v == [] or v == {}:
            continue
        s = str(v)
        if len(s) > 48:
            s = s[:45] + "..."
        parts.append(f"{k}={s}")
        if len(parts) >= 4:
            break
    return ", ".join(parts)


def opt_str_kwargs(pairs: Sequence[tuple[str, Any]]) -> dict[str, str]:
    """Build a dict of stripped non-empty string options from ``(key, value)`` pairs."""
    return {k: str(v).strip() for k, v in pairs if str(v or "").strip()}


def filter_kwargs(
    fn: Callable[..., Any],
    kw: Mapping[str, Any],
    skip: Sequence[str] = (),
) -> dict[str, Any]:
    """Keep only keyword arguments accepted by ``fn``, dropping keys listed in ``skip``."""
    skip_set = set(skip)
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {k: v for k, v in kw.items() if k not in skip_set}
    accepts_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    allowed = set(sig.parameters)
    return {k: v for k, v in kw.items() if k not in skip_set and (accepts_var or k in allowed)}


__all__ = [
    "API_PRESETS",
    "AUTO_NUDGES",
    "AUTO_RETRIES",
    "AUTO_RETRY_WAIT",
    "AUTO_STALLS",
    "CHAIN",
    "DEFAULT_MAX_ROUNDS",
    "DEFAULT_OUTPUT_LIMIT",
    "KEYCHAIN_SERVICE",
    "NEXT_RE",
    "PRESETS",
    "PROVIDER_NAME_RE",
    "REPLY_IN",
    "SETTINGS_NAME",
    "TOOL_ENVELOPE",
    "TOOL_SYNONYMS",
    "UNPARSED",
    "auto_save_folder",
    "config_dir",
    "cut_text",
    "documents_folder",
    "ensure_ca_bundle",
    "filter_kwargs",
    "find_key",
    "format_nudge",
    "format_reply_language",
    "format_tool_args",
    "is_test_home",
    "key_variable",
    "keychain_delete",
    "keychain_get",
    "keychain_store",
    "load_servers",
    "load_settings",
    "opt_str_kwargs",
    "save_settings",
    "settings_path",
    "shipped_folder",
    "split_next",
    "strip_tool_envelope_and_synonyms",
    "text_head",
    "validate_tool_arguments",
    "visible_part",
    "zshrc_key",
]
