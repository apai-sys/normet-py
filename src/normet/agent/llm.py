"""A language model calling normet's tools: the adapters, and the loop between them.

One loop, any model; the adapters speak the two
formats the providers share:

- ``anthropic`` -- Anthropic's Messages API (Claude);
- ``openai`` -- the OpenAI chat-completions API with function calling: OpenAI's
  own, and every server that speaks it -- DeepSeek, Gemini's compatible
  endpoint, a model on this machine (LM Studio, llama.cpp, vLLM);
- :class:`FakeModel` -- a scripted policy, for tests.

A model is named ``"provider:model"``, e.g. ``"anthropic:claude-sonnet-5-5"`` or
``"lmstudio:local-model"``; :data:`PROVIDERS` gives each provider's format, address
and the environment variable its key is read from. Two more kinds of provider
are resolved by :func:`provider_spec`:

- a cluster whose models hpc-agent forwards to this machine --
  ``"bede:hf.co/unsloth/GLM-5.3-Flash-GGUF:UD-Q4_K_XL"``, or any unique part of
  the model's name: the address is the forward's port, read from hpc-agent's
  registry each time (:func:`hpc_forward`), so a restarted job still answers;
- a server the analyst names with :func:`register_provider`, any
  OpenAI-compatible address.

Nothing here writes a key down or prints one.

:func:`converse` carries a conversation on: it sends the messages, carries out
the tool calls the model asks for (an error is returned to the model in
normet's words) and stops when the model answers without one. What the model
is sent of the older rounds is shaped by a :class:`ContextPolicy`, so a long chat
stays inside its budget. Only the standard library is used: no SDK to install.
"""

from __future__ import annotations

import http.client
import inspect
import ipaddress
import json
import os
import re
import socket
import threading
import time
import typing
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import UnionType
from typing import Any, Protocol

#: provider -> (format, base address, environment variable of the key or None)
PROVIDERS: dict[str, tuple[str, str, str | None]] = {
    "anthropic": ("anthropic", "https://api.anthropic.com", "ANTHROPIC_API_KEY"),
    "openai": ("openai", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "deepseek": ("openai", "https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "gemini": (
        "openai",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
    ),
    "lmstudio": ("openai", "http://localhost:1234/v1", None),
    # A model on this machine served by Ollama's OpenAI-compatible endpoint, no key.
    "ollama": ("openai", "http://localhost:11434/v1", None),
}

# -- models forwarded by hpc-agent, and servers the analyst names ---------------------------
#: hpc-agent keeps one entry per model it forwards from a cluster job to this machine
#: (``cluster``, ``model``, ``local`` port, ...). The port is reassigned when a job is
#: restarted, so a model is looked up here each time it is used, never stored.
HPC_FORWARDS = "~/.config/hpc-agent/forwards.json"
#: Where hpc-agent copies each cluster's llama.cpp key (OpenCode's config).
OPENCODE_DIR = "~/.config/opencode"
#: The clusters hpc-agent knows; any other cluster found in the registry counts too.
HPC_CLUSTERS = ("csf3", "bede")
#: Servers named by the analyst: provider -> (format, base address, key variable or None).
#: Kept apart from :data:`PROVIDERS`, which stays the fixed set the library ships.
_CUSTOM: dict[str, tuple[str, str, str | None]] = {}
_PROVIDER_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")

#: provider -> the reasoning efforts its models are offered at, sent in the request when
#: one is chosen: ``reasoning_effort`` on the OpenAI-compatible servers,
#: ``output_config.effort`` on the Messages API. DeepSeek's list is its chat template's
#: own -- measured 2026-11-11 on the Bede forward of DeepSeek-V4.1-Flash, "medium" is
#: refused ("must be low, high, xhigh, max, or an integer within [1, 100]"); OpenAI's,
#: Gemini's and LM Studio's are their compatible APIs' low/medium/high; Anthropic's is
#: low through max on its current models (an older one may refuse xhigh and max).
REASONING_EFFORTS: dict[str, tuple[str, ...]] = {
    "anthropic": ("low", "medium", "high", "xhigh", "max"),
    "openai": ("low", "medium", "high"),
    "gemini": ("low", "medium", "high"),
    "deepseek": ("low", "high", "xhigh", "max"),
    "lmstudio": ("low", "medium", "high"),
    "ollama": ("low", "medium", "high"),
}


def reasoning_efforts(provider: str, model: str) -> tuple[str, ...]:
    """The reasoning efforts a model is offered at; empty where it takes none.

    A server the program does not ship -- the analyst's own, or a cluster's forward --
    takes its model family's set, read from the model's name (a DeepSeek served from a
    cluster is DeepSeek's), and the OpenAI-compatible low/medium/high otherwise.

    Parameters
    ----------
    provider : str
        The provider part of ``provider:model``, or a cluster's name.
    model : str
        The model name, read for a model family on a server not in
        :data:`REASONING_EFFORTS`.

    Returns
    -------
    tuple of str
        The values the provider accepts, in the order to offer them; ``()`` where a
        value must not be sent.
    """
    if provider in REASONING_EFFORTS:
        return REASONING_EFFORTS[provider]
    if provider in _CUSTOM or provider in hpc_clusters():
        return (
            REASONING_EFFORTS["deepseek"]
            if "deepseek" in model.lower()
            else ("low", "medium", "high")
        )
    return ()


def _listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def hpc_forwards(path: str | None = None, *, alive_only: bool = False) -> list[dict[str, Any]]:
    """The models hpc-agent forwards to this machine, from its registry.

    Each entry has at least ``cluster``, ``model`` and ``local`` (the port on 127.0.0.1).
    The registry is a plain file hpc-agent rewrites as jobs start and end, so a missing
    or unreadable one means "none", not an error. A tunnel that died with its ssh
    session can leave an entry behind: ``alive_only`` keeps those that still accept a
    connection. The path is ``path``, else ``$NORMET_HPC_FORWARDS``, else
    :data:`HPC_FORWARDS`.
    """
    p = Path(path or os.environ.get("NORMET_HPC_FORWARDS") or HPC_FORWARDS).expanduser()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out: list[dict[str, Any]] = []
    for e in data if isinstance(data, list) else []:
        try:
            entry = {**e, "cluster": str(e["cluster"]), "model": str(e["model"])}
            entry["local"] = int(e["local"])
        except (KeyError, TypeError, ValueError):
            continue
        if not alive_only or _listening(entry["local"]):
            out.append(entry)
    return out


def hpc_clusters(path: str | None = None) -> tuple[str, ...]:
    """The clusters a model can be named after: hpc-agent's two, and any in the registry."""
    found = [f["cluster"] for f in hpc_forwards(path)]
    return tuple(dict.fromkeys([*HPC_CLUSTERS, *found]))


def hpc_models(path: str | None = None) -> list[str]:
    """``cluster:model`` for every forwarded model that answers now (see :func:`hpc_forwards`)."""
    return [f"{f['cluster']}:{f['model']}" for f in hpc_forwards(path, alive_only=True)]


def hpc_forward(cluster: str, model: str, path: str | None = None) -> dict[str, Any]:
    """The forward of ``model`` on ``cluster``: the full name, else a part of it that is unique.

    hpc-agent names a model as the server knows it
    (``hf.co/unsloth/GLM-5.3-Flash-GGUF:UD-Q4_K_XL``); ``bede:glm-5.3`` is enough here
    while only one model on Bede contains that. Raises ``RuntimeError`` when the cluster has
    no such forward (the message says what to start), ``ValueError`` when the part is
    ambiguous.
    """
    mine = [f for f in hpc_forwards(path) if f["cluster"] == cluster]
    if not mine:
        raise RuntimeError(
            f"{cluster}:{model}: hpc-agent forwards no model from {cluster} -- start one "
            f"(hpc-agent --cluster {cluster} start) and use Forward models in its app"
        )
    hits = [f for f in mine if f["model"] == model] or [
        f for f in mine if model.lower() in f["model"].lower()
    ]
    if not hits:
        raise RuntimeError(
            f"{cluster}:{model} is not forwarded; on {cluster}: "
            + ", ".join(f["model"] for f in mine)
        )
    if len({f["model"] for f in hits}) > 1:
        raise ValueError(
            f"{cluster}:{model} could be " + ", ".join(f["model"] for f in hits) + ": name one"
        )
    live = [f for f in hits if _listening(f["local"])]
    return (live or hits)[0]


def hpc_key(forward: dict[str, Any]) -> str | None:
    """The API key of a forward, as hpc-agent copied it into OpenCode's config.

    llama.cpp on the cluster refuses a request without its key, and hpc-agent keeps that key in
    the OpenCode provider whose address is this forward's port. Ports are reused, so a
    provider left over from an earlier job can share one (its key is another cluster's):
    those in ``disabled_providers`` are skipped, and of the rest the one that lists this
    model, then the one named for this cluster, comes first. It is read, never written or
    printed. ``None`` when OpenCode has no such provider; then the key is typed in the
    Assistant, or set as ``<CLUSTER>_API_KEY``.
    """
    base = Path(OPENCODE_DIR).expanduser()
    for name in ("opencode.jsonc", "opencode.json"):
        try:
            text = (base / name).read_text(encoding="utf-8")
            cfg = json.loads(re.sub(r"^\s*//.*$", "", text, flags=re.M))
        except (OSError, ValueError):
            continue
        off = set(cfg.get("disabled_providers") or [])
        found: list[tuple[int, str]] = []
        for table in ("providers", "provider"):
            for pid, prov in (cfg.get(table) or {}).items():
                if pid in off or not isinstance(prov, dict):
                    continue
                s = prov.get("settings") or prov.get("options") or {}
                m = re.match(r"^https?://(?:127\.0\.0\.1|localhost):(\d+)", str(s.get("baseURL")))
                if not (m and int(m.group(1)) == forward["local"] and s.get("apiKey")):
                    continue
                cluster = forward["cluster"]
                rank = (forward["model"] not in (prov.get("models") or {})) * 2 + (
                    not (pid == cluster or pid.startswith(cluster + "-"))
                )
                found.append((rank, str(s["apiKey"])))
        if found:
            return min(found, key=lambda f: f[0])[1]
    return None


def register_provider(
    name: str, base_url: str, *, key_env: str | None = None, fmt: str = "openai"
) -> None:
    """Name a server so that ``name:model`` reaches it.

    For an OpenAI-compatible server the library does not ship: a model on another port, a
    llama.cpp or vLLM behind a tunnel. ``key_env`` is the variable its key is read from
    (``None``: no key). A built-in provider or a cluster cannot be redefined. Held for
    this process; the caller keeps what must outlast it.
    """
    if not _PROVIDER_NAME.match(name):
        raise ValueError(f"{name!r}: a provider name is letters, digits, '_', '-' and '.'")
    if name in PROVIDERS or name in hpc_clusters():
        raise ValueError(f"{name!r} is a provider of its own; choose another name")
    if fmt not in ("openai", "anthropic"):
        raise ValueError("fmt is 'openai' or 'anthropic'")
    if not base_url.startswith(("http://", "https://")):
        raise ValueError(f"{base_url!r}: an address begins with http:// or https://")
    _CUSTOM[name] = (fmt, base_url.rstrip("/"), key_env)


def forget_provider(name: str) -> None:
    """Drop a server named with :func:`register_provider` (a built-in one stays)."""
    _CUSTOM.pop(name, None)


def custom_providers() -> dict[str, tuple[str, str, str | None]]:
    """The servers named in this process, a copy."""
    return dict(_CUSTOM)


def provider_spec(provider: str) -> tuple[str, str, str | None] | None:
    """``(format, base address, key variable)`` of a provider, or ``None`` if it is unknown.

    A cluster's address is empty: it is the forward's, found when the model is used.
    """
    if provider in PROVIDERS:
        return PROVIDERS[provider]
    if provider in _CUSTOM:
        return _CUSTOM[provider]
    if provider in hpc_clusters():
        return ("openai", "", f"{re.sub(r'[^A-Za-z0-9]', '_', provider).upper()}_API_KEY")
    return None


def known_providers() -> list[str]:
    """Every name a model can start with: built in, named by the analyst, or a cluster."""
    return list(dict.fromkeys([*PROVIDERS, *_CUSTOM, *hpc_clusters()]))


# -- tools ----------------------------------------------------------------------------
@dataclass
class Tool:
    """A function the model may call: its name, description and JSON schema."""

    name: str
    description: str
    schema: dict[str, Any]
    fn: Callable[..., Any]


def _json_type(hint: Any) -> dict[str, Any]:
    origin = typing.get_origin(hint)
    args = [a for a in typing.get_args(hint) if a is not type(None)]
    if origin in (typing.Union, UnionType) and len(args) == 1:
        return _json_type(args[0])
    if origin is list:
        return {"type": "array", "items": _json_type(args[0]) if args else {}}
    return {
        int: {"type": "integer"},
        float: {"type": "number"},
        bool: {"type": "boolean"},
        str: {"type": "string"},
    }.get(hint, {"type": "string"})


def as_tool(
    fn: Callable[..., Any], name: str | None = None, description: str | None = None
) -> Tool:
    """A :class:`Tool` from a function's signature and docstring."""
    hints = typing.get_type_hints(fn)
    props: dict[str, Any] = {}
    required: list[str] = []
    for p in inspect.signature(fn).parameters.values():
        if p.name in ("self", "args", "kwargs"):
            continue
        props[p.name] = _json_type(hints.get(p.name, str))
        if p.default is inspect.Parameter.empty:
            required.append(p.name)
    schema = {"type": "object", "properties": props, "required": required}
    return Tool(name or fn.__name__, inspect.cleandoc(description or fn.__doc__ or ""), schema, fn)


# -- messages -------------------------------------------------------------------------
@dataclass
class Call:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Reply:
    text: str
    calls: list[Call]
    usage: dict[str, int]
    raw: Any = None
    reasoning: str | None = None


class ChatModel(Protocol):
    name: str

    def chat(self, system: str, messages: list[dict[str, Any]], tools: list[Tool]) -> Reply: ...


def _zshrc_key(env: str, path: str = os.path.join("~", ".zshrc")) -> str | None:
    """The value of the last ``export ENV=...`` line of ``~/.zshrc``, as a shell would leave it.

    An app started from the Dock sees no shell's environment, so a key kept only in
    ``~/.zshrc`` is read from there. It is read, never written or printed.
    """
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


def ca_bundle() -> None:
    """Certificates for the provider's HTTPS where the OpenSSL bundled has none.

    A bundled app's OpenSSL looks for them at the path it was built with (a conda or
    Homebrew prefix on the build machine), which another Mac does not have; certifi's
    are installed with it. Nothing changes where the system's bundle exists or
    ``SSL_CERT_FILE`` is set, or where certifi is absent.
    """
    import ssl

    if os.environ.get("SSL_CERT_FILE") or os.path.exists(
        ssl.get_default_verify_paths().cafile or ""
    ):
        return
    try:
        import certifi
    except ImportError:
        return
    os.environ["SSL_CERT_FILE"] = certifi.where()


def is_loopback_url(url: str) -> bool:
    """True when *url* targets this machine's loopback interface (``localhost``,
    ``*.localhost``, ``127.0.0.0/8``, ``::1``, or IPv4-mapped loopback). An external
    HTTP proxy cannot reach a client's own loopback port, so local model servers and
    SSH forwards must connect directly even when ``HTTP_PROXY`` is set (cume
    2026-12-05)."""
    host = (urllib.parse.urlsplit(str(url)).hostname or "").rstrip(".").lower()
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return addr.is_loopback or (
        isinstance(addr, ipaddress.IPv6Address)
        and addr.ipv4_mapped is not None
        and addr.ipv4_mapped.is_loopback
    )


def open_url(req: Any, *, timeout: float) -> Any:
    """Open an HTTP(S) request, bypassing proxies only for loopback URLs.

    Remote URLs go through standard ``urllib.request.urlopen`` unchanged so corporate
    and system proxies keep applying where intended.
    """
    url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
    if is_loopback_url(url):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _post(
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 600.0,
    retries: int = 4,
) -> dict[str, Any]:
    if url.startswith("https://"):
        ca_bundle()
    data = json.dumps(body).encode("utf-8")
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            url, data=data, method="POST", headers={"Content-Type": "application/json", **headers}
        )
        try:
            with open_url(req, timeout=timeout) as r:
                out: dict[str, Any] = json.load(r)
                return out
        except urllib.error.HTTPError as e:
            text = e.read()[:600].decode("utf-8", "replace")
            # Too many requests, or the server's own trouble: wait and ask again.
            if e.code in (429, 500, 502, 503, 504, 529) and attempt < retries:
                time.sleep(min(60.0, 2.0 * 2**attempt))
                continue
            raise RuntimeError(f"{url}: HTTP {e.code}: {text}") from None
        except urllib.error.URLError as e:
            if attempt < retries:
                time.sleep(min(60.0, 2.0 * 2**attempt))
                continue
            raise RuntimeError(f"{url}: {e.reason}") from None
        except (TimeoutError, http.client.HTTPException, ConnectionError) as e:
            # Python 3.13 raises bare TimeoutError on socket read timeouts and
            # http.client.RemoteDisconnected / IncompleteRead on mid-stream drops,
            # neither of which subclasses URLError (cume commit 3cf7d4d).
            if attempt < retries:
                time.sleep(min(60.0, 2.0 * 2**attempt))
                continue
            raise RuntimeError(f"{url}: {e}") from None
    raise RuntimeError(f"{url}: no answer")  # pragma: no cover - the loop returns or raises


def _post_stream(
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    on_sse: Callable[[str, dict[str, Any]], None],
    timeout: float = 600.0,
    retries: int = 3,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any] | None:
    """Stream an SSE POST response, invoking ``on_sse(event, obj)`` for each parsed
    JSON data frame.

    A server that ignores ``stream: true`` and answers plain ``application/json`` is
    returned decoded, so the caller falls back to the non-streaming parser. Transient
    failures are retried only before any SSE frame has arrived: a retry after text has
    been shown would repeat it.
    """
    if url.startswith("https://"):
        ca_bundle()
    data = json.dumps(body).encode("utf-8")
    for attempt in range(retries + 1):
        if should_stop is not None and should_stop():
            return None
        req = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream, application/json",
                **headers,
            },
        )
        received_any = False
        try:
            with open_url(req, timeout=timeout) as r:
                ctype = str(r.headers.get("Content-Type") or "").lower()
                if "application/json" in ctype and "event-stream" not in ctype:
                    return json.load(r)
                event_name = ""
                for raw_line in r:
                    if should_stop is not None and should_stop():
                        return None
                    line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
                    if not line:
                        event_name = ""
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("event:"):
                        event_name = line[6:].strip()
                        continue
                    if line.startswith("data:"):
                        payload = line[5:].strip()
                        if not payload:
                            continue
                        if payload == "[DONE]":
                            return None
                        try:
                            obj = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(obj, dict):
                            received_any = True
                            on_sse(event_name, obj)
                return None
        except urllib.error.HTTPError as e:
            text = e.read()[:600].decode("utf-8", "replace")
            if not received_any and e.code in (429, 500, 502, 503, 504, 529) and attempt < retries:
                time.sleep(min(60.0, 2.0 * 2**attempt))
                continue
            raise RuntimeError(f"{url}: HTTP {e.code}: {text}") from None
        except urllib.error.URLError as e:
            if not received_any and attempt < retries:
                time.sleep(min(60.0, 2.0 * 2**attempt))
                continue
            raise RuntimeError(f"{url}: {e.reason}") from None
        except (TimeoutError, http.client.HTTPException, ConnectionError) as e:
            if not received_any and attempt < retries:
                time.sleep(min(60.0, 2.0 * 2**attempt))
                continue
            raise RuntimeError(f"{url}: {e}") from None
    return None


#: Anthropic's ``cache_control``, on the last block of each prefix worth keeping: the
#: tools, the system prompt, and the history a round carries. Without it every round of
#: a tool loop sends all of that again at the full price -- a full-automatic task
#: measured 160,874 input tokens to 6,530 output (median,
#: docs/benchmarks/assistant_auto_deepseek_after_2026-10-20.csv) -- where a cache read
#: is 0.1x the price and a write 1.25x. The OpenAI-compatible servers (OpenAI,
#: DeepSeek, Gemini) cache by themselves; the Anthropic API has to be told.
_CACHE = {"type": "ephemeral"}


def _cache_tools(tools: list[Tool]) -> list[dict[str, Any]]:
    """The tools as the API takes them, the last marked: the tools are the first part
    of the prefix, and a later round reads them back instead of buying them again."""
    out = [{"name": t.name, "description": t.description, "input_schema": t.schema} for t in tools]
    if out:
        out[-1] = dict(out[-1], cache_control=_CACHE)
    return out


def _cache_system(system: str) -> list[dict[str, Any]]:
    """The system prompt as the API takes a cached one: one text block, marked."""
    return [{"type": "text", "text": system, "cache_control": _CACHE}]


def _cache_last(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` with their last block marked, the end of the history this round
    sends: a later round reads everything up to it from the cache and pays only for
    what it adds."""
    out: list[dict[str, Any]] = [dict(m) for m in messages]
    if not out:
        return out
    raw = out[-1].get("content")
    if isinstance(raw, str):
        blocks: list[dict[str, Any]] = [{"type": "text", "text": raw}]
    elif isinstance(raw, list):
        blocks = [dict(b) for b in raw]
    else:
        blocks = []
    if blocks:
        blocks[-1] = dict(blocks[-1], cache_control=_CACHE)
    if raw is not None:
        out[-1]["content"] = blocks
    return out


def _input_tokens(usage: dict[str, Any]) -> int:
    """The round's input as the panel counts it: the uncached tokens, the cache's write
    and its read. ``input_tokens`` alone leaves the cached part out, and the count
    shown would fall as the cache starts to work (the CLI agents' path counts the same
    three, :mod:`normet.gui.assistant_cli`)."""
    return (
        int(usage.get("input_tokens") or 0)
        + int(usage.get("cache_creation_input_tokens") or 0)
        + int(usage.get("cache_read_input_tokens") or 0)
    )


class Model:
    """A model by name: ``"provider:model"`` (:data:`PROVIDERS`).

    The output budget defaults to 16384: a model that thinks first spends it on its
    thinking too, and a completion cut at a small budget comes back with no answer.
    A key not given is read from the provider's environment variable, then from an
    ``export`` line of ``~/.zshrc``. *effort* is the reasoning effort chosen for the
    model (:func:`reasoning_efforts`); ``None`` sends nothing and leaves the server's
    own default.
    """

    def __init__(
        self,
        name: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 16384,
        temperature: float | None = 0.0,
        effort: str | None = None,
    ) -> None:
        provider, _, model = name.partition(":")
        spec = provider_spec(provider)
        if spec is None or not model:
            raise ValueError(
                "name a model as provider:model, the provider one of "
                + ", ".join(known_providers())
            )
        self.format, url, key_env = spec
        self.key = (
            api_key
            if api_key is not None
            else ((os.environ.get(key_env) or _zshrc_key(key_env)) if key_env else None)
        )
        if provider not in PROVIDERS and provider not in _CUSTOM and not base_url:
            # A model hpc-agent forwards: its port is the registry's now, its full name the
            # server's. The key may sit in OpenCode's config, where hpc-agent put it.
            fwd = hpc_forward(provider, model)
            model, url = fwd["model"], f"http://127.0.0.1:{fwd['local']}/v1"
            name = f"{provider}:{model}"
            if not self.key:
                self.key = hpc_key(fwd)
        elif key_env and not self.key:
            raise RuntimeError(f"{name}: no key -- set {key_env}, or store one in the Assistant")
        self.name, self.model = name, model
        self.base_url = (base_url or url).rstrip("/")
        self.max_tokens, self.temperature = max_tokens, temperature
        #: The reasoning effort chosen for this model (None: the server's own, nothing
        #: sent); a provider's own values are in :data:`REASONING_EFFORTS`.
        self.effort = effort or None

    # The loop keeps messages in a neutral form; each adapter writes its own.
    def chat(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[Tool],
        *,
        on_text: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Reply:
        """One round with the model.

        Streaming is chosen when a callback is given: ``on_text`` receives each text
        chunk and ``on_reasoning`` each thinking chunk, and ``should_stop`` is read at
        every SSE frame so a Stop ends the read without waiting for the answer. With
        no callback the request and reply are the non-streaming ones, exactly as
        before, so a caller that does not show text as it arrives pays nothing.
        """
        streaming = on_text is not None or on_reasoning is not None
        if self.format == "anthropic":
            if streaming:
                return self._anthropic_stream(
                    system,
                    messages,
                    tools,
                    on_text=on_text,
                    on_reasoning=on_reasoning,
                    should_stop=should_stop,
                )
            return self._anthropic(system, messages, tools)
        if streaming:
            return self._openai_stream(
                system,
                messages,
                tools,
                on_text=on_text,
                on_reasoning=on_reasoning,
                should_stop=should_stop,
            )
        return self._openai(system, messages, tools)

    def _anthropic_body(
        self, system: str, messages: list[dict[str, Any]], tools: list[Tool]
    ) -> dict[str, Any]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "user":
                imgs = m.get("images") or []
                if imgs:
                    blocks: list[dict[str, Any]] = (
                        [{"type": "text", "text": m["content"]}] if m.get("content") else []
                    )
                    for img in imgs:
                        mt, b64 = _image_spec(img)
                        if b64:
                            blocks.append(
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": mt,
                                        "data": b64,
                                    },
                                }
                            )
                    out.append({"role": "user", "content": blocks or m["content"]})
                else:
                    out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                content: list[dict[str, Any]] = (
                    [{"type": "text", "text": m["text"]}] if m["text"] else []
                )
                content += [
                    {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                    for c in m["calls"]
                ]
                out.append({"role": "assistant", "content": content})
            else:  # tool results, one user turn
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": r["id"],
                                "content": _anthropic_content(r),
                                "is_error": r.get("error", False),
                            }
                            for r in m["results"]
                        ],
                    }
                )
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": _cache_system(system),
            "messages": _cache_last(out),
        }
        if tools:
            body["tools"] = _cache_tools(tools)
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.effort:
            body["output_config"] = {"effort": self.effort}
        return body

    @staticmethod
    def _parse_anthropic_response(r: dict[str, Any]) -> Reply:
        text = "".join(b.get("text", "") for b in r["content"] if b["type"] == "text")
        thinking = (
            "\n".join(
                b.get("thinking", "")
                for b in r["content"]
                if b["type"] == "thinking" and b.get("thinking")
            )
            or None
        )
        calls = [
            Call(b["id"], b["name"], b.get("input") or {})
            for b in r["content"]
            if b["type"] == "tool_use"
        ]
        u = r.get("usage") or {}
        reply = Reply(
            text, calls, {"input": _input_tokens(u), "output": u.get("output_tokens", 0)}, r
        )
        reply.reasoning = thinking
        return reply

    def _anthropic(self, system: str, messages: list[dict[str, Any]], tools: list[Tool]) -> Reply:
        body = self._anthropic_body(system, messages, tools)
        r = _post(
            self.base_url + "/v1/messages",
            body,
            {"x-api-key": self.key or "", "anthropic-version": "2023-06-01"},
        )
        return self._parse_anthropic_response(r)

    def _anthropic_stream(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[Tool],
        *,
        on_text: Callable[[str], None] | None,
        on_reasoning: Callable[[str], None] | None,
        should_stop: Callable[[], bool] | None,
    ) -> Reply:
        body = dict(self._anthropic_body(system, messages, tools), stream=True)
        headers = {"x-api-key": self.key or "", "anthropic-version": "2023-06-01"}
        text_parts: list[str] = []
        think_parts: list[str] = []
        blocks: dict[int, dict[str, Any]] = {}
        usage = {"input": 0, "output": 0}
        stop_reason = ""

        def on_sse(ev: str, obj: dict[str, Any]) -> None:
            nonlocal stop_reason
            kind = obj.get("type") or ev
            if kind == "message_start":
                u = (obj.get("message") or {}).get("usage") or {}
                usage["input"] = _input_tokens(u)
                if u.get("output_tokens"):
                    usage["output"] = int(u["output_tokens"])
            elif kind == "content_block_start":
                idx = int(obj.get("index", len(blocks)))
                cb = obj.get("content_block") or {}
                blocks[idx] = {
                    "type": cb.get("type"),
                    "id": cb.get("id", ""),
                    "name": cb.get("name", ""),
                    "input": cb.get("input") if isinstance(cb.get("input"), dict) else None,
                    "json_parts": [],
                }
            elif kind == "content_block_delta":
                idx = int(obj.get("index", 0))
                delta = obj.get("delta") or {}
                dtype = delta.get("type")
                if dtype == "text_delta":
                    chunk = str(delta.get("text") or "")
                    if chunk:
                        text_parts.append(chunk)
                        if on_text is not None:
                            on_text(chunk)
                elif dtype == "thinking_delta":
                    chunk = str(delta.get("thinking") or "")
                    if chunk:
                        think_parts.append(chunk)
                        if on_reasoning is not None:
                            on_reasoning(chunk)
                elif dtype == "input_json_delta":
                    part = str(delta.get("partial_json") or "")
                    if part and idx in blocks:
                        blocks[idx]["json_parts"].append(part)
            elif kind == "message_delta":
                delta = obj.get("delta") or {}
                if delta.get("stop_reason"):
                    stop_reason = str(delta["stop_reason"])
                u = obj.get("usage") or {}
                if u.get("output_tokens"):
                    usage["output"] = int(u["output_tokens"])

        fallback = _post_stream(
            self.base_url + "/v1/messages",
            body,
            headers,
            on_sse,
            should_stop=should_stop,
        )
        if fallback is not None:
            reply = self._parse_anthropic_response(fallback)
            if reply.reasoning and on_reasoning is not None:
                on_reasoning(reply.reasoning)
            if reply.text and on_text is not None:
                on_text(reply.text)
            return reply
        calls: list[Call] = []
        for idx in sorted(blocks):
            b = blocks[idx]
            if b.get("type") != "tool_use":
                continue
            raw_json = "".join(b["json_parts"]).strip()
            if raw_json:
                try:
                    args = json.loads(raw_json)
                except json.JSONDecodeError:
                    args = {"_unparsed": raw_json}
            else:
                args = b["input"] or {}
            calls.append(Call(b["id"], b["name"], args))
        reply = Reply("".join(text_parts), calls, usage, {"stop_reason": stop_reason})
        reply.reasoning = "".join(think_parts) or None
        return reply

    def _openai_body(
        self, system: str, messages: list[dict[str, Any]], tools: list[Tool]
    ) -> dict[str, Any]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "user":
                imgs = m.get("images") or []
                if imgs:
                    parts: list[dict[str, Any]] = (
                        [{"type": "text", "text": m["content"]}] if m.get("content") else []
                    )
                    for img in imgs:
                        mt, b64 = _image_spec(img)
                        if b64:
                            parts.append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:{mt};base64,{b64}"},
                                }
                            )
                    out.append({"role": "user", "content": parts or m["content"]})
                else:
                    out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m["text"] or None}
                if m["calls"]:
                    msg["tool_calls"] = [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                        }
                        for c in m["calls"]
                    ]
                if m.get("reasoning"):  # DeepSeek's thinking, sent back
                    msg["reasoning_content"] = m["reasoning"]
                out.append(msg)
            else:
                images: list[Any] = []
                for r in m["results"]:
                    out.append({"role": "tool", "tool_call_id": r["id"], "content": r["text"]})
                    images += r.get("images") or []
                if images:  # a tool message holds no image
                    img_parts: list[dict[str, Any]] = [
                        {"type": "text", "text": "The figure(s) the tool returned:"}
                    ]
                    for img in images:
                        mt, b64 = _image_spec(img)
                        if b64:
                            img_parts.append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:{mt};base64,{b64}"},
                                }
                            )
                    out.append({"role": "user", "content": img_parts})
        body: dict[str, Any] = {
            "model": self.model,
            "messages": out,
            "max_tokens": self.max_tokens,
        }
        if tools:
            # vLLM / SGLang reject an empty `"tools": []` array with HTTP 400.
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.schema,
                    },
                }
                for t in tools
            ]
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.effort:
            body["reasoning_effort"] = self.effort
        return body

    @staticmethod
    def _parse_openai_response(r: dict[str, Any]) -> Reply:
        msg = r["choices"][0]["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {"_unparsed": c["function"].get("arguments")}
            calls.append(Call(c["id"], c["function"]["name"], args))
        u = r.get("usage") or {}
        reply = Reply(
            msg.get("content") or "",
            calls,
            {"input": u.get("prompt_tokens", 0), "output": u.get("completion_tokens", 0)},
            r,
        )
        # DeepSeek's API returns thinking under `reasoning_content`; vLLM / SGLang
        # (e.g. hpc-agent forwards) often return it under `reasoning` (2026-12-05).
        reply.reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        return reply

    def _openai(self, system: str, messages: list[dict[str, Any]], tools: list[Tool]) -> Reply:
        body = self._openai_body(system, messages, tools)
        headers = {"Authorization": "Bearer " + self.key} if self.key else {}
        r = _post(self.base_url + "/chat/completions", body, headers)
        return self._parse_openai_response(r)

    def _openai_stream(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[Tool],
        *,
        on_text: Callable[[str], None] | None,
        on_reasoning: Callable[[str], None] | None,
        should_stop: Callable[[], bool] | None,
    ) -> Reply:
        base_body = self._openai_body(system, messages, tools)
        headers = {"Authorization": "Bearer " + self.key} if self.key else {}
        url = self.base_url + "/chat/completions"

        def run_once(include_usage: bool) -> Reply:
            body = dict(base_body, stream=True)
            if include_usage:
                body["stream_options"] = {"include_usage": True}
            text_parts: list[str] = []
            think_parts: list[str] = []
            call_acc: dict[int, dict[str, Any]] = {}
            usage = {"input": 0, "output": 0}
            finish_reason = ""

            def on_sse(_ev: str, obj: dict[str, Any]) -> None:
                nonlocal finish_reason
                u = obj.get("usage")
                if isinstance(u, dict):
                    usage["input"] = int(u.get("prompt_tokens", usage["input"]) or 0)
                    usage["output"] = int(u.get("completion_tokens", usage["output"]) or 0)
                choices = obj.get("choices")
                if not isinstance(choices, list) or not choices:
                    return
                ch = choices[0] if isinstance(choices[0], dict) else {}
                if ch.get("finish_reason"):
                    finish_reason = str(ch["finish_reason"])
                delta = ch.get("delta") or {}
                if not isinstance(delta, dict):
                    return
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                if rc:
                    chunk = str(rc)
                    think_parts.append(chunk)
                    if on_reasoning is not None:
                        on_reasoning(chunk)
                content = delta.get("content")
                if content:
                    chunk = str(content)
                    text_parts.append(chunk)
                    if on_text is not None:
                        on_text(chunk)
                for tc in delta.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    idx = int(tc.get("index", len(call_acc)))
                    slot = call_acc.setdefault(idx, {"id": "", "name": "", "args": []})
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["args"].append(str(fn["arguments"]))

            fallback = _post_stream(url, body, headers, on_sse, should_stop=should_stop)
            if fallback is not None:
                reply = self._parse_openai_response(fallback)
                if reply.reasoning and on_reasoning is not None:
                    on_reasoning(reply.reasoning)
                if reply.text and on_text is not None:
                    on_text(reply.text)
                return reply

            calls: list[Call] = []
            for idx in sorted(call_acc):
                slot = call_acc[idx]
                raw_args = "".join(slot["args"])
                try:
                    args = json.loads(raw_args or "{}")
                except json.JSONDecodeError:
                    args = {"_unparsed": raw_args}
                cid = slot["id"] or f"call_{idx}"
                calls.append(Call(cid, slot["name"], args))
            reply = Reply(
                "".join(text_parts),
                calls,
                usage,
                {"choices": [{"finish_reason": finish_reason}]},
            )
            reply.reasoning = "".join(think_parts) or None
            return reply

        try:
            return run_once(include_usage=True)
        except RuntimeError as exc:
            # A server that does not know `stream_options` says so in an HTTP 400;
            # usage is then not streamed and the round asks again without it.
            if "HTTP 400" in str(exc) and "stream_options" in str(exc):
                return run_once(include_usage=False)
            raise


def _image_spec(item: Any) -> tuple[str, str]:
    """Normalize an image entry (raw base64 PNG, data URL, or dict) to (media_type, b64)."""
    if isinstance(item, dict):
        mt = str(item.get("media_type") or item.get("mime") or "image/png").strip() or "image/png"
        raw = str(item.get("data") or item.get("data_url") or "").strip()
        if raw.startswith("data:") and ";base64," in raw:
            head, _, b64 = raw.partition(";base64,")
            return head[5:] or mt, b64
        return mt, raw
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        a, b = str(item[0]), str(item[1])
        return (a, b) if a.startswith("image/") else (b, a)
    s = str(item or "").strip()
    if s.startswith("data:") and ";base64," in s:
        head, _, b64 = s.partition(";base64,")
        return head[5:] or "image/png", b64
    return "image/png", s


def _anthropic_content(r: dict[str, Any]) -> Any:
    """A tool result's content: its text, then any figure it returned as image blocks."""
    images = r.get("images") or []
    if not images:
        return r["text"]
    parts: list[dict[str, Any]] = [{"type": "text", "text": r["text"]}]
    for img in images:
        mt, b64 = _image_spec(img)
        if b64:
            parts.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": mt, "data": b64},
                }
            )
    return parts


class FakeModel:
    """A scripted policy, ``policy(messages, tools) -> Reply``: free and the same
    every time, for tests."""

    def __init__(
        self, policy: Callable[[list[dict[str, Any]], list[Tool]], Reply], name: str = "fake"
    ) -> None:
        self.policy, self.name = policy, name

    def chat(self, system: str, messages: list[dict[str, Any]], tools: list[Tool]) -> Reply:
        return self.policy(messages, tools)


@dataclass
class ContextPolicy:
    """What the model's payload carries of the older rounds.

    A long chat otherwise carries every full reading to every round -- the largest
    thing it spends. Rounds older than *keep* have their tool results folded to a
    head line of 160 characters (a fresh reading is one call of the same tool away)
    and their reasoning left out; the latest whole, unfailed result of each *pinned*
    reading stays whole however old, the evidence the set-up, the fit and the
    interpretation stand on. The messages themselves keep every full reading; only
    the payload the model gets is shaped.
    """

    FOLDED = " ... [the head of an earlier reading; call the same tool once more for the whole]"

    keep: int = 2
    pinned: tuple[str, ...] = ()
    reset_on_tools: tuple[str, ...] = ()

    def prepare(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """*messages* as the next call gets it: the older rounds shaped as the policy
        says, the rest as they stand."""
        kept: int | None = None
        rounds = 0
        for i in range(len(messages) - 1, -1, -1):
            if messages[i]["role"] == "assistant":
                rounds += 1
                if rounds > self.keep:
                    kept = i
                    break
        if kept is None:
            return messages
        pinned_ids = self._pinned_ids(messages) if self.pinned else set()
        out: list[dict[str, Any]] = []
        for pos, m in enumerate(messages):
            if pos >= kept:
                out.append(m)
            elif m["role"] == "assistant":
                out.append({k: v for k, v in m.items() if k != "reasoning"})
            elif m["role"] == "tool":
                results = []
                for r in m.get("results", []):
                    r = dict(r)
                    t = r.get("text") or ""
                    if len(t) > len(self.FOLDED) + 60 and r.get("id") not in pinned_ids:
                        r["text"] = t[:160].rstrip() + self.FOLDED
                    # A figure is one call of view_figure away; keep token use bounded.
                    if r.get("images"):
                        r["images"] = []
                    results.append(r)
                out.append({"role": "tool", "results": results})
            elif m["role"] == "user" and m.get("images"):
                n_img = len(m["images"])
                trimmed = dict(m)
                trimmed.pop("images", None)
                note = f"\n[{n_img} earlier attached image(s) omitted]"
                trimmed["content"] = str(trimmed.get("content") or "") + note
                out.append(trimmed)
            else:
                out.append(dict(m))
        return out

    def _pinned_ids(self, messages: list[dict[str, Any]]) -> set[str]:
        """The ids of the results kept whole however old: the latest of each pinned
        reading, the one that did not fail. When ``reset_on_tools`` is configured, any
        successful run-producing tool call establishes a fresh epoch so pinned outputs
        from superseded runs are automatically folded."""
        name_of: dict[str, str] = {}
        for m in messages:
            if m["role"] == "assistant":
                for c in m.get("calls") or []:
                    cid = c.get("id") if isinstance(c, dict) else getattr(c, "id", None)
                    name = c.get("name") if isinstance(c, dict) else getattr(c, "name", "")
                    name_of[str(cid)] = str(name)
        reset_set = set(self.reset_on_tools)
        latest: dict[str, str] = {}
        for m in messages:
            if m["role"] == "tool":
                for r in m.get("results", []):
                    if r.get("error"):
                        continue
                    rid = str(r.get("id"))
                    name = name_of.get(rid)
                    if name in reset_set:
                        # A new run superseded earlier run-scoped pinned diagnostics.
                        latest = {k: v for k, v in latest.items() if k == "inspect_data"}
                    if name in self.pinned:
                        latest[name] = rid
        return set(latest.values())


#: What the payload keeps whole: the readings an analysis stands on.
DEFAULT_CONTEXT = ContextPolicy(
    pinned=("inspect_data", "model_fit", "normalised", "decomposition", "results")
)


@dataclass
class Turn:
    """What one message of the user's came to: the events, the tokens spent and
    why the model stopped."""

    events: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0})
    stopped: str = ""


def converse(
    model: ChatModel,
    tools: list[Tool],
    system: str,
    messages: list[dict[str, Any]],
    *,
    max_turns: int = 25,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    stop: threading.Event | None = None,
    context: ContextPolicy | None = DEFAULT_CONTEXT,
) -> Turn:
    """Carry the conversation in *messages* on until the model answers without a
    tool call, *stop* is set, or *max_turns* model calls have been made.

    *messages* is extended in place: the model's turns and the tools' results
    are appended to it, so the next message of the user's continues it. Each
    event -- ``{"type": "model", "text", "calls"}`` or ``{"type": "tool", "name",
    "arguments", "output", "error"}`` -- is passed to *on_event* as it happens.

    *context* shapes what the model is sent of the older rounds (see
    :class:`ContextPolicy`; the default folds them, ``None`` sends all); *messages*
    itself keeps every full reading.
    """
    turn = Turn()
    by_name = {t.name: t for t in tools}

    def event(e: dict[str, Any]) -> None:
        turn.events.append(e)
        if on_event:
            on_event(e)

    for _ in range(max_turns):
        if stop is not None and stop.is_set():
            turn.stopped = "stopped"
            return turn
        payload = context.prepare(messages) if context else messages
        reply = model.chat(system, payload, tools)
        for k in ("input", "output"):
            turn.usage[k] += int(reply.usage.get(k, 0) or 0)
        event(
            {
                "type": "model",
                "text": reply.text,
                "calls": [{"name": c.name, "arguments": c.arguments} for c in reply.calls],
            }
        )
        messages.append(
            {
                "role": "assistant",
                "text": reply.text,
                "calls": reply.calls,
                "reasoning": reply.reasoning,
            }
        )
        if not reply.calls:
            turn.stopped = "answered"
            return turn
        results = []
        for c in reply.calls:
            t = by_name.get(c.name)
            error = False
            if stop is not None and stop.is_set():
                text, error = "stopped by the user before this call ran", True
            elif t is None:
                text, error = f"no tool {c.name!r}; the tools are {', '.join(by_name)}", True
            else:
                try:
                    text = str(t.fn(**c.arguments))
                except Exception as exc:  # noqa: BLE001 -- told to the model
                    text, error = f"{type(exc).__name__}: {exc}", True
            event(
                {
                    "type": "tool",
                    "name": c.name,
                    "arguments": c.arguments,
                    "output": text,
                    "error": error,
                }
            )
            results.append({"id": c.id, "text": text, "error": error})
        messages.append({"role": "tool", "results": results})
    turn.stopped = "turns"
    # Every provider wants the turns to alternate: the model has the last word.
    messages.append({"role": "assistant", "text": "(stopped: too many steps)", "calls": []})
    return turn
