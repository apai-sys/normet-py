"""LLM adapters (Anthropic Messages, OpenAI-compatible, HPC forwards, FakeModel) and tool loop."""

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
    "ollama": ("openai", "http://localhost:11434/v1", None),
}
HPC_FORWARDS = "~/.config/hpc-agent/forwards.json"
OPENCODE_DIR = "~/.config/opencode"
HPC_CLUSTERS = ("csf3", "bede")
_CUSTOM: dict[str, tuple[str, str, str | None]] = {}
_PROVIDER_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_CACHE = {"type": "ephemeral"}
_RETRY_CODES = (429, 500, 502, 503, 504, 529)
REASONING_EFFORTS: dict[str, tuple[str, ...]] = {
    "anthropic": ("low", "medium", "high", "xhigh", "max"),
    "openai": ("low", "medium", "high"),
    "gemini": ("low", "medium", "high"),
    "deepseek": ("low", "high", "xhigh", "max"),
    "lmstudio": ("low", "medium", "high"),
    "ollama": ("low", "medium", "high"),
}


def reasoning_efforts(provider: str, model: str) -> tuple[str, ...]:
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
    try:
        data = json.loads(
            Path(path or os.environ.get("NORMET_HPC_FORWARDS") or HPC_FORWARDS)
            .expanduser()
            .read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return []
    out: list[dict[str, Any]] = []
    for e in data if isinstance(data, list) else []:
        try:
            entry = {
                **e,
                "cluster": str(e["cluster"]),
                "model": str(e["model"]),
                "local": int(e["local"]),
            }
        except (KeyError, TypeError, ValueError):
            continue
        if not alive_only or _listening(entry["local"]):
            out.append(entry)
    return out


def hpc_clusters(path: str | None = None) -> tuple[str, ...]:
    return tuple(dict.fromkeys([*HPC_CLUSTERS, *(f["cluster"] for f in hpc_forwards(path))]))


def hpc_models(path: str | None = None) -> list[str]:
    return [f"{f['cluster']}:{f['model']}" for f in hpc_forwards(path, alive_only=True)]


def hpc_forward(cluster: str, model: str, path: str | None = None) -> dict[str, Any]:
    mine = [f for f in hpc_forwards(path) if f["cluster"] == cluster]
    if not mine:
        raise RuntimeError(
            f"{cluster}:{model}: hpc-agent forwards no model from {cluster} -- start one (hpc-agent --cluster {cluster} start) and use Forward models in its app"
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
    return ([f for f in hits if _listening(f["local"])] or hits)[0]


def hpc_key(forward: dict[str, Any]) -> str | None:
    base = Path(OPENCODE_DIR).expanduser()
    for name in ("opencode.jsonc", "opencode.json"):
        try:
            cfg = json.loads(
                re.sub(r"^\s*//.*$", "", (base / name).read_text(encoding="utf-8"), flags=re.M)
            )
        except (OSError, ValueError):
            continue
        off, found = set(cfg.get("disabled_providers") or []), []
        for table in ("providers", "provider"):
            for pid, prov in (cfg.get(table) or {}).items():
                if pid in off or not isinstance(prov, dict):
                    continue
                s = prov.get("settings") or prov.get("options") or {}
                m = re.match(r"^https?://(?:127\.0\.0\.1|localhost):(\d+)", str(s.get("baseURL")))
                if m and int(m.group(1)) == forward["local"] and s.get("apiKey"):
                    c = forward["cluster"]
                    found.append(
                        (
                            (forward["model"] not in (prov.get("models") or {})) * 2
                            + (not (pid == c or pid.startswith(c + "-"))),
                            str(s["apiKey"]),
                        )
                    )
        if found:
            return min(found, key=lambda f: f[0])[1]
    return None


def register_provider(
    name: str, base_url: str, *, key_env: str | None = None, fmt: str = "openai"
) -> None:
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
    _CUSTOM.pop(name, None)


def custom_providers() -> dict[str, tuple[str, str, str | None]]:
    return dict(_CUSTOM)


def provider_spec(provider: str) -> tuple[str, str, str | None] | None:
    if provider in PROVIDERS:
        return PROVIDERS[provider]
    if provider in _CUSTOM:
        return _CUSTOM[provider]
    if provider in hpc_clusters():
        return ("openai", "", f"{re.sub(r'[^A-Za-z0-9]', '_', provider).upper()}_API_KEY")
    return None


def known_providers() -> list[str]:
    return list(dict.fromkeys([*PROVIDERS, *_CUSTOM, *hpc_clusters()]))


@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    fn: Callable[..., Any]


def _json_type(hint: Any) -> dict[str, Any]:
    origin, args = (
        typing.get_origin(hint),
        [a for a in typing.get_args(hint) if a is not type(None)],
    )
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
    hints, props, required = typing.get_type_hints(fn), {}, []
    for p in inspect.signature(fn).parameters.values():
        if p.name not in ("self", "args", "kwargs"):
            props[p.name] = _json_type(hints.get(p.name, str))
            if p.default is inspect.Parameter.empty:
                required.append(p.name)
    return Tool(
        name or fn.__name__,
        inspect.cleandoc(description or fn.__doc__ or ""),
        {"type": "object", "properties": props, "required": required},
        fn,
    )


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
    try:
        lines = Path(path).expanduser().read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    pat, value = re.compile(rf"\s*export\s+{re.escape(env)}=(\S+)\s*(#.*)?$"), None
    for line in lines:
        if m := pat.match(line):
            value = m.group(1).strip().strip("'\"")
    return value or None


def ca_bundle() -> None:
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
    url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
    return (
        urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)
        if is_loopback_url(url)
        else urllib.request.urlopen(req, timeout=timeout)
    )


def _retry_or_raise(
    url: str, exc: Exception, attempt: int, retries: int, *, can_retry: bool = True
) -> None:
    if isinstance(exc, urllib.error.HTTPError):
        text = exc.read()[:600].decode("utf-8", "replace")
        if can_retry and exc.code in _RETRY_CODES and attempt < retries:
            time.sleep(min(60.0, 2.0 * 2**attempt))
            return
        raise RuntimeError(f"{url}: HTTP {exc.code}: {text}") from None
    if can_retry and attempt < retries:
        time.sleep(min(60.0, 2.0 * 2**attempt))
        return
    raise RuntimeError(
        f"{url}: {exc.reason if isinstance(exc, urllib.error.URLError) else exc}"
    ) from None


def _post(
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 600.0,
    retries: int = 4,
) -> dict[str, Any]:
    if url.startswith("https://"):
        ca_bundle()
    data, hdrs = json.dumps(body).encode("utf-8"), {"Content-Type": "application/json", **headers}
    for attempt in range(retries + 1):
        try:
            with open_url(
                urllib.request.Request(url, data=data, method="POST", headers=hdrs), timeout=timeout
            ) as r:
                out: dict[str, Any] = json.load(r)
                return out
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            http.client.HTTPException,
            ConnectionError,
        ) as exc:
            _retry_or_raise(url, exc, attempt, retries)
    raise RuntimeError(f"{url}: no answer")  # pragma: no cover


def _post_stream(
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    on_sse: Callable[[str, dict[str, Any]], None],
    timeout: float = 600.0,
    retries: int = 3,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any] | None:
    if url.startswith("https://"):
        ca_bundle()
    data, hdrs = (
        json.dumps(body).encode("utf-8"),
        {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
            **headers,
        },
    )
    for attempt in range(retries + 1):
        if should_stop is not None and should_stop():
            return None
        received_any = False
        try:
            with open_url(
                urllib.request.Request(url, data=data, method="POST", headers=hdrs), timeout=timeout
            ) as r:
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
                    elif line.startswith("event:"):
                        event_name = line[6:].strip()
                    elif line.startswith("data:"):
                        if (payload := line[5:].strip()) == "[DONE]":
                            return None
                        if payload:
                            try:
                                obj = json.loads(payload)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(obj, dict):
                                received_any = True
                                on_sse(event_name, obj)
                return None
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            http.client.HTTPException,
            ConnectionError,
        ) as exc:
            _retry_or_raise(url, exc, attempt, retries, can_retry=not received_any)
    return None


def _cache_tools(tools: list[Tool]) -> list[dict[str, Any]]:
    out = [{"name": t.name, "description": t.description, "input_schema": t.schema} for t in tools]
    if out:
        out[-1] = {**out[-1], "cache_control": _CACHE}
    return out


def _cache_system(system: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": system, "cache_control": _CACHE}]


def _cache_last(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = [dict(m) for m in messages]
    if not out or (raw := out[-1].get("content")) is None:
        return out
    blocks: list[dict[str, Any]] = (
        [{"type": "text", "text": raw}]
        if isinstance(raw, str)
        else ([dict(b) for b in raw] if isinstance(raw, list) else [])
    )
    if blocks:
        blocks[-1] = {**blocks[-1], "cache_control": _CACHE}
    out[-1]["content"] = blocks
    return out


def _input_tokens(usage: dict[str, Any]) -> int:
    return sum(
        int(usage.get(k) or 0)
        for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )


def _image_spec(item: Any) -> tuple[str, str]:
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


def _img_blocks(images: list[Any], fmt: str) -> list[dict[str, Any]]:
    return [
        (
            {"type": "image", "source": {"type": "base64", "media_type": mt, "data": b64}}
            if fmt == "anthropic"
            else {"type": "image_url", "image_url": {"url": f"data:{mt};base64,{b64}"}}
        )
        for img in images
        for mt, b64 in [_image_spec(img)]
        if b64
    ]


def _user_msg(m: dict[str, Any], fmt: str) -> dict[str, Any]:
    if not (imgs := m.get("images") or []):
        return {"role": "user", "content": m["content"]}
    blocks = ([{"type": "text", "text": m["content"]}] if m.get("content") else []) + _img_blocks(
        imgs, fmt
    )
    return {"role": "user", "content": blocks or m["content"]}


def _parse_json_args(raw: str, default: Any = None) -> dict[str, Any]:
    if not raw:
        return default if isinstance(default, dict) else {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"_unparsed": raw}


def _emit_reply(
    reply: Reply, on_text: Callable[[str], None] | None, on_reasoning: Callable[[str], None] | None
) -> Reply:
    if reply.reasoning and on_reasoning is not None:
        on_reasoning(reply.reasoning)
    if reply.text and on_text is not None:
        on_text(reply.text)
    return reply


class Model:
    """A model by name: ``provider:model`` (:data:`PROVIDERS`)."""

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
            fwd = hpc_forward(provider, model)
            model, url, name, self.key = (
                fwd["model"],
                f"http://127.0.0.1:{fwd['local']}/v1",
                f"{provider}:{fwd['model']}",
                self.key or hpc_key(fwd),
            )
        elif key_env and not self.key:
            raise RuntimeError(f"{name}: no key -- set {key_env}, or store one in the Assistant")
        self.name, self.model, self.base_url = name, model, (base_url or url).rstrip("/")
        self.max_tokens, self.temperature, self.effort = max_tokens, temperature, effort or None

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
        streaming = on_text is not None or on_reasoning is not None
        if self.format == "anthropic":
            return (
                self._anthropic_stream(
                    system,
                    messages,
                    tools,
                    on_text=on_text,
                    on_reasoning=on_reasoning,
                    should_stop=should_stop,
                )
                if streaming
                else self._anthropic(system, messages, tools)
            )
        return (
            self._openai_stream(
                system,
                messages,
                tools,
                on_text=on_text,
                on_reasoning=on_reasoning,
                should_stop=should_stop,
            )
            if streaming
            else self._openai(system, messages, tools)
        )

    def _anthropic_body(
        self, system: str, messages: list[dict[str, Any]], tools: list[Tool]
    ) -> dict[str, Any]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "user":
                out.append(_user_msg(m, "anthropic"))
            elif m["role"] == "assistant":
                out.append(
                    {
                        "role": "assistant",
                        "content": ([{"type": "text", "text": m["text"]}] if m["text"] else [])
                        + [
                            {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                            for c in m["calls"]
                        ],
                    }
                )
            else:
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": r["id"],
                                "content": (
                                    [
                                        {"type": "text", "text": r["text"]},
                                        *_img_blocks(r["images"], "anthropic"),
                                    ]
                                    if r.get("images")
                                    else r["text"]
                                ),
                                "is_error": r.get("error", False),
                            }
                            for r in m["results"]
                        ],
                    }
                )
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": _cache_system(system),
            "messages": _cache_last(out),
            **({"tools": _cache_tools(tools)} if tools else {}),
            **({"temperature": self.temperature} if self.temperature is not None else {}),
            **({"output_config": {"effort": self.effort}} if self.effort else {}),
        }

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
        return Reply(
            text,
            calls,
            {"input": _input_tokens(u), "output": u.get("output_tokens", 0)},
            r,
            thinking,
        )

    def _anthropic(self, system: str, messages: list[dict[str, Any]], tools: list[Tool]) -> Reply:
        return self._parse_anthropic_response(
            _post(
                self.base_url + "/v1/messages",
                self._anthropic_body(system, messages, tools),
                {"x-api-key": self.key or "", "anthropic-version": "2023-06-01"},
            )
        )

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
        blocks: dict[int, dict[str, Any]]
        text_parts, think_parts, blocks, usage, stop_reason = (
            [],
            [],
            {},
            {"input": 0, "output": 0},
            "",
        )

        def on_sse(ev: str, obj: dict[str, Any]) -> None:
            nonlocal stop_reason
            kind = obj.get("type") or ev
            if kind == "message_start":
                u = (obj.get("message") or {}).get("usage") or {}
                usage["input"] = _input_tokens(u)
                if u.get("output_tokens"):
                    usage["output"] = int(u["output_tokens"])
            elif kind == "content_block_start":
                cb = obj.get("content_block") or {}
                blocks[int(obj.get("index", len(blocks)))] = {
                    "type": cb.get("type"),
                    "id": cb.get("id", ""),
                    "name": cb.get("name", ""),
                    "input": cb.get("input") if isinstance(cb.get("input"), dict) else None,
                    "json_parts": [],
                }
            elif kind == "content_block_delta":
                idx, delta = int(obj.get("index", 0)), obj.get("delta") or {}
                dtype = delta.get("type")
                if dtype == "text_delta" and (chunk := str(delta.get("text") or "")):
                    text_parts.append(chunk)
                    if on_text is not None:
                        on_text(chunk)
                elif dtype == "thinking_delta" and (chunk := str(delta.get("thinking") or "")):
                    think_parts.append(chunk)
                    if on_reasoning is not None:
                        on_reasoning(chunk)
                elif (
                    dtype == "input_json_delta"
                    and (part := str(delta.get("partial_json") or ""))
                    and idx in blocks
                ):
                    blocks[idx]["json_parts"].append(part)
            elif kind == "message_delta":
                delta, u = obj.get("delta") or {}, obj.get("usage") or {}
                if delta.get("stop_reason"):
                    stop_reason = str(delta["stop_reason"])
                if u.get("output_tokens"):
                    usage["output"] = int(u["output_tokens"])

        fallback = _post_stream(
            self.base_url + "/v1/messages",
            dict(self._anthropic_body(system, messages, tools), stream=True),
            {"x-api-key": self.key or "", "anthropic-version": "2023-06-01"},
            on_sse,
            should_stop=should_stop,
        )
        if fallback is not None:
            return _emit_reply(self._parse_anthropic_response(fallback), on_text, on_reasoning)
        calls = [
            Call(b["id"], b["name"], _parse_json_args("".join(b["json_parts"]).strip(), b["input"]))
            for idx in sorted(blocks)
            for b in [blocks[idx]]
            if b.get("type") == "tool_use"
        ]
        return Reply(
            "".join(text_parts),
            calls,
            usage,
            {"stop_reason": stop_reason},
            "".join(think_parts) or None,
        )

    def _openai_body(
        self, system: str, messages: list[dict[str, Any]], tools: list[Tool]
    ) -> dict[str, Any]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "user":
                out.append(_user_msg(m, "openai"))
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
                if m.get("reasoning"):
                    msg["reasoning_content"] = m["reasoning"]
                out.append(msg)
            else:
                images: list[Any] = []
                for r in m["results"]:
                    out.append({"role": "tool", "tool_call_id": r["id"], "content": r["text"]})
                    images += r.get("images") or []
                if images:
                    out.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "The figure(s) the tool returned:"},
                                *_img_blocks(images, "openai"),
                            ],
                        }
                    )
        return {
            "model": self.model,
            "messages": out,
            "max_tokens": self.max_tokens,
            **(
                {
                    "tools": [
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
                }
                if tools
                else {}
            ),
            **({"temperature": self.temperature} if self.temperature is not None else {}),
            **({"reasoning_effort": self.effort} if self.effort else {}),
        }

    @staticmethod
    def _parse_openai_response(r: dict[str, Any]) -> Reply:
        msg, u = r["choices"][0]["message"], r.get("usage") or {}
        calls = [
            Call(
                c["id"],
                c["function"]["name"],
                _parse_json_args(c["function"].get("arguments") or ""),
            )
            for c in msg.get("tool_calls") or []
        ]
        return Reply(
            msg.get("content") or "",
            calls,
            {"input": u.get("prompt_tokens", 0), "output": u.get("completion_tokens", 0)},
            r,
            msg.get("reasoning_content") or msg.get("reasoning"),
        )

    def _openai(self, system: str, messages: list[dict[str, Any]], tools: list[Tool]) -> Reply:
        return self._parse_openai_response(
            _post(
                self.base_url + "/chat/completions",
                self._openai_body(system, messages, tools),
                {"Authorization": "Bearer " + self.key} if self.key else {},
            )
        )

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
        base_body, headers, url = (
            self._openai_body(system, messages, tools),
            ({"Authorization": "Bearer " + self.key} if self.key else {}),
            self.base_url + "/chat/completions",
        )

        def run_once(include_usage: bool) -> Reply:
            body = dict(
                base_body,
                stream=True,
                **({"stream_options": {"include_usage": True}} if include_usage else {}),
            )
            call_acc: dict[int, dict[str, Any]]
            text_parts, think_parts, call_acc, usage, finish_reason = (
                [],
                [],
                {},
                {"input": 0, "output": 0},
                "",
            )

            def on_sse(_ev: str, obj: dict[str, Any]) -> None:
                nonlocal finish_reason
                if isinstance(u := obj.get("usage"), dict):
                    usage["input"], usage["output"] = (
                        int(u.get("prompt_tokens", usage["input"]) or 0),
                        int(u.get("completion_tokens", usage["output"]) or 0),
                    )
                if not isinstance(choices := obj.get("choices"), list) or not choices:
                    return
                ch = choices[0] if isinstance(choices[0], dict) else {}
                if ch.get("finish_reason"):
                    finish_reason = str(ch["finish_reason"])
                if not isinstance(delta := ch.get("delta") or {}, dict):
                    return
                if rc := (delta.get("reasoning_content") or delta.get("reasoning")):
                    think_parts.append(chunk := str(rc))
                    if on_reasoning is not None:
                        on_reasoning(chunk)
                if content := delta.get("content"):
                    text_parts.append(chunk := str(content))
                    if on_text is not None:
                        on_text(chunk)
                for tc in delta.get("tool_calls") or []:
                    if isinstance(tc, dict):
                        slot = call_acc.setdefault(
                            int(tc.get("index", len(call_acc))), {"id": "", "name": "", "args": []}
                        )
                        if tc.get("id"):
                            slot["id"] = str(tc["id"])
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["args"].append(str(fn["arguments"]))

            fallback = _post_stream(url, body, headers, on_sse, should_stop=should_stop)
            if fallback is not None:
                return _emit_reply(self._parse_openai_response(fallback), on_text, on_reasoning)
            calls = [
                Call(
                    slot["id"] or f"call_{idx}",
                    slot["name"],
                    _parse_json_args("".join(slot["args"])),
                )
                for idx in sorted(call_acc)
                for slot in [call_acc[idx]]
            ]
            return Reply(
                "".join(text_parts),
                calls,
                usage,
                {"choices": [{"finish_reason": finish_reason}]},
                "".join(think_parts) or None,
            )

        try:
            return run_once(include_usage=True)
        except RuntimeError as exc:
            if "HTTP 400" in str(exc) and "stream_options" in str(exc):
                return run_once(include_usage=False)
            raise


class FakeModel:
    def __init__(
        self, policy: Callable[[list[dict[str, Any]], list[Tool]], Reply], name: str = "fake"
    ) -> None:
        self.policy, self.name = policy, name

    def chat(self, system: str, messages: list[dict[str, Any]], tools: list[Tool]) -> Reply:
        return self.policy(messages, tools)


@dataclass
class ContextPolicy:
    """Fold older tool readings and omit superseded epochs while keeping pinned evidence."""

    FOLDED = " ... [the head of an earlier reading; call the same tool once more for the whole]"
    keep: int = 2
    pinned: tuple[str, ...] = ()
    reset_on_tools: tuple[str, ...] = ()

    def prepare(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        kept, rounds = None, 0
        for i in range(len(messages) - 1, -1, -1):
            if messages[i]["role"] == "assistant":
                rounds += 1
                if rounds > self.keep:
                    kept = i
                    break
        if kept is None:
            return messages
        pinned_ids, out = self._pinned_ids(messages) if self.pinned else set(), []
        for pos, m in enumerate(messages):
            if pos >= kept:
                out.append(m)
            elif m["role"] == "assistant":
                out.append({k: v for k, v in m.items() if k != "reasoning"})
            elif m["role"] == "tool":
                res = []
                for r in m.get("results", []):
                    r, t = dict(r), r.get("text") or ""
                    if len(t) > len(self.FOLDED) + 60 and r.get("id") not in pinned_ids:
                        r["text"] = t[:160].rstrip() + self.FOLDED
                    if r.get("images"):
                        r["images"] = []
                    res.append(r)
                out.append({"role": "tool", "results": res})
            elif m["role"] == "user" and m.get("images"):
                trimmed = dict(m)
                n_img = len(trimmed.pop("images"))
                trimmed["content"] = (
                    str(trimmed.get("content") or "")
                    + f"\n[{n_img} earlier attached image(s) omitted]"
                )
                out.append(trimmed)
            else:
                out.append(dict(m))
        return out

    def _pinned_ids(self, messages: list[dict[str, Any]]) -> set[str]:
        name_of = {
            str(c.get("id") if isinstance(c, dict) else getattr(c, "id", None)): str(
                c.get("name") if isinstance(c, dict) else getattr(c, "name", "")
            )
            for m in messages
            if m["role"] == "assistant"
            for c in m.get("calls") or []
        }
        latest: dict[str, Any]
        reset_set, latest = set(self.reset_on_tools), {}
        for m in messages:
            if m["role"] == "tool":
                for r in m.get("results", []):
                    if r.get("error"):
                        continue
                    rid, name = str(r.get("id")), name_of.get(str(r.get("id")))
                    if name in reset_set:
                        latest = {k: v for k, v in latest.items() if k == "inspect_data"}
                    if name in self.pinned:
                        latest[name] = rid
        return set(latest.values())


DEFAULT_CONTEXT = ContextPolicy(
    pinned=("inspect_data", "model_fit", "normalised", "decomposition", "results")
)


@dataclass
class Turn:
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
    turn, by_name = Turn(), {t.name: t for t in tools}

    def event(e: dict[str, Any]) -> None:
        turn.events.append(e)
        if on_event:
            on_event(e)

    for _ in range(max_turns):
        if stop is not None and stop.is_set():
            turn.stopped = "stopped"
            return turn
        reply = model.chat(system, context.prepare(messages) if context else messages, tools)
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
            t, error = by_name.get(c.name), False
            if stop is not None and stop.is_set():
                text, error = "stopped by the user before this call ran", True
            elif t is None:
                text, error = f"no tool {c.name!r}; the tools are {', '.join(by_name)}", True
            else:
                try:
                    text = str(t.fn(**c.arguments))
                except Exception as exc:  # noqa: BLE001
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
    messages.append({"role": "assistant", "text": "(stopped: too many steps)", "calls": []})
    return turn
