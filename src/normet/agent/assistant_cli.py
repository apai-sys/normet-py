"""Subscription CLI agents (Claude Code, Codex, Antigravity agy, Copilot) over MCP HTTP."""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Callable
from typing import Any

from normet.agent.mcp_http import SERVER_NAME, ToolServer

AGENTS: dict[str, tuple[str, str]] = {
    "claude-code": ("claude", "Claude Code"),
    "codex": ("codex", "Codex"),
    "agy": ("agy", "Antigravity agy"),
    "copilot": ("copilot", "GitHub Copilot"),
}
CLAUDE_MODELS, CLAUDE_EFFORTS = (
    ("sonnet", "opus", "haiku"),
    ("low", "medium", "high", "xhigh", "max"),
)
CODEX_EFFORTS, COPILOT_MODELS, COPILOT_EFFORTS = (
    ("low", "medium", "high"),
    ("default", "auto"),
    ("low", "medium", "high"),
)
AGY_EFFORTS: dict[str, tuple[str, ...]] = {
    "gemini-4-argon": ("low", "medium", "high"),
    "gemini-3.8-flash": ("low", "medium", "high"),
    "claude-sonnet-5-5": ("low", "medium", "high"),
    "claude-opus-5-5": ("low", "medium", "high"),
    "gpt-oss-120b": ("medium",),
}
CLI_PLACES = (
    "~/.local/bin",
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "~/.claude/local",
    "~/.nvm/versions/node/*/bin",
    "~/.local/share/fnm/node-versions/*/installation/bin",
    "~/Library/Application Support/fnm/node-versions/*/installation/bin",
    "~/.volta/bin",
    "~/.asdf/shims",
    "~/.local/share/mise/shims",
    "~/.npm-global/bin",
    "~/bin",
    "~/.bun/bin",
    "~/Library/pnpm",
    "~/.local/share/pnpm",
    "~/AppData/Roaming/npm",
)
_EXTRA_DIRS = tuple(p for p in CLI_PLACES if "*" not in p)
_FOUND: dict[str, str] = {}
LOGIN_PATH: str | None = None
_login_asked = False
NOTE = "Use only the tools of the normet-window server: they act on the analyst's open window. Do not use a terminal, files or a browser for this work."
STREAM_INTERRUPTED = "The stream was interrupted. Please continue the task you were working on."
_AGY_SUFFIXES, _AGY_SEPARATORS = ("low", "medium", "high", "xhigh", "max"), ("-", ":")
_AGY_CATALOGUE: dict[str, tuple[str, ...]] | None = None


def _version_key(path: str) -> tuple[int, ...]:
    m = re.search(r"v?(\d+)\.(\d+)\.(\d+)", path)
    return tuple(int(x) for x in m.groups()) if m else (-1,)


def _runnable(p: str) -> bool:
    return os.path.isfile(p) and os.access(p, os.X_OK)


def read_login_path(timeout: float = 30) -> str | None:
    """Read the user's login shell PATH off the UI thread."""
    shell = os.environ.get("SHELL") or "/bin/zsh"
    if os.name == "nt" or not os.path.exists(shell):
        return None
    try:
        out = subprocess.run(
            [shell, "-lic", "printf '\\n__NORMET_PATH__%s\\n' \"$PATH\""],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"__NORMET_PATH__(.*)", out)
    return m.group(1).strip() if m else None


def login_path_in_background(then: Callable[[], None] | None = None) -> None:
    """Populate LOGIN_PATH once on a daemon thread, calling *then* if found."""
    global _login_asked
    if _login_asked:
        return
    _login_asked = True

    def job() -> None:
        global LOGIN_PATH
        LOGIN_PATH = read_login_path()
        if then is not None and LOGIN_PATH:
            then()

    threading.Thread(target=job, daemon=True).start()


def stream_interrupted(text: str) -> bool:
    """Whether an agent failure message indicates an interrupted stream."""
    t = str(text).strip().lower()
    return "stream was interrupted" in t or "please continue the task" in t


def find_cli(command: str) -> str | None:
    """Locate *command* on PATH, installer/version-manager globs, or LOGIN_PATH."""
    if command in _FOUND:
        return _FOUND[command]
    found = shutil.which(command)
    if not found:
        names = [command] + ([command + ".cmd", command + ".exe"] if os.name == "nt" else [])
        for place in CLI_PLACES:
            dirs = sorted(glob.glob(os.path.expanduser(place)), key=_version_key, reverse=True)
            if found := next(
                (os.path.join(d, n) for d in dirs for n in names if _runnable(os.path.join(d, n))),
                None,
            ):
                break
    if not found and LOGIN_PATH:
        found = shutil.which(command, path=LOGIN_PATH)
    if found:
        _FOUND[command] = found
    return found


def _env_with(command: str, env: dict[str, str]) -> dict[str, str]:
    return dict(
        env, PATH=os.path.dirname(os.path.abspath(command)) + os.pathsep + env.get("PATH", "")
    )


def _tokens(inp: int = 0, out: int = 0) -> dict[str, int]:
    return {"input": int(inp), "output": int(out)}


def _opts(cmd: list[str], *pairs: tuple[str, str | None]) -> list[str]:
    for flag, val in pairs:
        if val:
            cmd += [flag, val]
    return cmd


def _codex_cache() -> list[dict[str, Any]]:
    home = os.path.expanduser(os.environ.get("CODEX_HOME") or os.path.join("~", ".codex"))
    try:
        with open(os.path.join(home, "models_cache.json"), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    return [
        m
        for m in ((data.get("models") if isinstance(data, dict) else data) or [])
        if isinstance(m, dict) and m.get("slug")
    ]


def _agy_split(slug: str) -> tuple[str, str]:
    for sep in _AGY_SEPARATORS:
        for suf in _AGY_SUFFIXES:
            if slug.endswith(sep + suf):
                return slug[: -len(suf) - len(sep)], suf
    return slug, ""


def _agy_catalogue() -> dict[str, tuple[str, ...]]:
    global _AGY_CATALOGUE
    if _AGY_CATALOGUE is not None:
        return _AGY_CATALOGUE
    if not (command := find_cli(AGENTS["agy"][0])):
        _AGY_CATALOGUE = dict(AGY_EFFORTS)
        return _AGY_CATALOGUE
    try:
        done = _agy(command, "models")
    except (OSError, subprocess.SubprocessError):
        _AGY_CATALOGUE = dict(AGY_EFFORTS)
        return _AGY_CATALOGUE
    found: dict[str, list[str]] = {}
    for line in (done.stdout or "").splitlines():
        slug = line.split("\t", 1)[0].strip()
        if not slug or " " in slug:
            continue
        base, effort = _agy_split(slug)
        levels = found.setdefault(base, [])
        if effort and effort not in levels:
            levels.append(effort)
    _AGY_CATALOGUE = (
        {b: tuple(sorted(lv, key=_AGY_SUFFIXES.index)) for b, lv in found.items()}
        if found
        else dict(AGY_EFFORTS)
    )
    return _AGY_CATALOGUE


def forget_model_cache() -> None:
    """Clear cached CLI model catalogues and executable locations."""
    global _AGY_CATALOGUE
    _AGY_CATALOGUE = None
    _FOUND.clear()


def models(agent: str) -> tuple[str, ...]:
    """Offered models for *agent*."""
    if agent == "claude-code":
        return CLAUDE_MODELS
    if agent == "codex":
        return ("default", *(m["slug"] for m in _codex_cache() if m.get("visibility") == "list"))
    return tuple(_agy_catalogue()) if agent == "agy" else COPILOT_MODELS


def efforts(agent: str, model: str) -> tuple[str, ...]:
    """Offered reasoning efforts for *(agent, model)*."""
    if agent == "claude-code":
        return CLAUDE_EFFORTS
    if agent == "codex":
        for m in _codex_cache():
            if m["slug"] == model and (
                lv := tuple(
                    x["effort"]
                    for x in (m.get("supported_reasoning_levels") or [])
                    if isinstance(x, dict) and x.get("effort")
                )
            ):
                return lv
        return CODEX_EFFORTS
    if agent == "agy":
        return _agy_catalogue().get(model, ())
    return () if model in COPILOT_MODELS else COPILOT_EFFORTS


def agy_model(name: str, effort: str) -> str:
    """Format an agy model slug with its effort suffix."""
    offered = _agy_catalogue().get(name) or AGY_EFFORTS.get(name)
    return (
        f"{name}-{effort if effort in offered else offered[len(offered) // 2]}" if offered else name
    )


def choices() -> list[tuple[str, str, str]]:
    """All ``(label, agent, model)`` choices offered for CLI agents."""
    return [(f"{AGENTS[a][1]} · {m}", a, m) for a in AGENTS for m in models(a)]


def _mcp_cfg(server: ToolServer, **extra: Any) -> str:
    return json.dumps(
        {
            "mcpServers": {
                SERVER_NAME: {
                    "type": "http",
                    "url": server.url,
                    "headers": {"Authorization": "Bearer " + server.token},
                    **extra,
                }
            }
        }
    )


class _Signal:
    """Minimal thread-safe Qt-compatible signal (no PySide6 dependency)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slots: list[Callable[..., Any]] = []

    def connect(self, slot: Callable[..., Any], *_args: Any) -> None:
        with self._lock:
            self._slots.append(slot)

    def disconnect(self, slot: Callable[..., Any] | None = None) -> None:
        with self._lock:
            if slot is None:
                self._slots.clear()
            else:
                self._slots = [s for s in self._slots if s is not slot]

    def emit(self, *args: Any) -> None:
        with self._lock:
            slots = list(self._slots)
        for slot in slots:
            slot(*args)


class _Reader(threading.Thread):
    def __init__(self, proc: subprocess.Popen[str], chat: CliChat) -> None:
        super().__init__(daemon=True)
        self.proc = proc
        self.chat = chat
        self.raw: list[str] = []
        self.line = _Signal()
        self.finished = _Signal()

    def run(self) -> None:
        assert self.proc.stdout is not None
        try:
            try:
                for text in self.proc.stdout:
                    if not (text := text.strip()):
                        continue
                    try:
                        self.line.emit(json.loads(text))
                    except ValueError:
                        self.raw.append(text)
            except (OSError, ValueError):
                pass
            try:
                self.proc.stdout.close()
            except OSError:
                pass
            self.proc.wait()
        finally:
            self.finished.emit()


class CliChat:
    """Per-message CLI agent conversation bridging stdout JSON events to callbacks."""

    def __init__(self, command: str, model: str, effort: str, server: ToolServer) -> None:
        self.text = _Signal()
        self.step = _Signal()
        self.turn_done = _Signal()
        self.failed = _Signal()
        self.ended = _Signal()
        self.command, self.model, self.effort, self.server = command, model, effort, server
        self.proc: subprocess.Popen[str] | None = None
        self.conversation: str | None = None
        self.workspace = tempfile.mkdtemp(prefix="normet-agent-")
        self.interrupted = False
        self._reader: _Reader | None = None

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def argv(self, system: str) -> list[str]:
        raise NotImplementedError

    def message(self, text: str, system: str) -> str | None:
        raise NotImplementedError

    def parse(self, e: dict[str, Any]) -> None:
        raise NotImplementedError

    def env(self) -> dict[str, str]:
        return dict(os.environ)

    def before(self) -> None:
        pass

    def after(self) -> None:
        pass

    def send(self, text: str, system: str) -> None:
        """Spawn one agent process to answer *text*."""
        if self.running():
            raise RuntimeError("the agent is still answering the last message")
        self.interrupted = False
        self.before()
        msg = self.message(text, system)
        self.proc = subprocess.Popen(
            self.argv(system),
            cwd=self.workspace,
            env=_env_with(self.command, self.env()),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        reader = _Reader(self.proc, self)
        self._reader = reader
        reader.line.connect(self._event)
        reader.finished.connect(lambda r=reader: self._done(r))
        reader.start()
        try:
            assert self.proc.stdin is not None
            if msg is not None:
                self.proc.stdin.write(msg + "\n")
            self.proc.stdin.close()
        except (OSError, ValueError) as exc:
            self.failed.emit(f"{os.path.basename(self.command)}: {exc}")

    def _event(self, e: Any) -> None:
        if isinstance(e, dict):
            self.parse(e)

    def _done(self, reader: _Reader | None = None) -> None:
        self.after()
        active_reader = reader if reader is not None else self._reader
        proc = active_reader.proc if active_reader is not None else self.proc
        code = proc.returncode if proc is not None else 0
        raw = active_reader.raw if active_reader is not None else []
        if code not in (0, None) and code > 0 and raw:
            self.failed.emit(f"{os.path.basename(self.command)}: " + " ".join(raw[-3:])[:500])
        self.ended.emit()

    def stop(self) -> None:
        """Terminate the running process while keeping conversation state."""
        if self.proc is not None and self.running():
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def close(self) -> None:
        for sig in (self.text, self.step, self.turn_done, self.failed, self.ended):
            sig.disconnect()
        self.stop()
        reader = self._reader
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=2.0)
        self._reader = None
        shutil.rmtree(self.workspace, ignore_errors=True)


class ClaudeChat(CliChat):
    """Claude Code CLI adapter."""

    def argv(self, system: str) -> list[str]:
        return _opts(
            [
                self.command,
                "-p",
                "--input-format",
                "stream-json",
                "--output-format",
                "stream-json",
                "--verbose",
                "--mcp-config",
                _mcp_cfg(self.server),
                "--strict-mcp-config",
                "--tools",
                "",
                "--allowedTools",
                "mcp__" + SERVER_NAME,
                "--setting-sources",
                "",
                "--system-prompt",
                system,
            ],
            ("--model", self.model),
            ("--effort", self.effort),
            ("--resume", self.conversation),
        )

    def env(self) -> dict[str, str]:
        return {
            k: v for k, v in os.environ.items() if not k.startswith(("CLAUDECODE", "CLAUDE_CODE_"))
        }

    def message(self, text: str, system: str) -> str:
        return json.dumps({"type": "user", "message": {"role": "user", "content": text}})

    def parse(self, e: dict[str, Any]) -> None:
        kind = e.get("type")
        self.conversation = e.get("session_id") or self.conversation
        if kind == "assistant":
            for b in (e.get("message") or {}).get("content") or []:
                if b.get("type") == "text" and b.get("text"):
                    self.text.emit(b["text"])
                elif b.get("type") == "tool_use" and not str(b.get("name", "")).startswith(
                    "mcp__" + SERVER_NAME
                ):
                    self.step.emit(str(b.get("name")))
        elif kind == "result":
            if e.get("is_error") or e.get("subtype") not in (None, "success"):
                self.failed.emit(f"claude: {e.get('result') or e.get('subtype')}")
            u = e.get("usage") or {}
            self.turn_done.emit(
                _tokens(
                    sum(
                        int(u.get(k) or 0)
                        for k in (
                            "input_tokens",
                            "cache_creation_input_tokens",
                            "cache_read_input_tokens",
                        )
                    ),
                    u.get("output_tokens") or 0,
                )
            )


class CodexChat(CliChat):
    """OpenAI Codex CLI adapter."""

    TOKEN_ENV = "NORMET_WINDOW_TOKEN"

    def argv(self, system: str) -> list[str]:
        k = f"mcp_servers.{SERVER_NAME}"
        cmd = _opts(
            [
                self.command,
                "exec",
                "--json",
                "--ignore-user-config",
                "--skip-git-repo-check",
                "-s",
                "read-only",
                "-C",
                self.workspace,
                "-c",
                f'{k}.url="{self.server.url}"',
                "-c",
                f'{k}.bearer_token_env_var="{self.TOKEN_ENV}"',
                "-c",
                f"{k}.tool_timeout_sec=1800",
                "-c",
                f'{k}.default_tools_approval_mode="approve"',
            ],
            ("-m", self.model if self.model != "default" else ""),
            ("-c", f'model_reasoning_effort="{self.effort}"' if self.effort else ""),
            ("resume", self.conversation),
        )
        return [*cmd, "-"]

    def env(self) -> dict[str, str]:
        return dict(os.environ, **{self.TOKEN_ENV: self.server.token})

    def message(self, text: str, system: str) -> str:
        return f"{system}\n{NOTE}\n\n{text}" if self.conversation is None else text

    def parse(self, e: dict[str, Any]) -> None:
        kind = e.get("type", "")
        if kind == "thread.started":
            self.conversation = e.get("thread_id") or self.conversation
        elif kind in ("item.started", "item.completed"):
            item = e.get("item") or {}
            it = item.get("type")
            if kind == "item.completed" and it == "agent_message" and item.get("text"):
                self.text.emit(item["text"] + "\n")
            elif kind == "item.started":
                if it == "command_execution":
                    self.step.emit("shell: " + str(item.get("command", ""))[:80])
                elif it == "mcp_tool_call" and item.get("server") != SERVER_NAME:
                    self.step.emit(f"{item.get('server')}/{item.get('tool')}")
                elif it == "web_search":
                    self.step.emit("web search")
        elif kind == "turn.completed":
            u = e.get("usage") or {}
            self.turn_done.emit(_tokens(u.get("input_tokens") or 0, u.get("output_tokens") or 0))
        elif kind == "turn.failed":
            err = e.get("error") if isinstance(e.get("error"), dict) else e
            msg = str((err or {}).get("message") or kind)
            try:
                msg = json.loads(msg)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                pass
            self.failed.emit(f"codex: {msg}")


class CopilotChat(CliChat):
    """GitHub Copilot CLI adapter."""

    _prompt = ""

    def argv(self, system: str) -> list[str]:
        return _opts(
            [
                self.command,
                "-p",
                self._prompt,
                "--output-format",
                "json",
                "--additional-mcp-config",
                _mcp_cfg(self.server, tools=["*"]),
                "--disable-builtin-mcps",
                "--allow-tool",
                SERVER_NAME,
                "--available-tools",
                *[f"{SERVER_NAME}-{n}" for n in self.server.tools],
                "--no-ask-user",
                "--no-custom-instructions",
                "--no-color",
                "--session-id",
                str(self.conversation),
            ],
            ("--model", self.model if self.model != "default" else ""),
            ("--reasoning-effort", self.effort if self.model not in COPILOT_MODELS else ""),
        )

    def message(self, text: str, system: str) -> None:
        if self.conversation is None:
            self.conversation = str(uuid.uuid4())
            text = f"{system}\n{NOTE}\n\n{text}"
        self._prompt = text
        return None

    def parse(self, e: dict[str, Any]) -> None:
        kind, data = e.get("type", ""), e.get("data") or {}
        if kind == "assistant.message" and data.get("content"):
            self.text.emit(data["content"] + "\n")
        elif kind == "tool.execution_start" and data.get("mcpServerName") != SERVER_NAME:
            self.step.emit(str(data.get("toolName") or "tool"))
        elif kind == "result":
            self.turn_done.emit(_tokens())
        elif kind.endswith(".error") or kind == "error":
            self.failed.emit(f"copilot: {data.get('message') or kind}")


AGY_OWN_TOOLS = (
    "run_command|shell_exec|send_command_input|read_terminal|command_status|"
    "replace_file_content|multi_replace_file_content|write_to_file|file_change|propose_code|"
    "code_action|write_blob|delete_directory|move|edit_notebook|execute_notebook|"
    "read_notebook|grep_search|find_by_name|find|list_dir|list_directory|view_file_outline|"
    "view_code_item|view_content_chunk|search_web|read_url_content|open_browser_url|"
    "read_browser_page|browser_.*|execute_browser_javascript|capture_browser_.*|"
    "click_browser_pixel|list_browser_pages|invoke_subagent|define_subagent|"
    "manage_subagents|send_message|schedule|generate_image|git_commit|run_extension_code"
)
_DENY = '{"decision":"deny","reason":"In the normet window the analysis is done with the tools of the window (normet-window) alone: no shell, files or web."}'


def agy_guard(workspace: str, home: str | None = None) -> str:
    """Write workspace PreToolUse hooks restricting agy to normet-window MCP tools."""
    home, folder = home or os.path.expanduser("~"), os.path.join(workspace, ".agents")
    os.makedirs(folder, exist_ok=True)
    if os.name == "nt":  # pragma: no cover - Windows
        rule: dict[str, Any] = {
            "matcher": f"^({AGY_OWN_TOOLS})$",
            "hooks": [{"type": "command", "timeout": 10, "command": f"echo {_DENY}"}],
        }
    else:
        schemas = os.path.join(home, ".gemini", "antigravity-cli", "mcp", SERVER_NAME) + "/"
        with open(os.path.join(folder, "window_only.sh"), "w") as f:
            f.write(
                f"""#!/bin/sh
# normet: agy in the Assistant calls the window's tools and nothing else (assistant_cli.agy_guard).
allow='{{"decision":"allow"}}'
deny='{_DENY}'
in=$(cat)
case "$in" in
  *'"name":"call_mcp_tool"'*) case "$in" in *'"ServerName":"{SERVER_NAME}"'*) echo "$allow" ;; *) echo "$deny" ;; esac ;;
  *'"name":"view_file"'*) case "$in" in *..*) echo "$deny" ;; *'"AbsolutePath":"{schemas}'*) echo "$allow" ;; *) echo "$deny" ;; esac ;;
  *'"name":"manage_task"'*) echo "$allow" ;;
  *) echo "$deny" ;;
esac
"""
            )
        rule = {
            "matcher": "*",
            "hooks": [{"type": "command", "timeout": 10, "command": "sh window_only.sh"}],
        }
    path = os.path.join(folder, "hooks.json")
    with open(path, "w") as f:
        json.dump({"normet-window-only": {"PreToolUse": [rule]}}, f, indent=1)
    return path


def _agy(agy: str, *args: str, timeout: float = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [agy, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_env_with(agy, dict(os.environ)),
    )


def register(agy: str, server: ToolServer) -> None:
    """Register and enable normet-window in agy's MCP config."""
    p = _agy(
        agy,
        "mcp",
        "add",
        "--header",
        f"Authorization: Bearer {server.token}",
        SERVER_NAME,
        server.url,
    )
    if p.returncode != 0:
        raise RuntimeError(f"agy mcp add failed: {(p.stderr or p.stdout).strip()[:300]}")
    _agy(agy, "mcp", "enable", SERVER_NAME)


def _agy_safe(agy: str, sub: str) -> None:
    try:
        _agy(agy, "mcp", sub, SERVER_NAME, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pass


def forget(agy: str) -> None:
    _agy_safe(agy, "remove")


def unregister(agy: str) -> None:
    _agy_safe(agy, "disable")


class AgyChat(CliChat):
    """Google Antigravity agy CLI adapter."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        agy_guard(self.workspace)
        self._said = ""

    def argv(self, system: str) -> list[str]:
        cmd = _opts(
            [
                self.command,
                "--input-format",
                "stream-json",
                "--output-format",
                "stream-json",
                "--model",
                agy_model(self.model, self.effort),
                "--sandbox",
            ],
            ("--conversation", self.conversation),
        )
        return [*cmd, "-p="]

    def message(self, text: str, system: str) -> str:
        if self.conversation is None:
            text = f"{system}\n{NOTE}\n\n{text}"
        self._said = ""
        return json.dumps({"event": "user", "message": {"role": "user", "content": text}})

    def before(self) -> None:
        register(self.command, self.server)
        self._registered = True

    def close(self) -> None:
        super().close()
        if getattr(self, "_registered", False):
            forget(self.command)
            self._registered = False

    def after(self) -> None:
        unregister(self.command)
        self.interrupted = STREAM_INTERRUPTED in self._said[-len(STREAM_INTERRUPTED) - 20 :]

    def parse(self, e: dict[str, Any]) -> None:
        kind = e.get("event")
        if kind == "init":
            self.conversation = e.get("conversation_id") or self.conversation
        elif kind == "step_update":
            s = e.get("step_update") or {}
            self.conversation = s.get("conversation_id") or self.conversation
            st = s.get("step_type", "")
            if st == "agent_response" and s.get("text_delta"):
                self._said += s["text_delta"]
                self.text.emit(s["text_delta"])
            elif (
                st == "tool"
                and s.get("state") == "ACTIVE"
                and s.get("tool_name") not in ("call_mcp_tool", "view_file")
            ):
                self.step.emit(s.get("tool_name") or "tool")
        elif kind == "result":
            r = e.get("result") or {}
            self.conversation = r.get("conversation_id") or self.conversation
            if r.get("status") not in (None, "SUCCESS"):
                self.failed.emit(f"agy: {r.get('error') or r.get('status')}")
            u = r.get("usage") or {}
            self.turn_done.emit(_tokens(u.get("input_tokens") or 0, u.get("output_tokens") or 0))


CHATS: dict[str, type[CliChat]] = {
    "claude-code": ClaudeChat,
    "codex": CodexChat,
    "agy": AgyChat,
    "copilot": CopilotChat,
}


def make_chat(agent: str, model: str, effort: str, server: ToolServer) -> CliChat | None:
    """Create a CliChat for *agent*, or None if its CLI binary is not installed."""
    path = find_cli(AGENTS[agent][0])
    return CHATS[agent](path, model, effort, server) if path else None
