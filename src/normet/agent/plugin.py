"""Package validation and multi-platform installation for the normet agent plugin (stdlib only)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

PLUGIN_DIR_NAME = "normet"
TARGETS = ("antigravity", "claude-code", "dsh", "opencode", "codex")
_NORMET_SKILLS = (
    "deweather-workflow",
    "deweather-model-choice",
    "scm-intervention",
    "transport-receptor",
)
ANTIGRAVITY_ALLOWED_FIELDS = frozenset(
    {
        "name",
        "displayName",
        "description",
        "version",
        "logo",
        "suggestedPrompts",
        "author",
        "homepage",
        "repository",
        "disabled",
    }
)


def _check_scope(scope: str) -> None:
    if scope not in ("user", "project"):
        raise ValueError(f"Unknown scope {scope!r}; expected 'user' or 'project'.")


def _resolve_root(scope: str, home: Path | None, project_dir: Path | None) -> Path:
    _check_scope(scope)
    if scope == "user":
        return Path(home).expanduser().resolve() if home is not None else Path.home().resolve()
    return (
        Path(project_dir).expanduser().resolve()
        if project_dir is not None
        else Path.cwd().resolve()
    )


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_text(path: Path, text: str, dry_run: bool) -> None:
    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: dict[str, Any], dry_run: bool) -> None:
    _write_text(path, json.dumps(payload, indent=2) + "\n", dry_run)


def _copy_dir(src: Path, dst: Path, dry_run: bool) -> None:
    if not dry_run:
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)


def _copy_skills(skills_src: Path, skills_dst: Path, dry_run: bool) -> list[str]:
    names = [
        e.name for e in sorted(skills_src.iterdir()) if e.is_dir() and (e / "SKILL.md").is_file()
    ]
    for name in names:
        _copy_dir(skills_src / name, skills_dst / name, dry_run)
    return names


def _copy_rule_file(source: Path, dest_file: Path, dry_run: bool) -> str | None:
    src = source / "rules" / "AGENTS.md"
    if not src.is_file():
        return None
    if not dry_run:
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest_file)
    return str(dest_file)


def _remove_skills(skills_dst: Path, dry_run: bool) -> list[str]:
    removed = [n for n in _NORMET_SKILLS if (skills_dst / n).is_dir()]
    if not dry_run:
        for n in removed:
            shutil.rmtree(skills_dst / n)
    return removed


def _remove_file(path: Path, dry_run: bool) -> bool:
    if not path.is_file():
        return False
    if not dry_run:
        path.unlink()
    return True


def _present_skills(skills_dir: Path) -> list[str]:
    return [s for s in _NORMET_SKILLS if (skills_dir / s / "SKILL.md").is_file()]


def find_plugin_source(source: str | None = None) -> Path:
    if source is not None:
        root = Path(source).expanduser().resolve()
    else:
        repo_root = Path(__file__).resolve().parents[3] / "plugin"
        root = (
            repo_root
            if (repo_root / "plugin.json").is_file()
            else (Path(__file__).resolve().parent / "plugin_bundle")
        )
    if not (root / "plugin.json").is_file():
        raise FileNotFoundError(
            f"Plugin bundle not found at {root}; pass --source to a valid plugin directory."
        )
    return root


def _parse_extra_env(items: Sequence[str] | None) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --env, got {item!r}.")
        k, v = item.split("=", 1)
        if not (k := k.strip()):
            raise ValueError(f"Empty environment variable name in {item!r}.")
        env[k] = v
    return env


def resolve_server_spec(
    command: str | None = None,
    use_python: bool = False,
    use_uvx: bool = False,
    toolset: str = "all",
    roots: str | None = None,
    mcp_home: str | None = None,
    extra_env: Sequence[str] | None = None,
    url: str | None = None,
    auth_token: str | None = None,
) -> dict[str, Any]:
    if toolset not in ("all", "core"):
        raise ValueError(f"Unknown toolset {toolset!r}; expected 'all' or 'core'.")
    if url:
        if use_uvx or use_python or command:
            raise ValueError("--url cannot be combined with --uvx, --python, or --command.")
        if toolset != "all":
            raise ValueError(
                f"--toolset applies to a stdio server; start the remote server with --toolset {toolset}."
            )
        return {
            "transport": "http",
            "url": url.strip(),
            "headers": {"Authorization": f"Bearer {auth_token}"} if auth_token else {},
        }
    args: list[str] = []
    env: dict[str, str] = {}
    is_py = False
    if use_uvx:
        cmd, args = "uvx", ["--from", "normet[mcp]", "normet-mcp"]
    elif command:
        cmd = command
    elif use_python:
        cmd, args, is_py = sys.executable, ["-m", "normet.mcp_server"], True
    else:
        sibling = Path(sys.executable).resolve().parent / (
            "normet-mcp.exe" if os.name == "nt" else "normet-mcp"
        )
        if sibling.is_file() and os.access(sibling, os.X_OK):
            cmd = str(sibling)
        else:
            cmd, args, is_py = sys.executable, ["-m", "normet.mcp_server"], True
    if toolset != "all":
        args += ["--toolset", toolset]
    if is_py:
        src_dir = Path(__file__).resolve().parents[2]
        if src_dir.name == "src" and (src_dir / "normet" / "mcp_server.py").is_file():
            env["PYTHONPATH"] = str(src_dir)
    if roots:
        env["NORMET_MCP_ROOTS"] = roots
    if mcp_home:
        env["NORMET_MCP_HOME"] = mcp_home
    env.update(_parse_extra_env(extra_env))
    return {"command": cmd, "args": args, "env": env}


# -- renderers & mergers --
def _server_entry(spec: dict[str, Any], include_type: bool = False) -> dict[str, Any]:
    if spec.get("transport") == "http":
        entry: dict[str, Any] = (
            {"type": "http", "url": spec["url"]} if include_type else {"url": spec["url"]}
        )
        if spec.get("headers"):
            entry["headers"] = dict(spec["headers"])
        return entry
    entry = {"type": "stdio"} if include_type else {}
    entry.update(command=spec["command"], args=list(spec.get("args") or []))
    if spec.get("env"):
        entry["env"] = dict(spec["env"])
    return entry


def render_antigravity_mcp(spec: dict[str, Any]) -> dict[str, Any]:
    return {"mcpServers": {"normet": _server_entry(spec, False)}}


def render_claude_mcp(spec: dict[str, Any]) -> dict[str, Any]:
    return {"mcpServers": {"normet": _server_entry(spec, True)}}


def _yaml_kv(mapping: dict[str, Any], header: str, indent: str) -> list[str]:
    return (
        [header, *(f"{indent}{k}: {json.dumps(str(v))}" for k, v in mapping.items())]
        if mapping
        else []
    )


def _dsh_normet_lines(spec: dict[str, Any]) -> list[str]:
    if spec.get("transport") == "http":
        return [
            '  - name: "normet"',
            '    transport: "http"',
            f"    url: {json.dumps(spec['url'])}",
            *_yaml_kv(spec.get("headers") or {}, "    headers:", "      "),
        ]
    return [
        '  - name: "normet"',
        f"    command: {json.dumps(spec['command'])}",
        f"    args: {json.dumps(list(spec.get('args') or []))}",
        *_yaml_kv(spec.get("env") or {}, "    env:", "      "),
    ]


def render_dsh_mcp_yaml(spec: dict[str, Any]) -> str:
    return "\n".join(["mcpServers:", *_dsh_normet_lines(spec)]) + "\n"


def render_dsh_cordis_patch(spec: dict[str, Any]) -> str:
    base = [
        "- insert:",
        "    - id: mcp-normet",
        '      name: "@deepseek-ai/dsh-mcp-client"',
        "      config:",
        "        serverName: normet",
    ]
    if spec.get("transport") == "http":
        lines = [
            *base,
            "        transport: http",
            f"        url: {json.dumps(spec['url'])}",
            *_yaml_kv(spec.get("headers") or {}, "        headers:", "          "),
        ]
    else:
        args = list(spec.get("args") or [])
        arg_lines = (
            ["        args:", *(f"          - {json.dumps(str(a))}" for a in args)]
            if args
            else ["        args: []"]
        )
        lines = [
            *base,
            "        transport: stdio",
            f"        command: {json.dumps(spec['command'])}",
            *arg_lines,
            *_yaml_kv(spec.get("env") or {}, "        env:", "          "),
        ]
    return "\n".join(lines) + "\n"


def _strip_cordis_entries(raw: str) -> list[str]:
    lines = raw.splitlines()
    tops = [i for i, ln in enumerate(lines) if ln.startswith("- ")]
    if not tops:
        return lines
    kept = list(lines[: tops[0]])
    for pos, start in enumerate(tops):
        entry = lines[start : (tops[pos + 1] if pos + 1 < len(tops) else len(lines))]
        if re.match(r"^-\s+insert:\s*(?:#.*)?$", entry[0]):
            starts = [
                (i, len(m.group(1)))
                for i in range(1, len(entry))
                if (m := re.match(r"^(\s*)-\s+", entry[i]))
            ]
            if starts:
                bi = min(ind for _, ind in starts)
                sub = [i for i, ind in starts if ind == bi]
                sub_kept: list[str] = []
                for j, s in enumerate(sub):
                    e = sub[j + 1] if j + 1 < len(sub) else len(entry)
                    if not re.search(
                        r'(?:^|\n)\s*(?:-\s*)?id:\s*["\']?mcp-normet["\']?\s*(?:#.*)?(?:\n|$)',
                        "\n".join(entry[s:e]),
                    ):
                        sub_kept.extend(entry[s:e])
                entry = [entry[0], *sub_kept] if sub_kept else []
        kept.extend(entry)
    return kept


def _merge_dsh_cordis_patch(dest: Path, spec: dict[str, Any]) -> str:
    patch = render_dsh_cordis_patch(spec)
    if not dest.is_file() or not (raw := dest.read_text(encoding="utf-8")).strip():
        return patch
    prefix = "\n".join(_strip_cordis_entries(raw)).rstrip()
    return f"{prefix}\n{patch}" if prefix else patch


def _opencode_entry(spec: dict[str, Any]) -> dict[str, Any]:
    if spec.get("transport") == "http":
        e: dict[str, Any] = {"type": "remote", "url": spec["url"], "enabled": True}
        if spec.get("headers"):
            e["headers"] = dict(spec["headers"])
        return e
    e = {
        "type": "local",
        "command": [spec["command"], *list(spec.get("args") or [])],
        "enabled": True,
    }
    if spec.get("env"):
        e["environment"] = dict(spec["env"])
    return e


def render_opencode_mcp(spec: dict[str, Any]) -> dict[str, Any]:
    return {"$schema": "https://opencode.ai/config.json", "mcp": {"normet": _opencode_entry(spec)}}


def _merge_opencode_json(
    dest: Path, spec: dict[str, Any], instruction_path: str | None = None
) -> dict[str, Any]:
    data = _load_json(dest) if dest.is_file() else {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {dest}")
    data.setdefault("$schema", "https://opencode.ai/config.json")
    mcp = data.setdefault("mcp", {})
    if not isinstance(mcp, dict):
        raise ValueError(f"Expected 'mcp' object in {dest}")
    mcp["normet"] = _opencode_entry(spec)
    if instruction_path:
        inst = data.setdefault("instructions", [])
        if isinstance(inst, list) and instruction_path not in inst:
            inst.append(instruction_path)
    return data


def _toml_inline(mapping: dict[str, Any]) -> str:
    return (
        "{ "
        + ", ".join(
            f"{k if re.fullmatch(r'[A-Za-z0-9_-]+', str(k)) else json.dumps(str(k))} = {json.dumps(str(v))}"
            for k, v in mapping.items()
        )
        + " }"
    )


def render_codex_mcp_toml(spec: dict[str, Any]) -> str:
    if spec.get("transport") == "http":
        lines = ["[mcp_servers.normet]", "enabled = true", f"url = {json.dumps(spec['url'])}"]
        if spec.get("headers"):
            lines.append(f"http_headers = {_toml_inline(spec['headers'])}")
        return "\n".join(lines) + "\n"
    lines = [
        "[mcp_servers.normet]",
        "enabled = true",
        f"command = {json.dumps(spec['command'])}",
        f"args = {json.dumps(list(spec.get('args') or []))}",
    ]
    if spec.get("env"):
        lines.append(f"env = {_toml_inline(spec['env'])}")
    return "\n".join(lines) + "\n"


def _strip_codex_normet(raw: str) -> list[str]:
    kept, skip = [], False
    for line in raw.splitlines():
        if m := re.match(r"^\s*\[([^\]]+)\]\s*(?:#.*)?$", line):
            sec = m.group(1).strip()
            skip = sec == "mcp_servers.normet" or sec.startswith("mcp_servers.normet.")
        if not skip:
            kept.append(line)
    return kept


def _merge_codex_toml(dest: Path, spec: dict[str, Any]) -> str:
    block = render_codex_mcp_toml(spec)
    if not dest.is_file() or not (raw := dest.read_text(encoding="utf-8")).strip():
        return block
    prefix = "\n".join(_strip_codex_normet(raw)).rstrip()
    merged = f"{prefix}\n\n{block}" if prefix else block
    tomllib.loads(merged)
    return merged


def _merge_json_mcp(dest: Path, server_name: str, entry: dict[str, Any]) -> dict[str, Any]:
    data = _load_json(dest) if dest.is_file() else {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {dest}")
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise ValueError(f"Expected 'mcpServers' object in {dest}")
    servers[server_name] = entry
    return data


def _find_dsh_normet_span(lines: list[str]) -> tuple[int, int, int, int] | None:
    top = next((i for i, ln in enumerate(lines) if ln.strip() == "mcpServers:"), None)
    if top is None:
        return None
    end = next(
        (
            i
            for i in range(top + 1, len(lines))
            if lines[i].strip()
            and not lines[i][0].isspace()
            and not lines[i].lstrip().startswith("#")
        ),
        len(lines),
    )
    starts = [
        (i, len(m.group(1)))
        for i in range(top + 1, end)
        if (m := re.match(r"^(\s*)-\s+", lines[i]))
    ]
    if starts:
        bi = min(ind for _, ind in starts)
        tops = [i for i, ind in starts if ind == bi]
        for pos, s in enumerate(tops):
            e = tops[pos + 1] if pos + 1 < len(tops) else end
            if re.search(
                r'(?:^|\n)\s*(?:-\s*)?name:\s*["\']?normet["\']?\s*(?:\n|$)', "\n".join(lines[s:e])
            ):
                return top, end, s, e
    return top, end, -1, -1


def _merge_dsh_mcp_yaml(dest: Path, spec: dict[str, Any]) -> str:
    if not dest.is_file() or not (raw := dest.read_text(encoding="utf-8")).strip():
        return render_dsh_mcp_yaml(spec)
    lines = raw.splitlines()
    span = _find_dsh_normet_span(lines)
    if span is None:
        return raw.rstrip("\n") + "\n\n" + render_dsh_mcp_yaml(spec)
    top, end, s, e = span
    nlines = _dsh_normet_lines(spec)
    if s >= 0:
        return "\n".join(lines[:s] + nlines + lines[e:]) + "\n"
    ins = end
    while ins > top + 1 and not lines[ins - 1].strip():
        ins -= 1
    return "\n".join(lines[:ins] + nlines + lines[ins:]) + "\n"


# -- installers & uninstallers --
def _paths(
    target: str, scope: str, home: Path | None, project_dir: Path | None
) -> tuple[Path, Path, Path, Path]:
    root = _resolve_root(scope, home, project_dir)
    if target == "antigravity":
        d = (
            root / ".gemini" / "config" / "plugins"
            if scope == "user"
            else root / ".agents" / "plugins"
        ) / PLUGIN_DIR_NAME
        return d, d / "mcp_config.json", d / "skills", d / "rules" / "AGENTS.md"
    if target == "claude-code":
        if scope == "user":
            d = root / ".normet" / "plugins" / "claude-code" / PLUGIN_DIR_NAME
            return d, d / ".mcp.json", d / "skills", d / "rules" / "normet.md"
        return (
            root,
            root / ".mcp.json",
            root / ".claude" / "skills",
            root / ".claude" / "rules" / "normet.md",
        )
    if target == "dsh":
        d = root / ".dsh"
        return d, d / "mcp.yml", d / "skills", d / "rules" / "normet.md"
    if target == "opencode":
        if scope == "user":
            d = root / ".config" / "opencode"
            return d, d / "opencode.json", d / "skills", d / "rules" / "normet.md"
        return (
            root,
            root / "opencode.json",
            root / ".opencode" / "skills",
            root / ".opencode" / "rules" / "normet.md",
        )
    d = root / ".codex"
    return d, d / "config.toml", d / "skills", d / "rules" / "normet.md"


def install_antigravity(
    source: Path,
    spec: dict[str, Any],
    scope: str = "user",
    project_dir: Path | None = None,
    home: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    dest, mcp_path, _, rule_path = _paths("antigravity", scope, home, project_dir)
    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / "plugin.json", dest / "plugin.json")
        if (source / "README.md").is_file():
            shutil.copy2(source / "README.md", dest / "README.md")
    for sub in ("assets", "rules", "skills"):
        if (source / sub).is_dir():
            _copy_dir(source / sub, dest / sub, dry_run)
    _write_json(mcp_path, render_antigravity_mcp(spec), dry_run)
    return {
        "target": "antigravity",
        "scope": scope,
        "dest": str(dest),
        "mcp_config": str(mcp_path),
        "rule": str(rule_path),
        "dry_run": dry_run,
        "note": f"Manage in Antigravity Customizations UI (dir: {PLUGIN_DIR_NAME}).",
    }


def install_claude_code(
    source: Path,
    spec: dict[str, Any],
    scope: str = "user",
    project_dir: Path | None = None,
    home: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    dest, mcp_path, skills_dst, rule_dst = _paths("claude-code", scope, home, project_dir)
    if scope == "user":
        if not dry_run:
            dest.mkdir(parents=True, exist_ok=True)
            if (source / "README.md").is_file():
                shutil.copy2(source / "README.md", dest / "README.md")
        _copy_dir(source / ".claude-plugin", dest / ".claude-plugin", dry_run)
        _copy_dir(source / "skills", skills_dst, dry_run)
        rule = _copy_rule_file(source, rule_dst, dry_run)
        _write_json(mcp_path, render_claude_mcp(spec), dry_run)
        return {
            "target": "claude-code",
            "scope": scope,
            "dest": str(dest),
            "mcp_config": str(mcp_path),
            "rule": rule,
            "dry_run": dry_run,
            "note": f"Load with: claude --plugin-dir {dest} (or claude plugin add {dest})",
        }
    _write_json(mcp_path, _merge_json_mcp(mcp_path, "normet", _server_entry(spec, True)), dry_run)
    return {
        "target": "claude-code",
        "scope": scope,
        "dest": str(dest),
        "mcp_config": str(mcp_path),
        "skills": _copy_skills(source / "skills", skills_dst, dry_run),
        "rule": _copy_rule_file(source, rule_dst, dry_run),
        "dry_run": dry_run,
        "note": f"Merged 'normet' into {mcp_path} and installed skills to {skills_dst}.",
    }


def install_dsh(
    source: Path,
    spec: dict[str, Any],
    scope: str = "user",
    project_dir: Path | None = None,
    home: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    dsh_dir, mcp_path, skills_dst, rule_dst = _paths("dsh", scope, home, project_dir)
    skills, rule = (
        _copy_skills(source / "skills", skills_dst, dry_run),
        _copy_rule_file(source, rule_dst, dry_run),
    )
    _write_text(mcp_path, _merge_dsh_mcp_yaml(mcp_path, spec), dry_run)
    patches: list[str] = []
    if scope == "user" and (dsh_dir / "profiles").is_dir():
        for prof in sorted((dsh_dir / "profiles").iterdir()):
            pp = prof / "cordis.patch.yml"
            if prof.is_dir() and (pp.is_file() or (prof / "cordis.yml").is_file()):
                _write_text(pp, _merge_dsh_cordis_patch(pp, spec), dry_run)
                patches.append(str(pp))
    return {
        "target": "dsh",
        "scope": scope,
        "dest": str(dsh_dir),
        "mcp_config": str(mcp_path),
        "cordis_patches": patches,
        "skills": skills,
        "rule": rule,
        "dry_run": dry_run,
        "note": f"Installed skills to {skills_dst}, merged 'normet' into {mcp_path}"
        + (f", and patched {', '.join(patches)}" if patches else "")
        + " (compatible with DeepSeek Harness Desktop, dsh-mcp-project, and .agents/skills).",
    }


def install_opencode(
    source: Path,
    spec: dict[str, Any],
    scope: str = "user",
    project_dir: Path | None = None,
    home: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    dest, cfg_path, skills_dst, rule_dst = _paths("opencode", scope, home, project_dir)
    rule = _copy_rule_file(source, rule_dst, dry_run)
    _write_json(cfg_path, _merge_opencode_json(cfg_path, spec, instruction_path=rule), dry_run)
    return {
        "target": "opencode",
        "scope": scope,
        "dest": str(dest),
        "mcp_config": str(cfg_path),
        "skills": _copy_skills(source / "skills", skills_dst, dry_run),
        "rule": rule,
        "dry_run": dry_run,
        "note": f"Merged 'normet' into {cfg_path} and installed skills to {skills_dst} (verify with: opencode mcp list).",
    }


def install_codex(
    source: Path,
    spec: dict[str, Any],
    scope: str = "user",
    project_dir: Path | None = None,
    home: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    dest, cfg_path, skills_dst, rule_dst = _paths("codex", scope, home, project_dir)
    _write_text(cfg_path, _merge_codex_toml(cfg_path, spec), dry_run)
    return {
        "target": "codex",
        "scope": scope,
        "dest": str(dest),
        "mcp_config": str(cfg_path),
        "skills": _copy_skills(source / "skills", skills_dst, dry_run),
        "rule": _copy_rule_file(source, rule_dst, dry_run),
        "dry_run": dry_run,
        "note": f"Merged [mcp_servers.normet] into {cfg_path} and installed skills to {skills_dst} (verify with: codex mcp list).",
    }


def _remove_json_key(dest: Path, top_key: str, rule_path: Path | None, dry_run: bool) -> bool:
    if not dest.is_file() or not isinstance((data := _load_json(dest)), dict):
        return False
    changed = False
    if isinstance(data.get(top_key), dict) and "normet" in data[top_key]:
        del data[top_key]["normet"]
        changed = True
    if (
        rule_path is not None
        and isinstance(data.get("instructions"), list)
        and str(rule_path) in data["instructions"]
    ):
        data["instructions"] = [x for x in data["instructions"] if x != str(rule_path)]
        if not data["instructions"]:
            del data["instructions"]
        changed = True
    if changed:
        _write_json(dest, data, dry_run)
    return changed


def _remove_dsh_yaml(dest: Path, dry_run: bool) -> bool:
    if not dest.is_file():
        return False
    lines = dest.read_text(encoding="utf-8").splitlines()
    span = _find_dsh_normet_span(lines)
    if span is None or span[2] < 0:
        return False
    new_lines = lines[: span[2]] + lines[span[3] :]
    _write_text(dest, ("\n".join(new_lines) + "\n") if new_lines else "", dry_run)
    return True


def _remove_dsh_cordis(dest: Path, dry_run: bool) -> bool:
    if not dest.is_file() or "mcp-normet" not in (raw := dest.read_text(encoding="utf-8")):
        return False
    txt = "\n".join(_strip_cordis_entries(raw)).rstrip()
    _write_text(dest, (txt + "\n") if txt else "", dry_run)
    return True


def _remove_codex_toml(dest: Path, dry_run: bool) -> bool:
    if not dest.is_file():
        return False
    raw = dest.read_text(encoding="utf-8")
    try:
        parsed = tomllib.loads(raw)
    except tomllib.TOMLDecodeError:
        parsed = {}
    if "normet" not in (parsed.get("mcp_servers") or {}):
        return False
    txt = "\n".join(_strip_codex_normet(raw)).strip()
    new_raw = (txt + "\n") if txt else ""
    if new_raw:
        tomllib.loads(new_raw)
    _write_text(dest, new_raw, dry_run)
    return True


def uninstall_antigravity(
    scope: str = "user",
    project_dir: Path | None = None,
    home: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    dest = _paths("antigravity", scope, home, project_dir)[0]
    existed = dest.is_dir()
    if existed and not dry_run:
        shutil.rmtree(dest)
    return {
        "target": "antigravity",
        "scope": scope,
        "dest": str(dest),
        "removed": existed,
        "dry_run": dry_run,
    }


def uninstall_claude_code(
    scope: str = "user",
    project_dir: Path | None = None,
    home: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    dest, cfg, skills_dst, rule_dst = _paths("claude-code", scope, home, project_dir)
    if scope == "user":
        existed = dest.is_dir()
        if existed and not dry_run:
            shutil.rmtree(dest)
        return {
            "target": "claude-code",
            "scope": scope,
            "dest": str(dest),
            "removed": existed,
            "dry_run": dry_run,
        }
    c_rm, sk_rm, r_rm = (
        _remove_json_key(cfg, "mcpServers", None, dry_run),
        _remove_skills(skills_dst, dry_run),
        _remove_file(rule_dst, dry_run),
    )
    return {
        "target": "claude-code",
        "scope": scope,
        "dest": str(dest),
        "removed": bool(c_rm or sk_rm or r_rm),
        "skills_removed": sk_rm,
        "dry_run": dry_run,
    }


def uninstall_dsh(
    scope: str = "user",
    project_dir: Path | None = None,
    home: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    dsh_dir, cfg, skills_dst, rule_dst = _paths("dsh", scope, home, project_dir)
    y_rm, sk_rm, r_rm = (
        _remove_dsh_yaml(cfg, dry_run),
        _remove_skills(skills_dst, dry_run),
        _remove_file(rule_dst, dry_run),
    )
    patches = [
        str(p / "cordis.patch.yml")
        for p in (
            sorted((dsh_dir / "profiles").iterdir())
            if scope == "user" and (dsh_dir / "profiles").is_dir()
            else []
        )
        if p.is_dir() and _remove_dsh_cordis(p / "cordis.patch.yml", dry_run)
    ]
    return {
        "target": "dsh",
        "scope": scope,
        "dest": str(dsh_dir),
        "removed": bool(y_rm or sk_rm or r_rm or patches),
        "skills_removed": sk_rm,
        "cordis_patches": patches,
        "dry_run": dry_run,
    }


def uninstall_opencode(
    scope: str = "user",
    project_dir: Path | None = None,
    home: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    dest, cfg, skills_dst, rule_dst = _paths("opencode", scope, home, project_dir)
    c_rm, sk_rm, r_rm = (
        _remove_json_key(cfg, "mcp", rule_dst, dry_run),
        _remove_skills(skills_dst, dry_run),
        _remove_file(rule_dst, dry_run),
    )
    return {
        "target": "opencode",
        "scope": scope,
        "dest": str(dest),
        "removed": bool(c_rm or sk_rm or r_rm),
        "skills_removed": sk_rm,
        "dry_run": dry_run,
    }


def uninstall_codex(
    scope: str = "user",
    project_dir: Path | None = None,
    home: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    dest, cfg, skills_dst, rule_dst = _paths("codex", scope, home, project_dir)
    c_rm, sk_rm, r_rm = (
        _remove_codex_toml(cfg, dry_run),
        _remove_skills(skills_dst, dry_run),
        _remove_file(rule_dst, dry_run),
    )
    return {
        "target": "codex",
        "scope": scope,
        "dest": str(dest),
        "removed": bool(c_rm or sk_rm or r_rm),
        "skills_removed": sk_rm,
        "dry_run": dry_run,
    }


# -- status & doctor --
def _safe_nested(path: Path, key: str, *, is_toml: bool = False) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
        obj = tomllib.loads(raw) if is_toml else json.loads(raw)
        return (obj.get(key) or {}).get("normet") or {} if isinstance(obj, dict) else {}
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return {}


def status_plugin(
    scope: str = "user", project_dir: Path | None = None, home: Path | None = None
) -> list[dict[str, Any]]:
    def _row(
        target: str,
        srv: dict[str, Any],
        *,
        extra: bool = False,
        mcp_ok: bool | None = None,
        tr: str | None = None,
        cmd: str | None = None,
        env_k: str = "env",
    ) -> dict[str, Any]:
        _, cfg, sk_dir, rl = _paths(target, scope, home, project_dir)
        skills = _present_skills(sk_dir)
        ok = bool(srv) if mcp_ok is None else mcp_ok
        return {
            "target": target,
            "scope": scope,
            "installed": ok or bool(skills) or extra,
            "mcp_configured": ok,
            "config_path": str(cfg),
            "skills": skills,
            "rule_installed": rl.is_file(),
            "transport": tr
            if tr is not None
            else ("http" if "url" in srv else ("stdio" if "command" in srv else None)),
            "command": cmd if cmd is not None else srv.get("command"),
            "url": srv.get("url"),
            "env": srv.get(env_k) or {},
        }

    ag_d, ag_c, _, _ = _paths("antigravity", scope, home, project_dir)
    cc_c = _paths("claude-code", scope, home, project_dir)[1]
    dsh_d, dsh_c, _, _ = _paths("dsh", scope, home, project_dir)
    dsh_has = dsh_c.is_file() and bool(
        re.search(
            r'name:\s*["\']?normet["\']?', dsh_c.read_text(encoding="utf-8", errors="replace")
        )
    )
    cordis_ok = (
        scope == "user"
        and (dsh_d / "profiles").is_dir()
        and any(
            (prof / "cordis.patch.yml").is_file()
            and "mcp-normet"
            in (prof / "cordis.patch.yml").read_text(encoding="utf-8", errors="replace")
            for prof in (dsh_d / "profiles").iterdir()
        )
    )
    oc_srv = _safe_nested(_paths("opencode", scope, home, project_dir)[1], "mcp")
    oc_cmd = oc_srv.get("command") if isinstance(oc_srv.get("command"), list) else []
    cx_c = _paths("codex", scope, home, project_dir)[1]
    return [
        _row(
            "antigravity", _safe_nested(ag_c, "mcpServers"), extra=(ag_d / "plugin.json").is_file()
        ),
        _row("claude-code", _safe_nested(cc_c, "mcpServers")),
        _row("dsh", {}, mcp_ok=dsh_has or cordis_ok),
        _row(
            "opencode",
            oc_srv,
            tr="http"
            if oc_srv.get("type") == "remote"
            else ("stdio" if oc_srv.get("type") == "local" else None),
            cmd=oc_cmd[0] if oc_cmd else None,
            env_k="environment",
        ),
        _row("codex", _safe_nested(cx_c, "mcp_servers", is_toml=True)),
    ]


def _describe_exit(rc: int) -> str:
    if rc < 0:
        try:
            return f"signal {signal.Signals(-rc).name} (exit code {rc})"
        except ValueError:
            return f"signal {-rc} (exit code {rc})"
    return f"exit code {rc}"


def doctor_plugin(
    python_exe: str | None = None,
    source: str | None = None,
    scope: str = "user",
    home: Path | None = None,
    project_dir: Path | None = None,
    skip_torch_probe: bool = False,
) -> dict[str, Any]:
    exe = python_exe or sys.executable
    errs = validate_plugin(source)
    checks: list[dict[str, Any]] = [
        {
            "name": "bundle",
            "status": "error" if errs else "ok",
            "detail": "; ".join(errs) if errs else f"Valid ({find_plugin_source(source)})",
        }
    ]
    penv = dict(os.environ, NORMET_NO_CALIBRATION="1")
    src_dir = Path(__file__).resolve().parents[2]
    if src_dir.name == "src" and (src_dir / "normet" / "mcp_server.py").is_file():
        penv["PYTHONPATH"] = os.pathsep.join(
            [str(src_dir), *([penv["PYTHONPATH"]] if penv.get("PYTHONPATH") else [])]
        )

    def _probe(code: str, timeout: int = 15) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [exe, "-c", code], capture_output=True, text=True, timeout=timeout, env=penv
        )

    try:
        r = _probe(
            "import json, os, site, sys; us = site.getusersitepackages() if site.ENABLE_USER_SITE else ''; print(json.dumps({'executable': sys.executable, 'version': sys.version.split()[0], 'is_conda': os.path.isdir(os.path.join(sys.prefix, 'conda-meta')), 'user_site': us, 'user_torch': bool(us and os.path.isdir(os.path.join(us, 'torch')))}))"
        )
        if r.returncode == 0:
            info = json.loads(r.stdout.strip())
            checks.append(
                {
                    "name": "interpreter",
                    "status": "warn",
                    "detail": f"{info['executable']} (Python {info['version']}) is conda-based while {info['user_site']} contains torch; dual-libomp SIGSEGV risk — prefer an isolated virtualenv or set PYTHONNOUSERSITE=1.",
                }
                if info.get("is_conda") and info.get("user_torch")
                else {
                    "name": "interpreter",
                    "status": "ok",
                    "detail": f"{info['executable']} (Python {info['version']})",
                }
            )
        else:
            checks.append(
                {
                    "name": "interpreter",
                    "status": "error",
                    "detail": f"Interpreter probe failed with {_describe_exit(r.returncode)}: {r.stderr.strip()}",
                }
            )
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        checks.append({"name": "interpreter", "status": "error", "detail": str(exc)})

    try:
        r = _probe("import importlib.metadata as m, mcp; print(m.version('mcp'))")
        checks.append(
            {"name": "mcp_sdk", "status": "ok", "detail": f"mcp {r.stdout.strip()}"}
            if r.returncode == 0
            else {
                "name": "mcp_sdk",
                "status": "error",
                "detail": 'MCP SDK not importable; run `pip install "normet[mcp]"`. ',
            }
        )
    except (OSError, subprocess.SubprocessError) as exc:
        checks.append({"name": "mcp_sdk", "status": "error", "detail": str(exc)})

    if skip_torch_probe:
        checks.append(
            {"name": "torch_runtime", "status": "ok", "detail": "Skipped (--skip-torch-probe)."}
        )
    else:
        try:
            r = _probe(
                "import torch; _ = (torch.zeros((2, 2)) @ torch.ones((2, 2))).sum().item(); print(torch.__version__)",
                25,
            )
            checks.append(
                {"name": "torch_runtime", "status": "ok", "detail": f"torch {r.stdout.strip()} ok"}
                if r.returncode == 0
                else {
                    "name": "torch_runtime",
                    "status": "error",
                    "detail": f"Torch probe failed with {_describe_exit(r.returncode)}{' (likely dual-libomp or native crash; use an isolated virtualenv)' if r.returncode < 0 else ''}: {(r.stderr or r.stdout or '').strip()[-240:]}",
                }
            )
        except (OSError, subprocess.SubprocessError) as exc:
            checks.append({"name": "torch_runtime", "status": "error", "detail": str(exc)})

    roots_raw, rh = (
        os.environ.get("NORMET_MCP_ROOTS", "").strip(),
        _resolve_root("user", home, None),
    )
    if not roots_raw:
        checks.append(
            {
                "name": "roots",
                "status": "ok",
                "detail": f"NORMET_MCP_ROOTS unset (defaults to home directory {rh}).",
            }
        )
    else:
        entries = [
            os.path.realpath(os.path.expanduser(r))
            for r in roots_raw.split(os.pathsep)
            if r.strip()
        ]
        missing = [r for r in entries if not os.path.isdir(r)]
        covers = any(str(rh) == r or str(rh).startswith(r.rstrip(os.sep) + os.sep) for r in entries)
        checks.append(
            {
                "name": "roots",
                "status": "warn",
                "detail": f"NORMET_MCP_ROOTS contains non-existent directory: {', '.join(missing)}.",
            }
            if missing
            else (
                {
                    "name": "roots",
                    "status": "warn",
                    "detail": f"NORMET_MCP_ROOTS ({roots_raw}) narrows access away from {rh}; datasets outside listed roots will be blocked.",
                }
                if not covers
                else {"name": "roots", "status": "ok", "detail": f"NORMET_MCP_ROOTS={roots_raw}"}
            )
        )

    installs = status_plugin(scope=scope, project_dir=project_dir, home=home)
    cfgd = [r["target"] for r in installs if r["mcp_configured"]]
    checks.append(
        {
            "name": "installations",
            "status": "ok" if cfgd else "warn",
            "detail": f"Configured ({scope}): {', '.join(cfgd)}"
            if cfgd
            else f"No normet MCP configs found in {scope} scope yet (run `normet-plugin install`).",
        }
    )
    return {
        "ok": not any(c["status"] == "error" for c in checks),
        "python": exe,
        "checks": checks,
        "installations": installs,
    }


# -- validation --
def _parse_frontmatter(text: str) -> dict[str, str] | None:
    if not text.startswith(("---\n", "---\r\n")):
        return None
    lines = text.splitlines()
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        return None
    fm: dict[str, str] = {}
    i = 1
    while i < end:
        if not (m := re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", lines[i])):
            i += 1
            continue
        k, v = m.group(1), m.group(2).strip()
        if v in (">-", ">", "|", "|-"):
            block, i = [], i + 1
            while i < end and (lines[i].startswith("  ") or not lines[i].strip()):
                block.append(lines[i].strip())
                i += 1
            fm[k] = " ".join(p for p in block if p).strip()
        else:
            fm[k], i = v.strip("\"'"), i + 1
    return fm


def _known_mcp_tools(source: Path) -> set[str] | None:
    try:
        from ..app.mcp_server import _MCP_METHODS

        return {f"normet_{m}" for m, _ in _MCP_METHODS} | {"normet_figure"}
    except Exception:  # noqa: BLE001
        for p in (
            source.parent / "src" / "normet" / "app" / "mcp_server.py",
            Path(__file__).resolve().parents[1] / "app" / "mcp_server.py",
        ):
            if p.is_file() and (
                names := set(
                    re.findall(r"def (normet_[a-z0-9_]+)\s*\(", p.read_text(encoding="utf-8"))
                )
            ):
                return names
    return None


def validate_plugin(source: str | None = None) -> list[str]:
    errors: list[str] = []
    try:
        root = find_plugin_source(source)
    except FileNotFoundError as exc:
        return [str(exc)]

    ag: Any = {}
    try:
        ag = _load_json(root / "plugin.json")
    except (OSError, ValueError) as exc:
        errors.append(f"Invalid plugin.json: {exc}")
    else:
        if not isinstance(ag, dict):
            errors.append("plugin.json must be a JSON object.")
        else:
            if extra := set(ag) - ANTIGRAVITY_ALLOWED_FIELDS:
                errors.append(f"plugin.json has unsupported fields: {sorted(extra)}")
            if not isinstance(ag.get("name"), str) or not re.fullmatch(
                r"[a-z0-9][a-z0-9-]*", ag["name"]
            ):
                errors.append(
                    f"plugin.json 'name' must be lowercase kebab-case: {ag.get('name')!r}"
                )
            for req in ("description", "version"):
                if not str(ag.get(req, "")).strip():
                    errors.append(f"plugin.json missing non-empty '{req}'.")
            if not isinstance(ag.get("logo"), str) or not (root / ag["logo"]).is_file():
                errors.append(f"plugin.json logo does not exist: {ag.get('logo')!r}")
            pr = ag.get("suggestedPrompts")
            if (
                not isinstance(pr, list)
                or not (1 <= len(pr) <= 3)
                or any(not isinstance(x, str) or not x.strip() for x in pr)
            ):
                errors.append("plugin.json 'suggestedPrompts' must contain 1..3 non-empty strings.")

    cc_p = root / ".claude-plugin" / "plugin.json"
    if not cc_p.is_file():
        errors.append("Missing .claude-plugin/plugin.json.")
    else:
        try:
            cc = _load_json(cc_p)
            for req in ("name", "version", "description"):
                if not str(cc.get(req, "")).strip():
                    errors.append(f".claude-plugin/plugin.json missing '{req}'.")
            if ag.get("version") and cc.get("version") != ag.get("version"):
                errors.append(
                    f"Version mismatch between plugin.json ({ag.get('version')}) and .claude-plugin/plugin.json ({cc.get('version')})."
                )
        except (OSError, ValueError) as exc:
            errors.append(f"Invalid .claude-plugin/plugin.json: {exc}")

    for rel in ("mcp_config.json", ".mcp.json"):
        p = root / rel
        if not p.is_file():
            errors.append(f"Missing {rel}.")
            continue
        try:
            cfg = _load_json(p)
            srv = (cfg.get("mcpServers") or {}).get("normet") if isinstance(cfg, dict) else None
            if not isinstance(srv, dict) or not srv.get("command"):
                errors.append(f"{rel} must define mcpServers.normet.command.")
        except (OSError, ValueError) as exc:
            errors.append(f"Invalid {rel}: {exc}")

    if not (dp := root / ".dsh" / "mcp.yml").is_file():
        errors.append("Missing .dsh/mcp.yml.")
    elif "mcpServers:" not in (txt := dp.read_text(encoding="utf-8")) or not re.search(
        r'name:\s*["\']?normet["\']?', txt
    ):
        errors.append(".dsh/mcp.yml must declare mcpServers with name 'normet'.")

    if not (cp := root / ".dsh" / "cordis.patch.yml").is_file():
        errors.append("Missing .dsh/cordis.patch.yml.")
    elif (
        "@deepseek-ai/dsh-mcp-client" not in (ct := cp.read_text(encoding="utf-8"))
        or "mcp-normet" not in ct
    ):
        errors.append(
            ".dsh/cordis.patch.yml must declare id 'mcp-normet' for '@deepseek-ai/dsh-mcp-client'."
        )

    if not (op := root / "opencode.json").is_file():
        errors.append("Missing opencode.json.")
    else:
        try:
            oc = _load_json(op)
            ns = (oc.get("mcp") or {}).get("normet") if isinstance(oc, dict) else None
            if (
                not isinstance(ns, dict)
                or ns.get("type") != "local"
                or not isinstance(ns.get("command"), list)
                or not ns["command"]
                or not all(isinstance(a, str) and a for a in ns["command"])
            ):
                errors.append(
                    "opencode.json must define mcp.normet with type='local' and non-empty command list."
                )
        except (OSError, ValueError) as exc:
            errors.append(f"Invalid opencode.json: {exc}")

    if not (cx := root / ".codex" / "config.toml").is_file():
        errors.append("Missing .codex/config.toml.")
    else:
        try:
            cs = (tomllib.loads(cx.read_text(encoding="utf-8")).get("mcp_servers") or {}).get(
                "normet"
            )
            if (
                not isinstance(cs, dict)
                or not isinstance(cs.get("command"), str)
                or not cs["command"].strip()
                or not isinstance(cs.get("args"), list)
            ):
                errors.append(
                    ".codex/config.toml must define [mcp_servers.normet] with command and args list."
                )
        except (OSError, tomllib.TOMLDecodeError) as exc:
            errors.append(f"Invalid .codex/config.toml: {exc}")

    if not (rp := root / "rules" / "AGENTS.md").is_file():
        errors.append("Missing rules/AGENTS.md.")
    else:
        rt = rp.read_text(encoding="utf-8")
        if not rt.strip():
            errors.append("rules/AGENTS.md must not be empty.")
        if rt.lstrip().startswith("---"):
            errors.append("rules/AGENTS.md must be plain markdown without YAML frontmatter.")

    sdir_root = root / "skills"
    sdirs = [d for d in sorted(sdir_root.iterdir()) if d.is_dir()] if sdir_root.is_dir() else []
    if not sdirs:
        errors.append("skills/ must contain at least one skill directory.")
    known_tools = _known_mcp_tools(root)
    for sd in sdirs:
        if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", sd.name):
            errors.append(f"Skill directory {sd.name!r} must be strict kebab-case.")
        if not (smd := sd / "SKILL.md").is_file():
            errors.append(f"Missing SKILL.md in {sd}.")
            continue
        fm = _parse_frontmatter(smd.read_text(encoding="utf-8"))
        if fm is None:
            errors.append(f"{smd} missing valid YAML frontmatter.")
            continue
        if fm.get("name") != sd.name:
            errors.append(f"{smd} frontmatter name {fm.get('name')!r} != directory {sd.name!r}.")
        if not fm.get("description", "").strip():
            errors.append(f"{smd} missing non-empty 'description'.")
        if known_tools is not None:
            for mf in sorted(sd.rglob("*.md")):
                for tok in sorted(
                    set(re.findall(r"\bnormet_[a-z0-9_]+\b", mf.read_text(encoding="utf-8")))
                ):
                    if tok not in known_tools and tok != "normet_results" and not tok.endswith("_"):
                        errors.append(f"{mf} references unknown MCP tool {tok!r}.")
    return errors


# -- CLI --
_INSTALLERS = {
    "antigravity": install_antigravity,
    "claude-code": install_claude_code,
    "dsh": install_dsh,
    "opencode": install_opencode,
    "codex": install_codex,
}
_UNINSTALLERS = {
    "antigravity": uninstall_antigravity,
    "claude-code": uninstall_claude_code,
    "dsh": uninstall_dsh,
    "opencode": uninstall_opencode,
    "codex": uninstall_codex,
}


def _add_server_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--command")
    p.add_argument("--python", dest="use_python", action="store_true")
    p.add_argument("--uvx", dest="use_uvx", action="store_true")
    p.add_argument("--toolset", choices=("all", "core"), default="all")
    p.add_argument("--roots")
    p.add_argument("--mcp-home")
    p.add_argument("--env", dest="extra_env", action="append", default=[], metavar="KEY=VAL")
    p.add_argument("--url")
    p.add_argument("--auth-token")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="normet-plugin", description="Manage normet AI agent plugins."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    for name in ("install", "uninstall", "status", "doctor"):
        sp = sub.add_parser(name)
        if name in ("install", "uninstall"):
            sp.add_argument("--target", choices=(*TARGETS, "all"), default="all")
            sp.add_argument("--dry-run", action="store_true")
        sp.add_argument("--scope", choices=("user", "project"), default="user")
        sp.add_argument("--project-dir")
        if name in ("install", "doctor"):
            sp.add_argument("--source")
        if name == "install":
            _add_server_args(sp)
        if name in ("status", "doctor"):
            sp.add_argument("--json", action="store_true", dest="as_json")
        if name == "doctor":
            sp.add_argument("--python", dest="python_exe")
            sp.add_argument("--skip-torch-probe", action="store_true")
    p_pr = sub.add_parser("prune")
    p_pr.add_argument("--mcp-home")
    p_pr.add_argument("--days", type=float, default=None)
    p_pr.add_argument("--states", nargs="+", default=None)
    p_pr.add_argument("--keep", type=int, default=None)
    p_pr.add_argument("--dry-run", action="store_true")
    p_pc = sub.add_parser("print-config")
    p_pc.add_argument("--target", choices=TARGETS, required=True)
    _add_server_args(p_pc)
    sub.add_parser("validate").add_argument("--source")

    args = parser.parse_args(argv)
    cmd = args.subcommand
    if cmd == "validate":
        errs = validate_plugin(args.source)
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        if not errs:
            print("Plugin bundle is valid.")
        return 1 if errs else 0
    if cmd == "status":
        rows = status_plugin(
            scope=args.scope, project_dir=Path(args.project_dir) if args.project_dir else None
        )
        print(
            json.dumps(rows, indent=2)
            if args.as_json
            else "\n".join(
                f"{r['target']:<12} {'installed' if r['installed'] else 'not installed':<14} skills={len(r['skills'])} rule={r['rule_installed']} endpoint={r.get('url') or r.get('command') or '-'}"
                for r in rows
            )
        )
        return 0
    if cmd == "doctor":
        rep = doctor_plugin(
            python_exe=args.python_exe,
            source=args.source,
            scope=args.scope,
            project_dir=Path(args.project_dir) if args.project_dir else None,
            skip_torch_probe=args.skip_torch_probe,
        )
        print(
            json.dumps(rep, indent=2)
            if args.as_json
            else "\n".join(
                f"[{c['status'].upper():<5}] {c['name']}: {c['detail']}" for c in rep["checks"]
            )
        )
        return 0 if rep["ok"] else 1
    if cmd == "prune":
        from .jobs import JobStore

        print(
            json.dumps(
                JobStore(home=args.mcp_home).prune(
                    max_age_days=args.days,
                    states=args.states,
                    keep_latest=args.keep,
                    dry_run=args.dry_run,
                ),
                indent=2,
            )
        )
        return 0
    if cmd == "uninstall":
        proj = Path(args.project_dir) if args.project_dir else None
        print(
            json.dumps(
                [
                    _UNINSTALLERS[t](scope=args.scope, project_dir=proj, dry_run=args.dry_run)
                    for t in (TARGETS if args.target == "all" else (args.target,))
                ],
                indent=2,
            )
        )
        return 0
    try:
        spec = resolve_server_spec(
            command=args.command,
            use_python=args.use_python,
            use_uvx=args.use_uvx,
            toolset=args.toolset,
            roots=args.roots,
            mcp_home=args.mcp_home,
            extra_env=args.extra_env,
            url=args.url,
            auth_token=args.auth_token,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if cmd == "print-config":
        if args.target == "codex":
            sys.stdout.write(render_codex_mcp_toml(spec))
        elif args.target == "dsh":
            sys.stdout.write(render_dsh_mcp_yaml(spec))
        else:
            print(
                json.dumps(
                    {
                        "antigravity": render_antigravity_mcp,
                        "claude-code": render_claude_mcp,
                        "opencode": render_opencode_mcp,
                    }[args.target](spec),
                    indent=2,
                )
            )
        return 0
    src = find_plugin_source(args.source)
    proj = Path(args.project_dir) if args.project_dir else None
    print(
        json.dumps(
            [
                _INSTALLERS[t](src, spec, scope=args.scope, project_dir=proj, dry_run=args.dry_run)
                for t in (TARGETS if args.target == "all" else (args.target,))
            ],
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
