"""Register the geovision MCP server in the LLM clients installed on this machine.

Only clients that are present (their configuration file or folder exists) are
touched; nothing is created for a client that is not installed. Each file is
backed up before it changes, JSON and JSON-with-comments files are edited as
text so comments and formatting survive, and the result is parsed again before
it is written. Running it twice changes nothing; if the server moved (a new
virtual environment), the entry is updated. Claude Code is handled through its
own ``claude mcp`` command, since it rewrites its configuration while running.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path


def server_command() -> str:
    """Absolute path of the geovision-mcp entry point of this installation."""
    exe = Path(sys.executable).parent / "geovision-mcp"
    if exe.exists():
        return str(exe)
    found = shutil.which("geovision-mcp")
    if found:
        return str(Path(found).resolve())
    raise FileNotFoundError("geovision-mcp entry point not found: install the package first (uv pip install -e .).")


def _config_home() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support"
    if os.name == "nt":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))


# JSON-with-comments: a minimal span parser, so values can be replaced in place.


class _Span:
    def __init__(self, start: int, end: int, members: list | None = None):
        self.start, self.end, self.members = start, end, members  # members: [(key, key_start, value_span)]


class _JsoncParser:
    def __init__(self, text: str):
        self.t, self.i = text, 0

    def ws(self) -> None:
        t = self.t
        while self.i < len(t):
            c = t[self.i]
            if c in " \t\r\n﻿":
                self.i += 1
            elif t.startswith("//", self.i):
                j = t.find("\n", self.i)
                self.i = len(t) if j < 0 else j + 1
            elif t.startswith("/*", self.i):
                j = t.find("*/", self.i + 2)
                self.i = len(t) if j < 0 else j + 2
            else:
                return

    def string(self) -> str:
        t, start = self.t, self.i
        self.i += 1
        while t[self.i] != '"':
            self.i += 2 if t[self.i] == "\\" else 1
        self.i += 1
        return json.loads(t[start : self.i])

    def value(self) -> _Span:
        self.ws()
        t, start = self.t, self.i
        c = t[self.i]
        if c == "{":
            self.i += 1
            members = []
            while True:
                self.ws()
                if t[self.i] == "}":
                    self.i += 1
                    return _Span(start, self.i, members)
                kstart = self.i
                key = self.string()
                self.ws()
                if t[self.i] != ":":
                    raise ValueError(f"':' expected at {self.i}")
                self.i += 1
                members.append((key, kstart, self.value()))
                self.ws()
                if t[self.i] == ",":
                    self.i += 1
        if c == "[":
            self.i += 1
            while True:
                self.ws()
                if t[self.i] == "]":
                    self.i += 1
                    return _Span(start, self.i)
                self.value()
                self.ws()
                if t[self.i] == ",":
                    self.i += 1
        if c == '"':
            self.string()
            return _Span(start, self.i)
        m = re.compile(r"[^\s,\]}/]+").match(t, self.i)
        if not m:
            raise ValueError(f"value expected at {self.i}")
        self.i = m.end()
        return _Span(start, self.i)


def _strip_jsonc(text: str) -> str:
    """Remove comments and trailing commas, keeping strings intact."""
    out, i, t = [], 0, text
    while i < len(t):
        c = t[i]
        if c == '"':
            j = i + 1
            while t[j] != '"':
                j += 2 if t[j] == "\\" else 1
            out.append(t[i : j + 1])
            i = j + 1
        elif t.startswith("//", i):
            j = t.find("\n", i)
            i = len(t) if j < 0 else j
        elif t.startswith("/*", i):
            j = t.find("*/", i + 2)
            i = len(t) if j < 0 else j + 2
        else:
            out.append(c)
            i += 1
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def _loads(text: str):
    return json.loads(_strip_jsonc(text)) if text.strip() else {}


def _indent_of(text: str, pos: int) -> str:
    line_start = text.rfind("\n", 0, pos) + 1
    return re.match(r"[ \t]*", text[line_start:]).group(0)


def _fmt(value, indent: str) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False).replace("\n", "\n" + indent)


def _member(obj: _Span, key: str):
    for k, kstart, span in obj.members or []:
        if k == key:
            return kstart, span
    return None


def _insert_member(text: str, obj: _Span, key: str, value) -> str:
    if obj.members:
        last_key, last_kstart, last = obj.members[-1]
        ind = _indent_of(text, last_kstart)
        p = _JsoncParser(text)
        p.i = last.end
        p.ws()
        has_comma = text[p.i] == ","
        at = p.i + 1 if has_comma else last.end
        return text[:at] + ("" if has_comma else ",") + f"\n{ind}{json.dumps(key)}: {_fmt(value, ind)}" + text[at:]
    outer = _indent_of(text, obj.start)
    ind = outer + "  "
    return text[: obj.start + 1] + f"\n{ind}{json.dumps(key)}: {_fmt(value, ind)}\n{outer}" + text[obj.end - 1 :]


def jsonc_set(text: str, top_key: str, name: str, entry: dict) -> tuple[str, str]:
    """Set text[top_key][name] = entry; returns (new_text, action)."""
    if not text.strip():
        text = "{}\n"
    root = _JsoncParser(text).value()
    if root.members is None:
        raise ValueError("top level is not an object")
    top = _member(root, top_key)
    if top is None:
        return _insert_member(text, root, top_key, {name: entry}), "added"
    obj = top[1]
    if obj.members is None:
        raise ValueError(f"'{top_key}' is not an object")
    cur = _member(obj, name)
    if cur is None:
        return _insert_member(text, obj, name, entry), "added"
    span = cur[1]
    if _loads(text[span.start : span.end]) == entry:
        return text, "unchanged"
    ind = _indent_of(text, cur[0])
    return text[: span.start] + _fmt(entry, ind) + text[span.end :], "updated"


def jsonc_remove(text: str, top_key: str, name: str) -> tuple[str, str]:
    if not text.strip():
        return text, "absent"
    root = _JsoncParser(text).value()
    top = _member(root, top_key)
    if top is None or top[1].members is None:
        return text, "absent"
    obj = top[1]
    idx = next((i for i, m in enumerate(obj.members) if m[0] == name), None)
    if idx is None:
        return text, "absent"
    _, kstart, span = obj.members[idx]
    if len(obj.members) == 1:
        return text[: obj.start + 1] + text[obj.end - 1 :], "removed"
    if idx > 0:
        return text[: obj.members[idx - 1][2].end] + text[span.end :], "removed"
    return text[:kstart] + text[obj.members[1][1] :], "removed"


# Client definitions.


@dataclass
class Client:
    name: str
    path: Path
    kind: str  # json, toml-codex, toml-vibe, claude-cli
    top_key: str = "mcpServers"
    style: str = "std"  # std, vscode, opencode, crush, zed, cline
    detect: Path | None = None  # Folder whose existence means "installed"; default: path's folder.

    def installed(self) -> bool:
        if self.kind == "claude-cli":
            return shutil.which("claude") is not None
        return self.path.exists() or (self.detect or self.path.parent).is_dir()

    def entry(self, cmd: str, env: dict | None = None) -> dict:
        e = {
            "std": {"command": cmd, "args": []},
            "cline": {"command": cmd, "args": [], "disabled": False},
            "vscode": {"type": "stdio", "command": cmd, "args": []},
            "opencode": {"type": "local", "command": [cmd], "enabled": True},
            "crush": {"type": "stdio", "command": cmd, "args": []},
            "zed": {"command": cmd, "args": [], "env": {}},
        }[self.style]
        if env:
            e["environment" if self.style == "opencode" else "env"] = dict(env)
        return e


def clients() -> list[Client]:
    h, cfg = Path.home(), _config_home()
    out = [
        Client("Claude Code", h / ".claude.json", "claude-cli"),
        Client("Claude Desktop", cfg / "Claude" / "claude_desktop_config.json", "json"),
        Client("Cursor", h / ".cursor" / "mcp.json", "json"),
        Client("Windsurf", h / ".codeium" / "windsurf" / "mcp_config.json", "json"),
        Client("Gemini CLI", h / ".gemini" / "settings.json", "json"),
        Client("Qwen Code", h / ".qwen" / "settings.json", "json"),
        Client("LM Studio", h / ".lmstudio" / "mcp.json", "json"),
        Client("Amazon Q", h / ".aws" / "amazonq" / "mcp.json", "json"),
        Client("Kiro", h / ".kiro" / "settings" / "mcp.json", "json", detect=h / ".kiro"),
        Client("OpenCode", cfg / "opencode" / "opencode.json", "json", "mcp", "opencode"),
        Client("Crush", cfg / "crush" / "crush.json", "json", "mcp", "crush"),
        Client("Zed", cfg / "zed" / "settings.json", "json", "context_servers", "zed"),
        Client("OpenAI Codex CLI", h / ".codex" / "config.toml", "toml-codex"),
        Client("Mistral Vibe", h / ".vibe" / "config.toml", "toml-vibe"),
    ]
    for variant in ("Code", "Code - Insiders", "VSCodium", "Cursor", "Windsurf"):
        user = cfg / variant / "User"
        if variant in ("Code", "Code - Insiders", "VSCodium"):
            out.append(Client(f"VS Code ({variant})", user / "mcp.json", "json", "servers", "vscode", detect=user))
        gs = user / "globalStorage"
        out.append(
            Client(
                f"Cline ({variant})",
                gs / "saoudrizwan.claude-dev" / "settings" / "cline_mcp_settings.json",
                "json",
                style="cline",
                detect=gs / "saoudrizwan.claude-dev",
            )
        )
        out.append(
            Client(
                f"Roo Code ({variant})",
                gs / "rooveterinaryinc.roo-cline" / "settings" / "mcp_settings.json",
                "json",
                style="cline",
                detect=gs / "rooveterinaryinc.roo-cline",
            )
        )
    return out


# Manual instructions for clients whose YAML configuration is not edited automatically.
MANUAL = {
    "Goose": (
        Path.home() / ".config" / "goose" / "config.yaml",
        "extensions:\n  geovision:\n    name: geovision\n    type: stdio\n    cmd: {cmd}\n    args: []\n    enabled: true\n    timeout: 300",
    ),
    "Continue": (
        Path.home() / ".continue" / "config.yaml",
        "mcpServers:\n  - name: geovision\n    command: {cmd}\n    args: []",
    ),
}


# TOML clients.


def _toml_inline(env: dict) -> str:
    return "{ " + ", ".join(f"{k} = {json.dumps(str(v))}" for k, v in env.items()) + " }"


def _same(cur: dict | None, cmd: str, env: dict | None) -> bool:
    return bool(cur) and cur.get("command") == cmd and (cur.get("env") or {}) == (env or {})


def _codex_set(text: str, name: str, cmd: str, remove: bool = False, env: dict | None = None) -> tuple[str, str]:
    header = f"[mcp_servers.{name}]"
    block = f"{header}\ncommand = {json.dumps(cmd)}\nargs = []\n" + (f"env = {_toml_inline(env)}\n" if env else "")
    m = re.search(rf"(?m)^{re.escape(header)}\s*$", text)
    if m:
        nxt = re.search(r"(?m)^\[", text[m.end() :])
        end = m.end() + nxt.start() if nxt else len(text)
        if remove:
            return text[: m.start()] + text[end:].lstrip("\n"), "removed"
        cur = tomllib.loads(text).get("mcp_servers", {}).get(name, {})
        if _same(cur, cmd, env):
            return text, "unchanged"
        return text[: m.start()] + block + ("\n" if nxt else "") + text[end:], "updated"
    if remove:
        return text, "absent"
    sep = "" if not text or text.endswith("\n\n") else ("\n" if text.endswith("\n") else "\n\n")
    return text + sep + block, "added"


def _vibe_set(text: str, name: str, cmd: str, remove: bool = False, env: dict | None = None) -> tuple[str, str]:
    env_kv = f", env = {_toml_inline(env)}" if env else ""
    line = f'    {{ name = "{name}", transport = "stdio", command = {json.dumps(cmd)}{env_kv} }},'
    servers = tomllib.loads(text).get("mcp_servers", []) if text.strip() else []
    cur = next((s for s in servers if s.get("name") == name), None)
    inline = re.search(r"(?m)^mcp_servers\s*=\s*\[", text)
    if inline:
        # Inline array: one entry per line, as Vibe writes it.
        pat = re.compile(rf'(?m)^[ \t]*\{{[^\n]*name\s*=\s*"{re.escape(name)}"[^\n]*\}},?[ \t]*\n')
        m = pat.search(text)
        if remove:
            return (text[: m.start()] + text[m.end() :], "removed") if m else (text, "absent")
        if _same(cur, cmd, env) and cur.get("transport", "stdio") == "stdio":
            return text, "unchanged"
        if m:
            return text[: m.start()] + line + "\n" + text[m.end() :], "updated"
        empty = re.compile(r"(?m)^mcp_servers\s*=\s*\[\s*\]")
        if empty.search(text):
            return empty.sub("mcp_servers = [\n" + line.replace("\\", "\\\\") + "\n]", text, count=1), "added"
        close = re.compile(r"(?m)^\s*\]").search(text, inline.end())
        if close:
            # Append after the existing servers, before the closing bracket.
            at = text.rfind("\n", 0, close.end()) + 1
            prev = text[:at].rstrip()
            fix = "" if prev.endswith((",", "[")) else ","
            return text[: len(prev)] + fix + "\n" + line + "\n" + text[at:], "added"
        return text[: inline.end()] + "\n" + line + text[inline.end() :], "added"
    # Array of tables.
    pat = re.compile(r"(?ms)^\[\[mcp_servers\]\]\s*\n(.*?)(?=^\[|\Z)")
    for m in pat.finditer(text):
        if re.search(rf'(?m)^name\s*=\s*"{re.escape(name)}"', m.group(1)):
            if remove:
                return text[: m.start()] + text[m.end() :], "removed"
            if _same(cur, cmd, env):
                return text, "unchanged"
            block = f'[[mcp_servers]]\nname = "{name}"\ntransport = "stdio"\ncommand = {json.dumps(cmd)}\n" + (f"env = {_toml_inline(env)}\n" if env else "") + "\n'
            return text[: m.start()] + block + text[m.end() :], "updated"
    if remove:
        return text, "absent"
    block = f'[[mcp_servers]]\nname = "{name}"\ntransport = "stdio"\ncommand = {json.dumps(cmd)}\n' + (
        f"env = {_toml_inline(env)}\n" if env else ""
    )
    sep = "" if not text or text.endswith("\n\n") else ("\n" if text.endswith("\n") else "\n\n")
    return text + sep + block, "added"


# Driver.


def _backup(path: Path) -> Path:
    bak = path.with_name(f"{path.name}.bak-geovision-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(path, bak)
    return bak


def _claude_cli(name: str, cmd: str, remove: bool, dry_run: bool, env: dict | None = None) -> tuple[str, str]:
    exe = shutil.which("claude")
    get = subprocess.run([exe, "mcp", "get", name], capture_output=True, text=True, timeout=60)
    present = get.returncode == 0
    if remove:
        if not present:
            return "absent", ""
        if not dry_run:
            subprocess.run([exe, "mcp", "remove", "--scope", "user", name], capture_output=True, text=True, timeout=60)
        return "removed", ""
    if present and cmd in get.stdout and all(k in get.stdout for k in (env or {})):
        return "unchanged", ""
    if dry_run:
        return ("updated" if present else "added"), ""
    if present:
        subprocess.run([exe, "mcp", "remove", "--scope", "user", name], capture_output=True, text=True, timeout=60)
    env_args = [a for k, v in (env or {}).items() for a in ("-e", f"{k}={v}")]
    r = subprocess.run(
        [exe, "mcp", "add", "--scope", "user", *env_args, name, "--", cmd], capture_output=True, text=True, timeout=60
    )
    if r.returncode != 0:
        return "failed", (r.stderr or r.stdout).strip()[:200]
    return ("updated" if present else "added"), ""


def register(
    name: str = "geovision",
    remove: bool = False,
    dry_run: bool = False,
    only: list[str] | None = None,
    env: dict | None = None,
) -> list[dict]:
    """Add (or remove) geovision in every installed client; returns one row per client."""
    cmd = server_command()
    rows = []
    for c in clients():
        if only and not any(o.lower() in c.name.lower() for o in only):
            continue
        if not c.installed():
            continue
        row = {"client": c.name, "config": str(c.path)}
        try:
            if c.kind == "claude-cli":
                action, note = _claude_cli(name, cmd, remove, dry_run, env)
                row["config"] = "claude mcp (user scope)"
                if note:
                    row["note"] = note
            else:
                text = c.path.read_text(encoding="utf-8") if c.path.exists() else ""
                if c.kind == "json":
                    new, action = (
                        jsonc_remove(text, c.top_key, name) if remove else jsonc_set(text, c.top_key, name, c.entry(cmd, env))
                    )
                    _loads(new)  # Refuse to write anything that no longer parses.
                elif c.kind == "toml-codex":
                    new, action = _codex_set(text, name, cmd, remove, env)
                    tomllib.loads(new)
                else:
                    new, action = _vibe_set(text, name, cmd, remove, env)
                    tomllib.loads(new)
                if new != text and not dry_run:
                    if c.path.exists():
                        row["backup"] = str(_backup(c.path))
                    c.path.parent.mkdir(parents=True, exist_ok=True)
                    c.path.write_text(new, encoding="utf-8")
            row["action"] = action
        except Exception as exc:  # A broken client config must not stop the others.
            row["action"] = "skipped"
            row["note"] = f"{type(exc).__name__}: {exc}"[:200]
        rows.append(row)
    if not remove:
        for client, (path, snippet) in MANUAL.items():
            if path.parent.is_dir() and (not only or any(o.lower() in client.lower() for o in only)):
                rows.append(
                    {
                        "client": client,
                        "config": str(path),
                        "action": "manual",
                        "note": "YAML config, not edited automatically; add:\n" + snippet.format(cmd=cmd),
                    }
                )
    return rows


def format_rows(rows: list[dict], dry_run: bool = False) -> str:
    if not rows:
        return "No supported LLM client found on this machine."
    lines = [f"geovision MCP server: {server_command()}" + ("  (dry run: nothing written)" if dry_run else "")]
    for r in rows:
        lines.append(f"  {r['action']:<9} {r['client']:<24} {r['config']}")
        if r.get("backup"):
            lines.append(f"            backup: {r['backup']}")
        if r.get("note"):
            lines.extend("            " + ln for ln in r["note"].splitlines())
    lines.append("Restart the clients (or reload their MCP servers) to pick up the change.")
    return "\n".join(lines)
