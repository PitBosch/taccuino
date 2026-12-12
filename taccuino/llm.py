"""The coding-agent harness that writes notes, titles, folder choices and corrections.

Every LLM call of Taccuino goes through `run_llm`. The harness is chosen with the setting `llm`:

  claude    Claude Code (`claude -p`), Haiku. The default; the only one that can be confined to read a folder and the
            only one that can use MCP connectors (Jira).
  codex     OpenAI Codex CLI (`codex exec`)
  gemini    Google Gemini CLI (`gemini -p`)
  opencode  opencode (`opencode run`)
  custom    any command: `llm_command` is an argv list, the prompt goes on stdin, the answer is read from stdout.

Presets are non-interactive, read-only (no shell, no file writes, no web) and, where the CLI has a stable alias for a
small fast model, use it; otherwise they use the model the user configured in the harness itself (`llm_model` overrides).

Flags were checked against the official documentation on 2026-12-12 (nothing but Claude Code is installed on the
development machine, so NONE of the non-Claude presets was run against the real CLI):
  - Codex CLI: docs "Non-interactive mode" (learn.chatgpt.com/docs/non-interactive-mode): `codex exec` reads the prompt
    from stdin when `-` is given, runs in a read-only sandbox by default, `--skip-git-repo-check`; `-m/--model`;
    `-c key=value` overrides (`web_search` = cached | live | disabled). Docs state no CLI version.
  - Gemini CLI: docs/cli/cli-reference.md on the main branch: `-p/--prompt` ("appended to stdin input if provided",
    forces non-interactive), `-m/--model` (aliases `pro`, `flash`, `flash-lite`), `-o/--output-format text`,
    `--approval-mode plan` ("a strict, read-only mode", docs/reference/policy-engine.md). No version stated.
  - opencode: `opencode run [message]`, `-m/--model provider/model`, `--agent`, `--format default|json` (opencode.ai
    CLI docs and search results; the docs pages are in flux between the v1 `permission` and v2 `permissions` formats).
    `OPENCODE_PERMISSION` (inline JSON permission config) is documented only in a translated docs page.
    Reading the prompt from piped stdin is how the CLI behaves from memory, NOT confirmed from the docs.
Only Claude Code was verified end to end.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import platforms
from .config import Settings

# Claude Code: Taccuino always uses Haiku there (fast, cheap, enough for notes and recaps) unless `llm_model` is set.
CLAUDE_MODEL = "haiku"
PRESETS = ("claude", "codex", "gemini", "opencode")
CHOICES = PRESETS + ("custom",)
# Harness CLIs Taccuino knows how to look for (setup picks the first found, Claude first).
DETECT_ORDER = PRESETS
LABELS = {"claude": "Claude Code", "codex": "Codex CLI", "gemini": "Gemini CLI", "opencode": "opencode",
          "custom": "custom command"}


@dataclass
class Preset:
    default_model: str                 # "" = the harness's own configured model
    can_confine: bool                  # can be limited to reading ONE folder (else folder choice gets a list in the prompt)
    build: Callable[[str, str, bool], list[str]]  # (exe, model, read_dir?) -> argv after the executable
    env: Callable[[], dict] = lambda: {}


def _claude(model: str, read_dir: bool, allow_tools: list[str] | None = None) -> list[str]:
    args = ["-p", "--output-format", "text", "--no-session-persistence",
            "--disallowedTools", "Bash", "Edit", "Write", "WebFetch", "WebSearch", "NotebookEdit"]
    if read_dir:
        args += ["--tools", "Read", "Glob", "Grep", "--allowedTools", "Read", "Glob", "Grep"]
    elif allow_tools:
        args += ["--allowedTools", *allow_tools]
    return args + ["--model", model]


def _codex(model: str, read_dir: bool) -> list[str]:
    # "-" = prompt from stdin; the sandbox is read-only; web search off. Not --ephemeral: the docs say it needs a prompt argument.
    args = ["exec", "--sandbox", "read-only", "--skip-git-repo-check", "-c", 'web_search="disabled"']
    if model:
        args += ["--model", model]
    return args + ["-"]


def _gemini(model: str, read_dir: bool) -> list[str]:
    # the text after -p is appended to stdin, which holds the real prompt
    return ["--approval-mode", "plan", "--output-format", "text", "--model", model,
            "-p", "Follow the instructions received on standard input."]


def _opencode(model: str, read_dir: bool) -> list[str]:
    args = ["run", "--agent", "plan", "--format", "default"]
    return args + (["--model", model] if model else [])


_OPENCODE_DENY = {"edit": "deny", "bash": "deny", "webfetch": "deny"}

_PRESET_DEFS = {
    "claude": Preset(CLAUDE_MODEL, True, lambda exe, m, rd: _claude(m, rd)),
    "codex": Preset("", False, lambda exe, m, rd: _codex(m, rd)),
    "gemini": Preset("flash", False, lambda exe, m, rd: _gemini(m, rd)),
    "opencode": Preset("", False, lambda exe, m, rd: _opencode(m, rd),
                       env=lambda: {"OPENCODE_PERMISSION": json.dumps(_OPENCODE_DENY)}),
}


def harness(s: Settings) -> str:
    h = (s.llm or "claude").lower()
    if h not in CHOICES:
        raise RuntimeError(f"unknown llm {s.llm!r}; available: {', '.join(CHOICES)}")
    return h


def find(name: str) -> str:
    """Full path of a harness CLI on PATH ("" if absent); on Windows also the .exe/.cmd variants."""
    for exe in platforms.harness_exe_names(name):
        if found := shutil.which(exe):
            return found
    return ""


def detect() -> dict[str, str]:
    """{harness: path} of the installed harness CLIs."""
    return {n: p for n in DETECT_ORDER if (p := find(n))}


def pick(found: dict[str, str]) -> str:
    """Claude Code if present, else the first one found, else "" (transcription still works)."""
    for n in DETECT_ORDER:
        if n in found:
            return n
    return ""


def executable(s: Settings) -> str:
    """The program that will be launched (first word of a custom command)."""
    h = harness(s)
    if h == "custom":
        if not s.llm_command:
            raise RuntimeError("llm is 'custom' but llm_command is empty (an argv list, e.g. [\"mytool\", \"--quiet\"])")
        return s.llm_command[0]
    if h == "claude":
        return s.claude_bin
    return s.llm_bin or find(h) or h


def bin_dirs(s: Settings) -> list[str]:
    """Folders the service PATH needs so the configured harness is found at login."""
    try:
        exe = executable(s)
    except RuntimeError:
        return []
    return [str(Path(shutil.which(exe) or exe).parent)]


def extra_prompt(s: Settings) -> str:
    return s.llm_extra_prompt or s.claude_extra_prompt


def can_read_dir(s: Settings) -> bool:
    """True if the harness can be confined to read-only access to ONE folder (only Claude Code)."""
    return harness(s) == "claude"


def label(s: Settings) -> str:
    return LABELS[harness(s)]


def version(s: Settings) -> str:
    """First line of `<harness> --version`, "" if it cannot be run (custom commands are not asked)."""
    if harness(s) == "custom":
        return ""
    exe = shutil.which(executable(s)) or executable(s)
    try:
        r = subprocess.run(platforms.command(exe, "--version"), capture_output=True, text=True, timeout=20,
                           encoding="utf-8", **platforms.NO_WINDOW)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else ""
    except Exception:  # noqa: BLE001
        return ""


def build_command(s: Settings, allow_tools: list[str] | None = None, read_dir: Path | None = None) -> tuple[list[str], dict]:
    """(argv, extra environment) for this call. The prompt always goes on stdin."""
    h = harness(s)
    if h == "custom":
        executable(s)
        return platforms.command(s.llm_command[0], *s.llm_command[1:]), {}
    if allow_tools and h != "claude":
        raise RuntimeError(f"this needs MCP connectors, which only Claude Code provides (llm is {h!r})")
    p = _PRESET_DEFS[h]
    model = s.llm_model or p.default_model
    exe = executable(s)
    if h == "claude":
        args = _claude(model, bool(read_dir), allow_tools)
    else:
        args = p.build(exe, model, False)  # no file access: folder choice gets the list in the prompt
    return platforms.command(exe, *args), p.env()


def run_llm(s: Settings, prompt: str, timeout: int = 900, allow_tools: list[str] | None = None,
            read_dir: Path | None = None) -> str:
    """Runs the configured harness headless and returns its answer.

    allow_tools: MCP tools pre-approved for this call (Claude Code only).
    read_dir: the model may read (and only read) inside this folder, which becomes its working directory. Only
    Claude Code can be confined like that: for the others the folder is ignored and the caller must put what it needs
    in the prompt (see `can_read_dir`)."""
    cmd, env = build_command(s, allow_tools, read_dir)
    confined = read_dir if read_dir and can_read_dir(s) else None
    try:
        res = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=timeout,
                             cwd=str(confined) if confined else tempfile.gettempdir(),
                             env={**os.environ, **env} if env else None, **platforms.NO_WINDOW)
    except FileNotFoundError:
        raise RuntimeError(f"{label(s)} not found ({cmd[0]}): install it or set llm / llm_bin") from None
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError((res.stderr or res.stdout or f"exit {res.returncode}").strip()[-400:])
    return res.stdout.strip()
