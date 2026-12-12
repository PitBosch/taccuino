"""Jira through the Atlassian connector (MCP) already connected to Claude Code: no tokens in here.

Taccuino asks Claude Code (Haiku, `claude -p`; Claude-only: other harnesses have no MCP connectors here) to create the task using ONLY the tools
of the Atlassian connector. The connector is found automatically (`claude mcp list`); it can be forced with
`taccuino config jira_mcp "claude.ai Atlassian"`. Project: `taccuino config jira_project KEY`
(empty = Claude uses your personal project, if you have only one).
"""
from __future__ import annotations

import re
import subprocess
import tempfile

from .compat import NO_WINDOW
from .config import Settings

_cache: dict[str, str] = {}


class JiraError(RuntimeError):
    pass


def claude_only(s: Settings) -> None:
    """Jira goes through Claude Code's MCP connectors: no other harness can do it."""
    if (s.llm or "claude").lower() != "claude":
        raise JiraError(f"Jira needs Claude Code (its Atlassian connector); the configured harness is {s.llm!r}. "
                        "Jira tasks are available only with `taccuino config llm claude`")


def _server(s: Settings) -> str:
    """Name of the Atlassian MCP server as Claude Code sees it (e.g. "claude.ai Atlassian")."""
    claude_only(s)
    if s.jira_mcp:
        return s.jira_mcp
    if "server" in _cache:
        return _cache["server"]
    from .compat import command
    try:
        out = subprocess.run(command(s.claude_bin) + ["mcp", "list"], capture_output=True, text=True,
                             timeout=90, cwd=tempfile.gettempdir(), encoding="utf-8", **NO_WINDOW).stdout
    except Exception as e:  # noqa: BLE001
        raise JiraError(f"cannot read Claude Code's connectors: {e}") from None
    for line in out.splitlines():
        name = line.split(":", 1)[0].strip()
        if re.search(r"atlassian|jira", line, re.I) and "Connected" in line:
            _cache["server"] = name
            return name
    raise JiraError("no Atlassian/Jira connector connected to Claude Code "
                    "(claude.ai → Settings → Connectors → Atlassian)")


def _tool_prefix(server: str) -> str:
    # "claude.ai Atlassian" → "mcp__claude_ai_Atlassian" (how Claude Code names MCP tools)
    return "mcp__" + re.sub(r"[^A-Za-z0-9_-]", "_", server)


def configured(s: Settings) -> bool:
    try:
        _server(s)
        return True
    except JiraError:
        return False


PROMPT = """Create ONE issue in the user's personal Jira using the available Atlassian tools.
- Site: the first accessible Atlassian site (or "{site}" if given).
- Project: {project}
- Type: {itype} (if it does not exist in the project, use the most similar type, e.g. "Attività")
- Summary: {summary}
- Description: {description}
- Due date (duedate): {due}
- Label: taccuino (if the labels field is available)
Do nothing else. At the end reply with ONE single line:
CREATED <KEY> <URL of the issue>
or, if it is not possible:
ERROR <short reason>"""


def create_issue(s: Settings, summary: str, description: str = "", due: str | None = None) -> tuple[str, str]:
    """Creates the task through Claude Code + the Atlassian connector. Returns (key, url)."""
    from . import llm
    server = _server(s)
    project = (f'key "{s.jira_project}"' if s.jira_project else
               "the user's personal project (if there is more than one and none is clearly personal, "
               "reply ERROR listing the keys)")
    prompt = PROMPT.format(site=s.jira_url or "-", project=project, itype=s.jira_issue_type, summary=summary,
                           description=description or "-", due=due or "none")
    try:
        out = llm.run_llm(s, prompt, timeout=180, allow_tools=[_tool_prefix(server)])
    except Exception as e:  # noqa: BLE001
        raise JiraError(str(e)) from None
    m = re.search(r"(?:CREATED|CREATO)\s+([A-Z][A-Z0-9_]+-\d+)\s+(\S+)", out)
    if not m:
        err = re.search(r"(?:ERROR|ERRORE)\s+(.+)", out)
        raise JiraError(err.group(1).strip() if err else out.strip()[-300:])
    return m.group(1), m.group(2)
