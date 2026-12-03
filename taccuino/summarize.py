"""Meeting notes written by Claude Code in headless mode (`claude -p`)."""
from __future__ import annotations

import re
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

from .compat import NO_WINDOW, command
from .config import Settings

# Taccuino always and only uses Claude Haiku: fast, cheap, enough for notes and recaps. Not configurable.
CLAUDE_MODEL = "haiku"

PROMPT = """You are the assistant who writes the notes of a meeting from the transcript below.
The transcript was generated automatically (speech recognition, possibly diarization), so it can contain
recognition errors or swapped speakers: mentally fix the obvious errors but do NOT invent anything.

Labels: "Me" (or "Io") is the user; "In room N" (or "In sala N") are people in the user's room;
"Speaker N" are remote participants of the call. If the context reveals a speaker's real name
(e.g. someone calls them by name), use it as "Name (Speaker N)". In the live transcript the remote participants
are "Call", "Call A", "Call B", … (voices recognised from the sound, they can be wrong) or already a name.

Date: {date} · Duration: {duration} min · App: {apps}
{extra}
NOTES TAKEN BY THE USER DURING THE MEETING (high priority, respect their points):
{notes}

Reply ONLY in this format. Write everything after the first two lines (section headings included) in the
predominant language of the meeting; the TITLE and FOLDER keywords stay in English:

TITLE: <short title, max 8 words, in the language of the meeting>
FOLDER: <subfolder where the note is filed>

For FOLDER: choose one of the existing folders below if the meeting fits (same project,
client, team or topic); otherwise invent a new one, short and generic enough to hold
similar future meetings (e.g. "Work/Project Alpha", "Clients/Acme", "Personal"). At most 2 levels,
separated by "/". Existing folders: {folders}

## Summary
<3-5 sentences>

## Participants
- <label / name> — <role or what they brought, if it can be inferred>

## Topics discussed
- …

## Decisions
- …

## Actions
- [ ] <who> — <what> — <by when, if said>

## Open questions
- …

Omit empty sections. Do not use tools, do not read files: you already have everything you need.

TRANSCRIPT:
"""


ASK_PROMPT = """You are helping the user during (or right after) a meeting. Below is the automatic
transcript {scope}: it can contain recognition errors, mentally fix the obvious ones but do NOT invent.
"Me" (or "Io") is the user, "Call" are the remote participants ("Call A", "Call B", … or a name: distinct voices of
the call; other labels are distinct speakers).
If the user tells you who one of the "Call A", "Call B", … voices is, do NOT say you cannot change labels: the program
applies it. Confirm in one short sentence and add, as the last lines of the reply, `NAME|Call X|Name` (the whole
call) or, if the user says it holds only from a certain point onward, `NAME|Call X|Name|MM:SS` with the transcript
timestamp (as written in the transcript, e.g. 12:30 or 1:02:30) where it starts. One line per voice. Only when the
user states it explicitly; never guess.
{extra}
Answer briefly and directly, in the language of the question, in plain text suited to a terminal
(lists with "-", no tables). Do not use tools, do not read files: you already have everything you need.

REQUEST: {question}

TRANSCRIPT:
"""

RECAP = ("Summarise in 3-6 points what was said; then, only if there are any, decisions taken and to-dos "
         "(who/what). If the transcript is almost empty or incomprehensible, say so in one line. "
         "Answer in the language of the meeting.")


def run_claude(s: Settings, prompt: str, timeout: int = 900, allow_tools: list[str] | None = None,
               read_dir: Path | None = None) -> str:
    """`claude -p` with Haiku. allow_tools: tools (e.g. of an MCP connector) pre-approved for this call.
    read_dir: Claude can only read (Read/Glob/Grep) inside this folder, which becomes its working directory."""
    cmd = command(s.claude_bin, "-p", "--output-format", "text", "--no-session-persistence",
                  "--disallowedTools", "Bash", "Edit", "Write", "WebFetch", "WebSearch", "NotebookEdit")
    if read_dir:
        cmd += ["--tools", "Read", "Glob", "Grep", "--allowedTools", "Read", "Glob", "Grep"]
    elif allow_tools:
        cmd += ["--allowedTools", *allow_tools]
    cmd += ["--model", CLAUDE_MODEL]
    res = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                         timeout=timeout, cwd=str(read_dir) if read_dir else tempfile.gettempdir(), **NO_WINDOW)
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError((res.stderr or res.stdout or f"exit {res.returncode}").strip()[-400:])
    return res.stdout.strip()


def _extra(s: Settings, folder: str = "") -> str:
    """Extra instructions + vocabulary (the project's if the folder is already chosen, otherwise the whole KB's)."""
    from .vocab import prompt_text
    out = (s.claude_extra_prompt + "\n") if s.claude_extra_prompt else ""
    if (v := prompt_text(s, folder=folder or None)):
        out += ("The user's vocabulary (correct spelling of recurring names and terms; \"also transcribed as\" "
                f"lists typical recognition errors):\n{v}\n")
    return out


def ask(s: Settings, transcript: str, question: str, scope: str) -> str:
    extra = _extra(s)
    return run_claude(s, ASK_PROMPT.format(scope=scope, question=question, extra=extra) + transcript, timeout=300)


def existing_folders(root: Path, exclude=()) -> list[str]:
    """Subfolders (up to 2 levels) of the notes archive, without hidden ones or those in `exclude` (subtree included)."""
    if not root.is_dir():
        return []
    ex = {e.lower() for e in exclude}
    out = []
    for d in sorted(root.glob("*")) + sorted(root.glob("*/*")):
        parts = d.relative_to(root).parts
        if d.is_dir() and not any(p.startswith(".") for p in parts) and not ex & {p.lower() for p in parts}:
            out.append("/".join(parts))
    return out


def clean_folder(folder: str) -> str:
    """Makes the path proposed by Claude safe: no "..", absolute paths or odd characters, max 2 levels."""
    parts = []
    for p in folder.replace("\\", "/").split("/"):
        p = re.sub(r"[^\w\- àèéìòùÀÈÉÌÒÙ&]+", "", p).strip(" .-")[:40]
        if p:
            parts.append(p)
    return "/".join(parts[:2])


FOLDER_PROMPT = """Choose the subfolder of the archive (your working directory) where a meeting's note is filed.
You only have read tools (Glob, Grep, Read): look at what the candidate folders contain
(file names, an index or README, the most recent notes) and open at most 3-4 documents, only if they help you
understand which project, client or topic the meeting belongs to (names, acronyms and topics in the transcript).
Read nothing else and write nothing.
Choose an existing folder if the meeting fits; only if none fits, propose a new one, short and
generic. At most 2 levels, separated by "/". Candidate folders: {folders}

Reply ONLY with these two lines (the REASON in the language of the meeting):
FOLDER: <path>
REASON: <1-2 sentences: what you found (folders or documents looked at) and why the meeting fits there>

THE USER'S NOTES:
{user}

TRANSCRIPT (automatic, can contain errors):
{transcript}
"""


def choose_folder(s: Settings, transcript: str, user_notes: str = "") -> tuple[str, str]:
    """Haiku looks at the archive (read-only) and chooses the subfolder. Returns (folder, reason)."""
    root = Path(s.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    folders = ", ".join(f'"{f}"' for f in existing_folders(root, s.exclude_folders)) or "(none, this is the first)"
    out = run_claude(s, FOLDER_PROMPT.format(folders=folders, user=user_notes or "(none)",
                                             transcript=transcript[-6000:]), timeout=180, read_dir=root)
    m = re.search(r"^\W*(?:FOLDER|CARTELLA)\W*:\s*(.+)$", out, re.I | re.M)
    if not m:
        raise RuntimeError("reply without FOLDER: " + out[:120])
    why = re.search(r"^\W*(?:REASON|MOTIVO)\W*:\s*(.+(?:\n(?!\W*(?:FOLDER|CARTELLA)).+)*)", out, re.I | re.M)
    return clean_folder(m.group(1).strip().strip('"*`')), (why.group(1).strip().replace("\n", " ") if why else "")


def summarize(s: Settings, transcript: str, user_notes: str, started: datetime, duration: float,
              apps: list[str], folder: str = "") -> tuple[str, str, str]:
    """Returns (title, folder, notes). `folder`: folder already chosen, whose vocabulary is used."""
    folders = existing_folders(Path(s.output_dir), s.exclude_folders)
    prompt = PROMPT.format(
        date=started.strftime("%d/%m/%Y %H:%M"), duration=round(duration / 60),
        apps=", ".join(apps) or "-", notes=user_notes or "(none)",
        folders=", ".join(f'"{f}"' for f in folders) or "(none, this is the first)",
        extra=_extra(s, folder))
    out = run_claude(s, prompt + transcript)
    title = folder = ""
    lines = out.split("\n")
    while lines and (not lines[0].strip() or re.match(r"^\W*(TITOLO|TITLE|CARTELLA|FOLDER)\W*:", lines[0], re.I)):
        head = lines.pop(0)
        if ":" in head:
            key, val = head.split(":", 1)
            val = val.strip().strip('"*#` ')
            if re.search(r"TITOLO|TITLE", key, re.I):
                title = val
            else:
                folder = clean_folder(val)
    return title, folder, "\n".join(lines).strip()
