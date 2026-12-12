"""The "secretary": Haiku interprets the notes you type (`n text`) and, when useful, prepares Jira tasks.

- the note is rewritten clear and complete using the call's context (names, what was being discussed)
  and goes into the meeting note;
- if you explicitly ask for a task ("create task…", "ticket…", "jira: …") it is created right away on your Jira;
- if the note contains an action worth tracking but you did not ask for it, it is only PROPOSED:
  `jira` shows the proposals, `jira ok N` creates them, `jira no N` drops them.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path

from .config import Settings
from .pipeline import fmt_ts

EXPLICIT = re.compile(r"\b(task|ticket|jira|issue|create (a )?(task|ticket)|open (a )?(task|ticket)|"
                      r"crea(re)? (un )?(task|ticket)|apri(re)? (un )?(task|ticket))\b", re.I)

PROMPT = """You are the user's secretary during a meeting. The user has just typed a quick note
(abbreviated, without context). Interpret it using the call's recent transcript.

Today is {today}. {when}
Vocabulary (correct spelling of recurring names and terms): {vocab}
The user's note: «{note}»

Recent transcript (automatic, can contain errors):
{ctx}

Reply ONLY with a JSON object, with no text before or after. Write "note", "title", "description" and "reply"
in the language of the user's note:
{{"note": "<the note rewritten clear and complete, 1-2 sentences, faithful to what the user means; no inventions>",
  "explicit": <true if the user EXPLICITLY asks to create a Jira task/ticket, otherwise false>,
  "jira": [{{"title": "<task title, imperative, max 12 words>",
             "description": "<what to do and why, with the useful context of the meeting>",
             "due": "<YYYY-MM-DD if said or inferable (e.g. 'Friday'), otherwise null>"}}],
  "reply": "<very short confirmation for the user, max 15 words>"}}
"jira" holds tasks only if the note describes a concrete action to do; otherwise []."""

PROPOSED, CREATED, DROPPED = "proposed", "created", "dropped"
# proposals saved by older versions used Italian keys and states
_OLD_KEYS = {"titolo": "title", "descrizione": "description", "scadenza": "due", "stato": "state", "creato": "created"}
_OLD_STATES = {"proposta": PROPOSED, "creata": CREATED, "scartata": DROPPED}


def _ctx_lines(mdir: Path | None, s: Settings, minutes: float = 5) -> str:
    if not mdir:
        return "(no meeting in progress)"
    from .live import LiveTranscript
    lines = LiveTranscript(mdir, s).clean_lines()
    if not lines:
        return "(nothing yet)"
    end = lines[-1].end
    return "\n".join(f"[{fmt_ts(l.start)}] {l.speaker}: {l.text}" for l in lines if l.end >= end - minutes * 60)


def _parse(out: str) -> dict:
    m = re.search(r"\{.*\}", out, re.S)
    if not m:
        raise ValueError("reply is not JSON")
    return json.loads(m.group(0))


def proposals_path(mdir: Path) -> Path:
    return mdir / "jira_proposals.json"


def _normalise(p: dict) -> dict:
    p = {_OLD_KEYS.get(k, k): v for k, v in p.items()}
    p["state"] = _OLD_STATES.get(p.get("state"), p.get("state") or PROPOSED)
    return p


def load_proposals(mdir: Path | None) -> list[dict]:
    try:
        return [_normalise(p) for p in json.loads(proposals_path(mdir).read_text())] if mdir else []
    except (FileNotFoundError, ValueError):
        return []


def save_proposals(mdir: Path, items: list[dict]):
    proposals_path(mdir).write_text(json.dumps(items, ensure_ascii=False, indent=1))


def handle_note(s: Settings, note: str, mdir: Path | None, elapsed: float | None) -> list[str]:
    """Interprets the note; returns the lines to show to the user."""
    from . import jira
    from . import llm
    when = f"We are at minute {fmt_ts(elapsed)} of the meeting." if elapsed is not None else ""
    msgs: list[str] = []
    try:
        from .vocab import prompt_text
        res = _parse(llm.run_llm(s, PROMPT.format(today=datetime.now().strftime("%A %d/%m/%Y"), when=when,
                                                 vocab=prompt_text(s) or "-",
                                                 note=note, ctx=_ctx_lines(mdir, s)), timeout=90))
    except Exception as e:  # noqa: BLE001
        return [f"note saved as it is (Haiku not available: {e})"]
    text = (res.get("note") or note).strip()
    if mdir:
        ts = f"[{fmt_ts(elapsed)}] " if elapsed is not None else ""
        with open(mdir / "secretary.md", "a") as f:
            f.write(f"- {ts}{text}\n")
    msgs.append(f"noted: {text}")
    tasks = [t for t in res.get("jira") or [] if t.get("title")]
    explicit = bool(res.get("explicit")) and bool(EXPLICIT.search(note))  # double check: Haiku + keywords
    for t in tasks:
        due = t.get("due") if re.match(r"^\d{4}-\d{2}-\d{2}$", str(t.get("due") or "")) else None
        if explicit:
            if not jira.configured(s):
                msgs.append("Jira needs Claude Code (llm = claude) with the Atlassian connector "
                            "(claude.ai → Settings → Connectors). Keeping the task among the proposals."
                            if (s.llm or "claude") == "claude" else
                            f"Jira works only with Claude Code, but llm is {s.llm!r}. "
                            "Keeping the task among the proposals.")
                explicit = False
            else:
                try:
                    key, url = jira.create_issue(s, t["title"], t.get("description", ""), due)
                    msgs.append(f"created {key}: {t['title']}{' (due ' + due + ')' if due else ''} — {url}")
                    continue
                except jira.JiraError as e:
                    msgs.append(f"Jira: {e}. Keeping the task among the proposals.")
        if mdir:
            props = load_proposals(mdir)
            props.append({"title": t["title"], "description": t.get("description", ""), "due": due,
                          "state": PROPOSED, "created": time.time()})
            save_proposals(mdir, props)
            n = len([p for p in props if p["state"] == PROPOSED])
            msgs.append(f"Jira proposal {len(props)}: {t['title']} — `jira ok {len(props)}` to create it"
                        + (f" ({n} waiting)" if n > 1 else ""))
    return msgs


def jira_command(s: Settings, mdir: Path | None, arg: str) -> list[str]:
    """`jira` = list proposals · `jira ok N|all` = create · `jira no N` = drop."""
    from . import jira
    props = load_proposals(mdir)
    verb, _, rest = arg.strip().partition(" ")
    if not verb:
        rows = [f"{i}. [{p['state']}] {p['title']}" + (f" (due {p['due']})" if p.get("due") else "")
                + (f" → {p['key']}" if p.get("key") else "") for i, p in enumerate(props, 1)]
        return rows or ["no Jira proposals in this meeting"]
    idx = [i for i, p in enumerate(props) if p["state"] == PROPOSED] if rest.strip() in ("all", "tutte", "") \
        else [int(x) - 1 for x in re.findall(r"\d+", rest)]
    msgs = []
    for i in idx:
        if not 0 <= i < len(props):
            msgs.append(f"proposal {i + 1} does not exist")
            continue
        p = props[i]
        if verb in ("ok", "yes", "create", "si", "sì", "crea"):
            if p["state"] != PROPOSED:
                msgs.append(f"{i + 1}: already {p['state']}")
                continue
            try:
                key, url = jira.create_issue(s, p["title"], p.get("description", ""), p.get("due"))
                p.update(state=CREATED, key=key, url=url)
                msgs.append(f"created {key}: {p['title']} — {url}")
            except jira.JiraError as e:
                msgs.append(f"{i + 1}: {e}")
        elif verb in ("no", "drop", "scarta"):
            p["state"] = DROPPED
            msgs.append(f"{i + 1}: dropped")
    if mdir:
        save_proposals(mdir, props)
    return msgs or ["usage: jira · jira ok N · jira ok all · jira no N"]
