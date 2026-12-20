"""Process started by the daemon for the length of a call: `taccuino live-worker DIR`.

- transcribes in streaming (draft + committed sentences) and has Haiku correct them in the pauses, so console and
  captions only read files and open instantly;
- every `live_notes_minutes` Haiku reads what was said and adds focused NOTES to the meeting note,
  already in the right subfolder of ~/Documents/Taccuino (Claude chooses it on the first pass).
At the end of the call the daemon stops it and the full pipeline (final notes) rewrites the same note.
"""
from __future__ import annotations

import json
import re
import signal
import threading
import time
from datetime import datetime
from pathlib import Path

from .config import load_settings
from .live import Cleaner, LiveTranscript
from .pipeline import fmt_ts

NOTES_PROMPT = """You are following one of the user's meetings live ("Me"; "Call", "Call A", "Call B", … or a name =
remote participants; the "Call X" voices are recognised from the sound and can be wrong).
Every few minutes you get the new transcript (automatic, already cleaned, may contain errors) and take notes.

Write ONLY new, focused and precise notes the user will want to find again: decisions, commitments and to-dos
(who/what/by when), numbers, dates, names, problems raised, open questions, important changes of topic.
No generic sentences ("there was a discussion about…"), no repeating notes already taken, no inventions.
Do not comment on the transcription quality and do not write that something "is not clear": if a point is too
confused to be useful, simply do not note it. In actions omit "when" if it was not said.
If there is nothing in the new transcript worth a note, reply only: NOTHING

Vocabulary (correct spelling of recurring names and terms): {vocab}

{folder_rule}
Reply in this format, with titles and notes written in the language of the meeting (keywords stay in English):
TITLE: <provisional title, max 8 words>
FOLDER: <subfolder>
- <note>
- [ ] <action: who — what[ — by when]>

Do not use tools.

NOTES ALREADY TAKEN:
{prev}

THE USER'S NOTES:
{user}

NEW TRANSCRIPT ({span}):
{new}
"""

FOLDER_FIRST = """Also choose FOLDER, the subfolder where the note is filed: one of the existing ones if the
meeting fits (same project, client, team or topic), otherwise a new one, short and generic enough to hold
similar future meetings (e.g. "Work/Project Alpha", "Clients/Acme"). Max 2 levels.
Existing folders: {folders}"""
FOLDER_KEEP = 'Current folder: "{folder}". Repeat it unchanged, unless it is clearly wrong.'
NONE = "(none)"


class LiveNotes:
    def __init__(self, lt: LiveTranscript):
        self.lt, self.s = lt, lt.s
        self.mdir = lt.mdir
        self.path = self.mdir / "live_notes.md"
        self.upto = 0.0  # up to where (seconds) the transcript has already been read
        self.last = time.time()

    def _meta(self) -> dict:
        try:
            return json.loads((self.mdir / "meta.json").read_text())
        except (FileNotFoundError, ValueError):
            return {}

    def _update_meta(self, **kw):
        m = self._meta()
        m.update(kw)
        (self.mdir / "meta.json").write_text(json.dumps(m, indent=1))

    def due(self) -> bool:
        return self.s.live_notes_minutes > 0 and time.time() - self.last >= self.s.live_notes_minutes * 60

    def run(self, final: bool = False):
        from .summarize import choose_folder, clean_folder, existing_folders
        from . import llm
        self.last = time.time()
        lines = [l for l in self.lt.clean_lines() if l.end > self.upto]
        words = sum(len(l.text.split()) for l in lines)
        if words < (5 if final else 25):  # too little to be worth a note
            return
        meta = self._meta()
        folder = meta.get("folder", "")
        root = Path(self.s.output_dir)
        prev = self.path.read_text().strip() if self.path.exists() else NONE
        from .pipeline import user_notes_of
        user = user_notes_of(self.mdir) or NONE
        span = f"{fmt_ts(lines[0].start)}–{fmt_ts(lines[-1].end)}"
        new = "\n".join(f"[{fmt_ts(l.start)}] {l.speaker}: {l.text}" for l in lines)
        if not folder:  # first pass: Haiku looks at what is in the archive and chooses (with a reason)
            try:
                folder, why = choose_folder(self.s, new, user if user != NONE else "")
                self._update_meta(folder=folder, folder_reason=why)
                self.lt.refresh_vocab()  # from now on the ASR uses that folder's vocabulary
            except Exception as e:  # noqa: BLE001
                print(f"folder choice: {e}", flush=True)  # fallback: the notes call chooses it
        rule = FOLDER_KEEP.format(folder=folder) if folder else FOLDER_FIRST.format(
            folders=", ".join(f'"{f}"' for f in existing_folders(root, self.s.exclude_folders)) or NONE)
        try:
            from .vocab import prompt_text
            out = llm.run_llm(self.s, NOTES_PROMPT.format(folder_rule=rule, vocab=prompt_text(self.s, folder=folder or None) or "-", prev=prev[-4000:], user=user,
                                                         span=span, new=new), timeout=120)
        except Exception as e:  # noqa: BLE001
            print(f"live notes: LLM not available ({e})", flush=True)
            return
        self.upto = lines[-1].end
        title, bullets = meta.get("live_title", ""), []
        for row in out.splitlines():
            r = row.strip()
            if m := re.match(r"^\W*(?:TITLE|TITOLO)\W*:\s*(.+)$", r, re.I):
                title = m.group(1).strip().strip('"*# ')
            elif m := re.match(r"^\W*(?:FOLDER|CARTELLA)\W*:\s*(.+)$", r, re.I):
                folder = folder or clean_folder(m.group(1).strip().strip('"*`'))
            elif r.startswith(("- ", "* ", "• ")):
                bullets.append("- " + r[2:].strip())
        if bullets:
            with open(self.path, "a") as f:
                f.write(f"\n**{span}**\n" + "\n".join(bullets) + "\n")
        self._update_meta(folder=folder, live_title=title)
        if self.path.exists():  # the provisional note is created only once there is at least one note
            self._write_note(title, folder)
        print(f"live notes: +{len(bullets)} ({span}) → {folder or '.'}", flush=True)

    def _write_note(self, title: str, folder: str):
        """Provisional note in the chosen folder; at the end of the call the pipeline rewrites it in full."""
        from .pipeline import _slug
        meta = self._meta()
        started = datetime.fromtimestamp(meta.get("started", time.time()))
        old = Path(meta["output"]) if meta.get("output") else None
        want = Path(self.s.output_dir) / folder
        out = old if old and old.parent == want else want / f"{started:%Y-%m-%d %H.%M} - {_slug(title or 'Meeting')}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        notes = self.path.read_text().strip() if self.path.exists() else "_(no notes yet)_"
        why = meta.get("folder_reason")
        where = f"*Folder `{folder or '/'}`: {why}*\n\n" if why else ""
        out.write_text(f"# {title or 'Meeting'}\n\n*{started:%d/%m/%Y %H:%M} · in progress…*\n\n{where}"
                       f"## Claude's notes during the meeting\n{notes}\n")
        if old != out:
            if old and old.exists():
                old.unlink()  # the folder changed: move the provisional note
            self._update_meta(output=str(out))


def run(mdir: str):
    s = load_settings()
    lt = LiveTranscript(Path(mdir), s)
    notes = LiveNotes(lt)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    cleaning = threading.Event()
    noting = threading.Event()
    last_speech = time.time()
    watched = False

    def bg(ev: threading.Event, fn):
        ev.set()

        def go():
            try:
                fn()
            finally:
                ev.clear()
        threading.Thread(target=go, daemon=True).start()

    from .wake import WakeWatch
    wake = WakeWatch(lt, s)
    last_wake = 0.0
    lt.beat()
    lt.load()
    print(f"live: streaming transcription of {Path(mdir).name}", flush=True)
    stop_file = lt.mdir / "live.stop"  # the daemon creates it at the end of the call (works on Windows too)
    while not stop.is_set():
        if stop_file.exists():
            break
        lt.beat()
        try:
            watched = lt.viewer_active()
            _, _, trailing = lt.step(want_draft=watched)
        except Exception as e:  # noqa: BLE001
            print(f"live: {e}", flush=True)
            stop.wait(3)
            continue
        if trailing < 0.3:
            last_speech = time.time()
        if time.time() - last_wake >= 1.0:
            last_wake = time.time()
            try:
                wake.check()
            except Exception as e:  # noqa: BLE001  never let the wake words stop the transcription
                print(f"wake: {e}", flush=True)
        if not cleaning.is_set() and Cleaner(lt).due(last_speech):
            bg(cleaning, Cleaner(lt).run)
        if notes.due() and not noting.is_set() and not cleaning.is_set():
            def clean_then_note():  # same round: first correct, then take notes on the corrected text
                Cleaner(lt).run()
                notes.run()
            bg(noting, clean_then_note)
        stop.wait(0.25 if watched else 0.6)
    # end of call: last correction and last round of notes, then exit (the final pipeline does the rest)
    for ev in (cleaning, noting):
        while ev.is_set():
            time.sleep(0.2)
    try:
        lt.update(final=True)  # the last bit of audio after the last pause
        Cleaner(lt).run()
        notes.run(final=True)
    except Exception as e:  # noqa: BLE001
        print(f"live: closing: {e}", flush=True)
    (lt.mdir / "live.driver").unlink(missing_ok=True)
    stop_file.unlink(missing_ok=True)
