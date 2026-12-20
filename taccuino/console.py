"""Interactive console: `taccuino` without arguments.

  r [min]        recap the last N minutes (default 5)
  t [min]        show the transcript of the last N minutes (default 5)
  n text         note: Haiku (the secretary) interprets it, puts it in the meeting note and prepares Jira tasks
                 ("n create task: …" creates it right away on your Jira; otherwise it is proposed)
  jira           Jira proposals · jira ok N | jira ok all · jira no N
  start [title]  start a manual recording · stop  stop it
  live           show/hide the transcribed lines as they arrive
  pause [30m|2h|until-tomorrow] · resume · skip   (skip = this call is not recorded, deleted)
  s              status · h  help · q  quit
  any other sentence → question to the LLM about the meeting (in progress or the last one); if you say who a voice
                 is ("Call A is Marco", "from 12:30 on Call A is Marco") the labels are fixed
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path

from .config import DATA_DIR, MEETINGS_DIR, load_settings
from .live import LiveTranscript
from .pipeline import Line, fmt_ts, user_notes_of

TTY = sys.stdout.isatty()


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if TTY else s


DIM, BOLD, RED, CYAN, YEL = (lambda s: _c("2", s)), (lambda s: _c("1", s)), (lambda s: _c("31", s)), \
    (lambda s: _c("36", s)), (lambda s: _c("33", s))


def _fmt(l: Line) -> str:
    from .live import is_me
    who = YEL(l.speaker) if is_me(l.speaker) else CYAN(l.speaker)
    return f"{DIM(fmt_ts(l.start))} {who}: {l.text}"


# commands also accepted with a slash (/recap, /note …); the Italian names of older versions still work
RECAP_CMDS = ("r", "recap", "summary", "riassumi", "riassunto")
TRANSCRIPT_CMDS = ("t", "transcript", "trascrizione")
NOTE_CMDS = ("n", "note", "nota")
STATUS_CMDS = ("s", "status", "stato")
HELP_CMDS = ("h", "help", "?", "aiuto")
QUIT_CMDS = ("q", "quit", "exit", "esci")
SLASH_ALIASES = {*RECAP_CMDS, *TRANSCRIPT_CMDS, *NOTE_CMDS, *STATUS_CMDS, *HELP_CMDS, *QUIT_CMDS,
                 "start", "stop", "split", "live", "jira", "pause", "resume", "skip"}


class Console:
    def __init__(self):
        from .cli import _state
        self._state = _state
        self.s = load_settings()
        self.lock = threading.Lock()
        self.live: LiveTranscript | None = None
        self.show_live = True
        self.stop_ev = threading.Event()

    # ---------- which meeting ----------
    def meeting(self) -> tuple[Path | None, dict | None]:
        st = self._state()
        if st and st["recording"]:
            return Path(st["meeting_dir"]), st
        dirs = sorted(p.parent for p in MEETINGS_DIR.glob("*/meta.json"))
        return (dirs[-1] if dirs else None), st

    def _lt(self, mdir: Path) -> LiveTranscript:
        if not self.live or self.live.mdir != mdir:
            asr = self.live.asr if self.live else None  # the model stays loaded from one meeting to the next
            self.live = LiveTranscript(mdir, self.s)
            self.live.asr = asr
        return self.live

    def lines(self, final_ok=True) -> tuple[list[Line], Path | None, bool]:
        """Lines of the current meeting (updated) or of the last meeting."""
        mdir, st = self.meeting()
        if not mdir:
            return [], None, False
        recording = bool(st and st["recording"])
        if not recording and final_ok and (mdir / "transcript.json").exists():
            return [Line(**d) for d in json.loads((mdir / "transcript.json").read_text())], mdir, False
        lt = self._lt(mdir)
        with self.lock:
            if lt.asr is None and not lt.driver_alive():  # with a live worker running nothing is loaded here
                self.info("loading the transcription model …")
            lt.update(final=not recording)
        return lt.clean_lines(), mdir, recording

    # ---------- output ----------
    # Layout while waiting for a command:   [corrected lines …] / [grey draft that updates] / [prompt]
    waiting = False
    draft = ""
    _drawn = False
    _backlog: list[str] = []
    _draw_lock = threading.Lock()

    def _draw(self, permanent: list[str] = (), draft: str | None = None):
        with self._draw_lock:
            if draft is not None:
                self.draft = draft
            if not self.waiting or not TTY:
                self._backlog += list(permanent)
                return
            try:
                import readline
                buf = readline.get_line_buffer()
            except Exception:  # noqa: BLE001
                buf = ""
            w = max(20, shutil.get_terminal_size().columns - 1)
            out = ("\033[1A" if self._drawn else "") + "\r\033[J"
            for p in permanent:
                out += p + "\n"
            d = " ".join(self.draft.split()) if self.show_live else ""
            if d:
                out += DIM("… " + (d if len(d) <= w - 2 else "…" + d[-(w - 3):])) + "\n"
            self._drawn = bool(d)
            sys.stdout.write(out + self.prompt() + buf)
            sys.stdout.flush()

    def say(self, msg: str):
        """Prints above the prompt without disturbing what the user is typing."""
        self._draw([msg])

    # Output hooks: the simple console prints, the TUI (tui.py) redefines them.
    def out(self, text: str):
        print(text, flush=True)

    def info(self, msg: str):
        print(DIM(msg), flush=True)

    def error(self, msg: str):
        print(RED(msg), flush=True)

    def answer(self, text: str, secs: float):
        if TTY:
            text = re.sub(r"\*\*(.+?)\*\*", lambda m: BOLD(m.group(1)), text)
        print(text + "\n" + DIM(f"({secs:.0f}s)"), flush=True)

    @contextlib.contextmanager
    def thinking(self, label: str = "the LLM is thinking"):
        print(DIM(f"… {label}"), flush=True)
        try:
            yield
        finally:
            print("\033[1A\033[K" if TTY else "", end="", flush=True)

    def cancelled(self) -> bool:
        """Redefined by the TUI (Esc cancels the incoming answer)."""
        return False

    def prompt(self) -> str:
        st = self._state()
        if not st:
            head = RED("✕ daemon off")
        elif st["recording"]:
            el = int(time.time() - st["since"])
            head = RED("●") + f" {el // 60:02d}:{el % 60:02d}"
        else:
            head = DIM("○")
        if st and st.get("processing"):
            head += DIM(" ⟳")
        return f"{head} › "

    # ---------- streaming transcription (only while the console is open) ----------
    def _bg(self):
        """Shows the live lines. Normally the daemon's live worker transcribes and here we only read;
        if there is no worker (live_transcribe off), the console transcribes itself."""
        from .live import Cleaner
        cleaning = threading.Event()
        last_speech = time.time()
        shown: set[int] = set()
        cur_dir = None
        while not self.stop_ev.wait(0.2):
            mdir, st = self.meeting()
            if not (st and st["recording"] and mdir):
                if self.draft:
                    self._draw(draft="")
                continue
            lt = self._lt(mdir)
            first = cur_dir != mdir
            if first:
                shown, cur_dir = set(), mdir
            try:
                lt.watch()
                if lt.driver_alive():
                    draft, trailing = lt.shared_draft(), 1.0
                else:
                    with self.lock:
                        if lt.asr is None:
                            self.say(DIM("loading the transcription model …"))
                            lt.load()
                            if time.time() - st["since"] - lt.cursor > 60:
                                self.say(DIM("catching up on the audio already recorded …"))
                                lt.update()
                        _, draft, trailing = lt.step()
            except Exception as e:  # noqa: BLE001
                self.say(RED(f"live transcription: {e}"))
                self.stop_ev.wait(5)
                continue
            if trailing < 0.3:
                last_speech = time.time()
            lines, fixed, names = lt.lines(), lt.cleaned(), lt.names()
            new = [i for i in sorted(fixed) if i not in shown and i < len(lines)]
            if first:  # on opening only the last lines
                shown.update(new[:-10])
                new = new[-10:]
            shown.update(new)
            out = [_fmt(Line(lines[i].start, lines[i].end, lt.who(lines[i].speaker, names, lines[i].start), fixed[i]))
                   for i in new if fixed[i]]
            raw = " ".join(lines[i].text for i in range(len(lines)) if i not in fixed)
            self._draw(out if self.show_live else [], draft=(raw + " " + draft).strip())
            if lt.driving and not cleaning.is_set():
                if Cleaner(lt).due(last_speech):
                    cleaning.set()

                    def work(lt=lt):
                        try:
                            Cleaner(lt).run()
                        finally:
                            cleaning.clear()
                    threading.Thread(target=work, daemon=True).start()

    # ---------- commands ----------
    def window(self, lines: list[Line], minutes: float) -> list[Line]:
        if not lines:
            return []
        end = max(l.end for l in lines)
        return [l for l in lines if l.end >= end - minutes * 60]

    def claude(self, question: str, lines: list[Line], scope: str, mdir: Path):
        from .summarize import ask
        if not lines:
            self.info("nothing to recap: no speech transcribed.")
            return
        notes = user_notes_of(mdir)
        text = "\n".join(f"[{fmt_ts(l.start)}] {l.speaker}: {l.text}" for l in lines)
        if notes:
            text = f"THE USER'S NOTES:\n{notes}\n\n{text}"
        t = time.time()
        try:
            with self.thinking():
                out = ask(self.s, text, question, scope)
        except Exception as e:  # noqa: BLE001
            self.error(f"LLM not available: {e}")
            return
        if self.cancelled():
            return
        from .live import apply_names, parse_names, parse_renames
        from .speakers import is_call
        lt = self._lt(mdir)
        voices = {l.speaker for l in lt.lines() + lines if is_call(l.speaker)} - {"Call"}  # raw labels too
        found, timed = parse_names(out, voices), parse_renames(out, voices)
        out = re.sub(r"(?im)^\W*(?:NAME|NOME)\W*\|.*\n?", "", out).strip()  # the tag is for us, not for the user
        if found or timed:
            apply_names(lt, found, timed)
            out += "\n" + ", ".join([f"{k} → {v}" for k, v in found.items()]
                                    + [f"{r['speaker']} → {r['name']} (from {fmt_ts(r['from'])})" for r in timed])
        self.answer(out, time.time() - t)

    def handle(self, line: str) -> bool:
        from .cli import _send
        from .summarize import RECAP
        verb, _, arg = line.strip().partition(" ")
        v = verb.lower()
        if v.startswith("/"):
            v = v[1:]
            if v not in SLASH_ALIASES:
                self.error(f"unknown command: /{v}  (/help for the list)")
                return True
        if v in QUIT_CMDS:
            return False
        if v in HELP_CMDS:
            self.info(__doc__.split("\n", 2)[2].rstrip())
        elif v in STATUS_CMDS:
            from .cli import main
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                main(["status"])
            self.info(buf.getvalue().rstrip())
        elif v in RECAP_CMDS:
            mins = float(arg) if arg.strip() else 5
            lines, mdir, rec = self.lines()
            scope = f"of the last {mins:g} minutes of the {'ongoing ' if rec else ''}meeting"
            self.claude(RECAP, self.window(lines, mins), scope, mdir)
        elif v in TRANSCRIPT_CMDS:
            mins = float(arg) if arg.strip() else 5
            lines, _, _ = self.lines()
            rows = [_fmt(l) for l in self.window(lines, mins)]
            self.out("\n".join(rows)) if rows else self.info("(no speech)")
        elif v in NOTE_CMDS:
            if not arg.strip():
                self.error("type the text of the note: n <text>")
                return True
            st = self._state()
            mdir, el = None, None
            if st and st["recording"]:
                mdir, el = Path(st["meeting_dir"]), time.time() - st["since"]
                with open(mdir / "notes.txt", "a") as f:
                    f.write(f"- [{fmt_ts(el)}] {arg.strip()}\n")
            self.info("note saved, passing it to the secretary …" if mdir else
                      "no meeting in progress: using it only for Jira …")
            text = arg.strip()

            def secretary(text=text, mdir=mdir, el=el):
                from .secretary import handle_note
                t = time.time()
                self.answer("\n".join(handle_note(self.s, text, mdir, el)), time.time() - t)
            threading.Thread(target=secretary, daemon=True).start()
        elif v == "jira":
            from .secretary import jira_command
            mdir, _ = self.meeting()
            t = time.time()
            with self.thinking("Jira"):
                msgs = jira_command(self.s, mdir, arg)
            self.answer("\n".join(msgs), time.time() - t)
        elif v == "start":
            _send(f"start {arg}".strip()); self.info("● recording started")
        elif v == "stop":
            _send("stop"); self.info("■ recording stopped: full transcript and notes in a few minutes")
        elif v in ("pause", "resume", "skip"):
            from .cli import main
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    main([v, *([arg] if arg.strip() else [])])
            except SystemExit as e:
                buf.write(str(e.code))
            self.info(buf.getvalue().rstrip())
        elif v == "split":
            _send(f"split {arg}".strip()); self.info("✂ recording split: the new meeting starts now")
        elif v == "live":
            self.show_live = not self.show_live
            self.info(f"live lines {'shown' if self.show_live else 'hidden'}")
        elif line.strip():
            self.question(line.strip())
        return True

    def question(self, q: str):
        lines, mdir, rec = self.lines()
        self.claude(q, lines, "of the meeting in progress so far" if rec else "of the last meeting", mdir)

    def run(self):
        try:
            import readline
            hist = DATA_DIR / "console_history"
            try:
                readline.read_history_file(hist)
            except (FileNotFoundError, OSError):
                pass
            def ready():
                self.waiting = True
            readline.set_pre_input_hook(ready)
        except ImportError:
            readline, hist = None, None
        st = self._state()
        print(BOLD("taccuino") + DIM("  r = recap 5 min · t = transcript · n = note · h = help · q = quit"))
        if not st:
            print(RED("the daemon is not running: ") + "taccuino install-service")
        mdir, st = self.meeting()
        if st and st["recording"] and mdir:
            behind = (time.time() - st["since"]) - self._lt(mdir).cursor
            if behind > 60:
                print(DIM(f"catching up on {behind / 60:.0f} min of audio already recorded…"))
        threading.Thread(target=self._bg, daemon=True).start()
        try:
            while True:
                with self._draw_lock:
                    for p in self._backlog:
                        print(p)
                    self._backlog.clear()
                    self._drawn = False
                    self.waiting = not readline  # with readline the pre-input hook sets it, once the prompt is drawn
                try:
                    line = input(self.prompt())
                except EOFError:
                    print()
                    break
                except KeyboardInterrupt:
                    print()
                    continue
                finally:
                    with self._draw_lock:
                        self.waiting, self._drawn = False, False
                try:
                    if not self.handle(line):
                        break
                except KeyboardInterrupt:
                    print(DIM("cancelled"))
                except SystemExit as e:
                    print(RED(str(e)))
                except Exception as e:  # noqa: BLE001
                    print(RED(f"error: {e}"))
        finally:
            self.stop_ev.set()
            if readline and hist:
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                readline.set_history_length(500)
                readline.write_history_file(hist)


def run():
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    from .updates import startup_notices
    for n in startup_notices():
        print(f"  {n}")
    Console().run()
