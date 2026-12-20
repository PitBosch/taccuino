"""Claude Code-style interface (prompt_toolkit): output scrolling above, rounded input box at the bottom,
status bar, spinner while Haiku thinks, /slash commands with suggestions.

Reuses all the logic of `console.Console` (live streaming, Haiku corrections, commands): only the view is here.
"""
from __future__ import annotations

import contextlib
import queue
import re
import textwrap
import threading
import time

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import ConditionalContainer, HSplit, Layout, VSplit, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.processors import AfterInput, BeforeInput
from prompt_toolkit.filters import Condition
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.styles import Style

from .config import DATA_DIR
from .console import BOLD, DIM, HELP_CMDS, QUIT_CMDS, Console

# (command, arguments, description) — shown in the menu below the box when you type "/"
COMMANDS = [
    ("/recap", "[min]", "recap the last N minutes (default 5)"),
    ("/transcript", "[min]", "transcript of the last N minutes"),
    ("/note", "<text>", "note for the secretary (Haiku): note + Jira tasks"),
    ("/jira", "[ok N|no N]", "the secretary's Jira proposals: create or drop"),
    ("/start", "[title]", "start a manual recording"),
    ("/stop", "", "stop the recording"),
    ("/pause", "[30m|2h|until-tomorrow]", "no automatic recording for a while (stops and keeps the current one)"),
    ("/resume", "", "automatic recording on again"),
    ("/skip", "", "this call must not be recorded: deletes the recording and ignores the mic until released"),
    ("/split", "[title]", "close the meeting and open another right away (back-to-back calls)"),
    ("/live", "", "show/hide the live transcript"),
    ("/status", "", "daemon status"),
    ("/help", "", "list of commands"),
    ("/quit", "", "close taccuino"),
]

HELP = """Commands (also without the slash: r, t, n, s, h, q)
  /recap [min]        recap of the last N minutes (default 5)         r 10
  /transcript [min]   transcript of the last N minutes                t 2
  /note <text>        note for the secretary                          n budget to review
                      "n create task: …" creates a task on your Jira right away; otherwise it is proposed
  /jira [ok N|no N]   Jira proposals: list · create · drop            jira ok 1
  /start [title]      manual recording · /stop stops it
  /split [title]      back-to-back calls: close this meeting and open another right away
  /pause [30m|2h|until-tomorrow]  no automatic recording · /resume · /skip deletes this call's recording
  /live               show/hide the live transcript
  /status · /help · /quit
Any other sentence is a question to the LLM about the meeting (in progress or the last one).
Tab completes commands · ↑↓ history · Esc cancels the incoming answer · Ctrl-D quits"""
WORKING = "Working"

SPIN = "·✢✳✶✻✽✻✶✳✢"
ORANGE = "\033[38;5;209m"
GREY = "\033[38;5;245m"
RESET = "\033[0m"

STYLE = Style.from_dict({
    "border": "#888888",
    "prompt": "bold",
    "placeholder": "#6c6c6c italic",
    "footer": "#8a8a8a",
    "rec": "#ff5f5f bold",
    "model": "#8a8a8a",
    "draft": "#7a7a7a italic",
    "spinner": "#ff875f",
    "menu": "#8a8a8a",
    "menu.sel": "#d7afff bold",
    "menu.desc": "#6c6c6c",
})


class TUI(Console):
    def __init__(self):
        super().__init__()
        self.jobs: queue.Queue[str] = queue.Queue()
        self.busy: str | None = None       # spinner label
        self.busy_since = 0.0
        self._cancel = threading.Event()
        self.menu_sel = 0
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.buf = Buffer(history=FileHistory(str(DATA_DIR / "tui_history")), multiline=False,
                          accept_handler=self._accept, on_text_changed=lambda _: setattr(self, "menu_sel", 0))
        self.app = self._build()

    # ---------- output (above the box) ----------
    def _emit(self, text: str):
        print(text, flush=True)  # patch_stdout prints it above the interface
        self._refresh()

    def _refresh(self):
        try:
            self.app.invalidate()
        except Exception:  # noqa: BLE001
            pass

    def out(self, text: str):
        self._emit(text)

    def info(self, msg: str):
        lines = msg.split("\n")
        self._emit("\n".join(DIM(("  ⎿  " if i == 0 else "     ") + l) for i, l in enumerate(lines)))

    def error(self, msg: str):
        self._emit(f"  ⎿  \033[31m{msg}{RESET}")

    def answer(self, text: str, secs: float):
        text = re.sub(r"\*\*(.+?)\*\*", lambda m: BOLD(m.group(1)), text.strip())
        w = max(30, self.app.output.get_size().columns - 3)
        rows = []
        for r in text.split("\n"):  # wrap with indent, like Claude Code
            ind = re.match(r"^(\s*(?:[-*•]|\d+[.)])?\s*)", r).group(1)
            rows += textwrap.wrap(r, w, subsequent_indent=" " * len(ind)) or [""]
        body = "\n".join(("⏺ " if i == 0 else "  ") + r for i, r in enumerate(rows))
        self._emit(body + "\n" + DIM(f"  ({secs:.0f}s · Haiku)") + "\n")

    def _draw(self, permanent=(), draft=None):
        """Final live lines → scrollback; the draft stays in the grey line above the box."""
        if draft is not None:
            self.draft = draft
        for p in permanent:
            self._emit("  " + p)
        self._refresh()

    @contextlib.contextmanager
    def thinking(self, label: str = "Thinking"):
        prev = self.busy
        self.busy, self.busy_since = label, time.time()
        self._refresh()
        try:
            yield
        finally:
            self.busy = prev
            self._refresh()

    def cancelled(self) -> bool:
        return self._cancel.is_set()

    # ---------- commands (in a thread: the interface stays responsive) ----------
    def _accept(self, buf: Buffer) -> bool:
        text = buf.text.strip()
        if not text:
            return False
        self._emit(f"{GREY}> {text}{RESET}")
        v = text.split(" ", 1)[0].lower().lstrip("/")
        if v in QUIT_CMDS:  # right away, even if another command is running
            self.app.exit()
        elif v in HELP_CMDS:
            self.info(HELP)
        elif v == "live":
            super().handle(text)
        else:
            if self.busy:
                self.info("queued after the running command…")
            self.jobs.put(text)
        return False  # clears the buffer (and saves it to history)

    def _worker(self):
        while True:
            text = self.jobs.get()
            self._cancel.clear()
            self.busy, self.busy_since = WORKING, time.time()
            self._refresh()
            try:
                if not self.handle(text):
                    self.app.exit()
                    return
            except SystemExit as e:
                self.error(str(e))
            except Exception as e:  # noqa: BLE001
                self.error(f"error: {e}")
            finally:
                self.busy = None
                self._refresh()

    def handle(self, line: str) -> bool:
        v = line.strip().split(" ", 1)[0].lower()
        if v.lstrip("/") in HELP_CMDS:
            self.info(HELP)
            return True
        return super().handle(line)

    # ---------- view ----------
    def _matches(self) -> list[tuple[str, str, str]]:
        t = self.buf.text
        if not t.startswith("/") or " " in t:
            return []
        return [c for c in COMMANDS if c[0].startswith(t.lower())]

    def _status(self):
        st = self._state()
        if not st:
            left = [("class:rec", " ✕ daemon off"), ("class:footer", " · taccuino install-service")]
        elif st.get("paused") and not st["recording"]:
            from .pause import describe
            left = [("class:rec", f" {describe(st.get('pause_until'))}")]
        elif st["recording"]:
            el = int(time.time() - st["since"])
            apps = ", ".join(st.get("apps") or []) or ("manual" if st.get("manual") else "")
            left = [("class:rec", f" ● REC {el // 60:02d}:{el % 60:02d}"),
                    ("class:footer", f" · {apps}" if apps else "")]
        else:
            left = [("class:footer", " ○ skipping this call" if st.get("skipping") else " ○ listening")]
        if st and st.get("processing"):
            q = st.get("queue") or 0
            left.append(("class:footer", f" · ⟳ processing{f' (+{q})' if q else ''}"))
        if not self.show_live:
            left.append(("class:footer", " · live hidden"))
        return left

    def _spinner(self):
        el = time.time() - self.busy_since
        g = SPIN[int(el * 8) % len(SPIN)]
        esc = " · esc to cancel" if self.busy != WORKING else ""
        return ANSI(f"{ORANGE}{g} {self.busy}…{RESET} {GREY}({el:.0f}s{esc}){RESET}")

    def _draft_text(self):
        d = " ".join(self.draft.split())
        w = max(20, self.app.output.get_size().columns - 4)
        if len(d) > w:
            d = "…" + d[-(w - 1):]
        return [("class:draft", f"  {d}")]

    def _menu(self):
        out = []
        for i, (cmd, args, desc) in enumerate(self._matches()):
            sel = i == self.menu_sel
            out += [("class:menu.sel" if sel else "class:menu", f"  {cmd:<15}"),
                    ("class:menu.desc", f"{args:<10}{desc}\n")]
        return out

    def _build(self) -> Application:
        kb = KeyBindings()
        menu_open = Condition(lambda: bool(self._matches()))

        @kb.add("tab")
        def _(e):
            m = self._matches()
            if m:
                cmd = m[min(self.menu_sel, len(m) - 1)][0]
                self.buf.document = Document(cmd + " ", len(cmd) + 1)

        @kb.add("down", filter=menu_open)
        def _(e):
            self.menu_sel = (self.menu_sel + 1) % len(self._matches())

        @kb.add("up", filter=menu_open)
        def _(e):
            self.menu_sel = (self.menu_sel - 1) % len(self._matches())

        @kb.add("enter", filter=menu_open)
        def _(e):
            m = self._matches()
            cmd = m[min(self.menu_sel, len(m) - 1)][0]
            if self.buf.text.lower() != cmd:
                self.buf.document = Document(cmd, len(cmd))
            self.buf.validate_and_handle()

        @kb.add("escape", eager=True)
        def _(e):
            if self.busy and self.busy != WORKING:
                self._cancel.set()
                self.busy = None
                self.info("cancelled")
            elif self.buf.text:
                self.buf.reset()

        @kb.add("c-c")
        def _(e):
            if self.buf.text:
                self.buf.reset()
            else:
                self.info("Ctrl-D or /quit to quit")

        @kb.add("c-d")
        def _(e):
            if not self.buf.text:
                e.app.exit()

        def hint():
            if self.buf.text:
                return []
            return [("class:placeholder", "r recap · t transcript · n note · /help  —  or ask a question")]

        border = "class:border"
        box = HSplit([
            VSplit([Window(width=1, char="╭", style=border), Window(char="─", style=border, height=1),
                    Window(width=1, char="╮", style=border)], height=1),
            VSplit([
                Window(FormattedTextControl([(border, "│ ")]), width=2),
                Window(BufferControl(self.buf, input_processors=[
                    BeforeInput([("class:prompt", "> ")]),
                    AfterInput(lambda: hint())]),  # grey hint when the box is empty
                    height=1, wrap_lines=False),
                Window(width=2, content=FormattedTextControl([(border, " │")])),
            ], height=1),
            VSplit([Window(width=1, char="╰", style=border), Window(char="─", style=border, height=1),
                    Window(width=1, char="╯", style=border)], height=1),
        ])
        root = HSplit([
            ConditionalContainer(Window(FormattedTextControl(self._draft_text), height=1),
                                 filter=Condition(lambda: bool(self.draft.strip()) and self.show_live)),
            ConditionalContainer(Window(FormattedTextControl(self._spinner), height=1),
                                 filter=Condition(lambda: bool(self.busy))),
            box,
            ConditionalContainer(Window(FormattedTextControl(self._menu), dont_extend_height=True),
                                 filter=menu_open),
            VSplit([Window(FormattedTextControl(self._status), height=1),
                    Window(FormattedTextControl([("class:model", "Haiku ")]), height=1,
                           dont_extend_width=True)]),
        ])
        return Application(layout=Layout(root, focused_element=self.buf), key_bindings=kb, style=STYLE,
                           full_screen=False, mouse_support=False, refresh_interval=0.25, erase_when_done=True)

    def run(self):
        print(BOLD("✻ taccuino") + DIM("  local meeting notes · /help for the commands"))
        st = self._state()
        if not st:
            print(DIM("  ⎿  ") + "\033[31mthe daemon is not running:\033[0m taccuino install-service")
        from .updates import startup_notices
        for n in startup_notices():
            print(DIM("  ⎿  ") + n)
        mdir, st = self.meeting()
        if st and st["recording"] and mdir:
            behind = (time.time() - st["since"]) - self._lt(mdir).cursor
            if behind > 60:
                print(DIM(f"  ⎿  catching up on {behind / 60:.0f} min of audio already recorded…"))
        print()
        threading.Thread(target=self._bg, daemon=True).start()
        threading.Thread(target=self._worker, daemon=True).start()
        try:
            with patch_stdout(raw=True):
                self.app.run()
        finally:
            self.stop_ev.set()


def run():
    TUI().run()
