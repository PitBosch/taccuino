"""Tray icon logic, independent of the operating system: state.json -> icon and menu, menu click -> control file.

The OS layers (`platforms/windows/tray.py`: Win32, `platforms/linux/tray.py`: StatusNotifierItem on D-Bus) only draw
what `TrayController` tells them. The tray never touches the recorder: it reads `state.json` and writes commands to
the same control file as the CLI.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from . import pause, wake
from .config import CONTROL_PATH, WAKE_PATH

OFFLINE_EXIT_SECONDS = 20.0  # the tray quits when the daemon has been gone this long
WAKE_MAX_AGE = 60.0  # an older wake-word event is not shown any more (e.g. the tray was restarted)


@dataclass(frozen=True)
class View:
    status: str   # "listening" | "recording" | "paused" | "skipping" | "off"
    tooltip: str


@dataclass(frozen=True)
class Item:
    id: str       # also the control command, except "open" (handled by the platform) and "quit"
    label: str
    enabled: bool = True


def view_for(state: dict | None, now: float | None = None) -> View:
    now = time.time() if now is None else now
    if not state:
        return View("off", "Taccuino: daemon not running")
    if state.get("recording"):
        mins = int((now - (state.get("since") or now)) // 60)
        return View("recording", f"Taccuino: recording ({mins} min)")
    if state.get("paused"):
        return View("paused", "Taccuino: " + pause.describe(state.get("pause_until"), now).removeprefix("⏸ "))
    if state.get("skipping"):
        return View("skipping", "Taccuino: skipping this call")
    return View("listening", "Taccuino: listening")


def menu_for(state: dict | None) -> list[Item]:
    view = view_for(state)
    live = view.status != "off"
    in_call = bool(state) and (state.get("recording") or bool(state.get("mic_users")))
    return [Item("pause 1h", "Pause 1 hour", live and view.status != "paused"),
            Item("skip", "Skip this call", live and in_call and view.status != "skipping"),
            Item("resume", "Resume", live and view.status == "paused"),
            Item("open", "Open notes folder"),
            Item("quit", "Quit Taccuino", live)]


class TrayController:
    def __init__(self, notes_dir: str | Path, read_state=None, control_path: Path = CONTROL_PATH,
                 wake_path: Path = WAKE_PATH):
        from .cli import _state
        self.notes_dir = Path(notes_dir)
        self.read_state = read_state or _state
        self.control_path = control_path
        self.wake_path = wake_path
        self.state: dict | None = None
        self.offline_since: float | None = None
        ev = wake.read_event(wake_path)
        self.wake_seen = ev["t"] if ev else 0.0  # events from before the tray started are not shown
        self.balloon: tuple[str, str] | None = None

    def poll(self, now: float | None = None) -> View:
        now = time.time() if now is None else now
        self.state = self.read_state()
        self.offline_since = (self.offline_since or now) if self.state is None else None
        ev = wake.read_event(self.wake_path)
        if ev and ev["t"] > self.wake_seen:
            self.wake_seen = ev["t"]
            if now - ev["t"] <= WAKE_MAX_AGE:
                self.balloon = wake.message(ev)
        return view_for(self.state, now)

    def take_balloon(self) -> tuple[str, str] | None:
        """(title, text) of a wake-word notification to show once, if one arrived since the last call."""
        b, self.balloon = self.balloon, None
        return b

    def should_exit(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return self.offline_since is not None and now - self.offline_since > OFFLINE_EXIT_SECONDS

    def menu(self) -> list[Item]:
        return menu_for(self.state)

    def send(self, item_id: str) -> bool:
        """Writes the command for a menu item to the control file (the daemon deletes it when it has read it)."""
        cmd = "pause " + pause.encode(pause.parse_deadline("1h")) if item_id == "pause 1h" else item_id
        if cmd.split()[0] not in ("pause", "skip", "resume", "quit"):
            return False
        self.control_path.parent.mkdir(parents=True, exist_ok=True)
        self.control_path.write_text(cmd)
        return True


def run(settings) -> None:
    from . import platforms
    platforms.run_tray(TrayController(settings.output_dir))
