"""Wake words: a silent notification when someone in the call says one of your words (your name, a project…).

The live worker calls `WakeWatch.check()` about once a second. It reads the lines committed to `live.jsonl` since the
last check (whoever transcribed them: the worker, the console or the captions), and for every line of the remote
participants that contains one of `wake_words` it:
  - appends the event to `<meeting>/wake.jsonl` (kept with the meeting),
  - writes it to `<data>/wake.json`, which the Windows tray shows as a balloon,
  - calls `platforms.notify` (Linux: `notify-send`).
Taccuino never plays sounds: the notification is always silent. Your own lines ("Me") never wake you.
Matching ignores case, accents and punctuation; a phrase ("budget review") matches as a sequence of whole words.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path

from . import platforms
from .config import CONFIG_PATH, WAKE_PATH, load_settings


def normalize(text: str) -> str:
    """Lowercase, no accents, words separated by single spaces: "Perché, Niccolò?" → "perche niccolo"."""
    t = unicodedata.normalize("NFKD", text)
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    return " ".join(re.findall(r"\w+", t))


def find(text: str, words: list[str]) -> list[str]:
    """The wake words (as written by the user) that occur in `text` as whole words."""
    hay = f" {normalize(text)} "
    out = []
    for w in words:
        n = normalize(w)
        if n and f" {n} " in hay and w not in out:
            out.append(w)
    return out


class WakeWatch:
    def __init__(self, lt, settings, wake_path: Path = WAKE_PATH, config_path: Path = CONFIG_PATH,
                 notify=None, clock=time.time):
        from .live import is_me
        self.lt, self.s = lt, settings
        self.is_me = is_me
        self.wake_path, self.config_path = wake_path, config_path
        self.notify = notify or platforms.notify
        self.clock = clock
        self.words: list[str] = [w for w in (settings.wake_words or []) if str(w).strip()]
        self.cooldown = float(settings.wake_cooldown_seconds)
        self._cfg_mtime = self._mtime()
        # lines already read; a worker restarted mid-call (or words added mid-call) does not ring for old lines.
        # None = no words: live.jsonl is not even read
        self.seen: int | None = len(lt.lines()) if self.words else None
        self.last: dict[str, float] = {}  # word → time of its last notification

    def _mtime(self) -> float:
        try:
            return self.config_path.stat().st_mtime
        except OSError:
            return 0.0

    def _reload(self):
        """`taccuino wake …` during a call takes effect at once."""
        m = self._mtime()
        if m != self._cfg_mtime:
            self._cfg_mtime = m
            try:
                s = load_settings()
                self.words = [w for w in (s.wake_words or []) if str(w).strip()]
                self.cooldown = float(s.wake_cooldown_seconds)
            except Exception:  # noqa: BLE001  a half-written config: keep the old words
                pass

    def check(self) -> list[dict]:
        self._reload()
        if not self.words:
            self.seen = None
            return []
        lines = self.lt.lines()
        if self.seen is None:
            self.seen = len(lines)
            return []
        new, self.seen = lines[self.seen:], len(lines)
        events = []
        for line in new:
            if self.is_me(line.speaker):
                continue
            hits = [w for w in find(line.text, self.words) if self.clock() - self.last.get(w, -1e18) >= self.cooldown]
            if not hits:
                continue
            now = self.clock()
            for w in hits:
                self.last[w] = now
            try:
                who = self.lt.who(line.speaker, at=line.start)
            except Exception:  # noqa: BLE001
                who = line.speaker
            ev = {"t": now, "words": hits, "speaker": who, "text": line.text.strip(), "at": line.start,
                  "meeting": self.lt.mdir.name}
            events.append(ev)
            self._emit(ev)
        return events

    def _emit(self, ev: dict):
        with open(self.lt.mdir / "wake.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        try:
            self.wake_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.wake_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.wake_path)
        except OSError:  # Windows: the tray may be reading it; the meeting log above has the event anyway
            pass
        title, body = message(ev)
        try:
            self.notify(title, body)
        except Exception as e:  # noqa: BLE001
            print(f"wake: notification failed ({e})", flush=True)
        print(f"wake: {', '.join(ev['words'])} ({ev['speaker']})", flush=True)


def message(ev: dict) -> tuple[str, str]:
    """Title and text of the notification (short: Windows balloons cut at 63/255 characters)."""
    words = ", ".join(f"“{w}”" for w in ev["words"])
    text = ev["text"] if len(ev["text"]) <= 200 else ev["text"][:199] + "…"
    return f"Taccuino: {words}"[:63], f"{ev['speaker']}: {text}"[:255]


def read_event(path: Path = WAKE_PATH) -> dict | None:
    try:
        ev = json.loads(path.read_text(encoding="utf-8"))
        return ev if isinstance(ev, dict) and "t" in ev and "words" in ev else None
    except (OSError, ValueError):
        return None
