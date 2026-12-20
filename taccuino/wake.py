"""Wake words: a silent notification when someone in the call says one of your words (your name, a project…).

The live worker calls `WakeWatch.check()` about once a second. It reads the lines committed to `live.jsonl` since the
last check (whoever transcribed them: the worker, the console or the captions), and for every line of the remote
participants that contains one of `wake_words` it:
  - appends the event to `<meeting>/wake.jsonl` (kept with the meeting),
  - writes its time to `<data>/wake.json`, which the Windows tray shows as a balloon,
  - calls `platforms.notify` (Linux: `notify-send`).
Taccuino never plays sounds: the notification is always silent and says "Wake: " with the word heard (no text from
the call, no speaker: the screen may be shared). Your own lines ("Me") never wake you, nor does a remote line said while you are
talking (your line overlaps it or ended less than TALKING_GRACE seconds before).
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

TALKING_GRACE = 3.0  # seconds after your own line during which a remote line does not wake you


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


def word_list(value) -> list[str]:
    """`wake_words` as a list: a hand-written string ("Anna, budget") is split at commas, not into letters."""
    if isinstance(value, str):
        value = value.split(",")
    return [" ".join(str(w).split()) for w in (value or []) if str(w).strip()]


class WakeWatch:
    def __init__(self, lt, settings, wake_path: Path = WAKE_PATH, config_path: Path = CONFIG_PATH,
                 notify=None, clock=time.time):
        from .live import is_me
        self.lt, self.s = lt, settings
        self.is_me = is_me
        self.wake_path, self.config_path = wake_path, config_path
        self.notify = notify or platforms.notify
        self.clock = clock
        self.words: list[str] = word_list(settings.wake_words)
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
            try:
                s = load_settings()
                words, cooldown = word_list(s.wake_words), float(s.wake_cooldown_seconds)
            except (Exception, SystemExit):  # noqa: BLE001  half-written config or bad profile (SystemExit):
                return  # keep the old words and read it again at the next check; never stop the live worker
            self._cfg_mtime, self.words, self.cooldown = m, words, cooldown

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
        mine = [(l.start, l.end) for l in lines if self.is_me(l.speaker)]
        events = []
        for line in new:
            if self.is_me(line.speaker) or self._talking(mine, line):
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

    @staticmethod
    def _talking(mine: list[tuple[float, float]], line) -> bool:
        """True when you were speaking at that moment (your line overlaps it or ended just before): you are already
        in the conversation, no need to be called."""
        return any(s <= line.end and e >= line.start - TALKING_GRACE for s, e in mine)

    def _emit(self, ev: dict):
        with open(self.lt.mdir / "wake.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        try:
            self.wake_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.wake_path.with_suffix(".tmp")
            # only the time and the words: what was said stays in the meeting folder
            tmp.write_text(json.dumps({"t": ev["t"], "words": ev["words"]}, ensure_ascii=False), encoding="utf-8")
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
    """Title and text of the notification: "Wake" and the word(s) heard, which you chose yourself. Nothing said in
    the call and no speaker: the screen may be shared, and notifications stay in the system's history."""
    words = ", ".join(str(w) for w in ev.get("words") or [])[:80]
    return "Taccuino", f"Wake: {words}" if words else "Wake"


def read_event(path: Path = WAKE_PATH) -> dict | None:
    try:
        ev = json.loads(path.read_text(encoding="utf-8"))
        return ev if isinstance(ev, dict) and "t" in ev and "words" in ev else None
    except (OSError, ValueError):
        return None
