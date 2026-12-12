"""Pause of the automatic recording: deadline parsing, persistence and the text shown by `status`.

`<data>/pause.json` holds `{"until": <epoch seconds or null>}`; null = until `taccuino resume`. The file survives a
daemon restart. A manual `taccuino start` is never blocked by a pause (it is an explicit request).
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

FOREVER = "forever"  # control-file token for "until resume"
_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
_DURATION = re.compile(r"(\d+(?:\.\d+)?)([smhd]?)")


def parse_deadline(text: str | None, now: float | None = None) -> float | None:
    """`30m`, `2h`, `1h30m`, `90` (minutes), `until-tomorrow` (next local midnight), `until-15:30`
    (the next 15:30). No text (or `forever`) = until resume = None. Raises ValueError."""
    now = time.time() if now is None else now
    t = (text or "").strip().lower().replace(" ", "")
    if t in ("", FOREVER, "resume"):
        return None
    t = t.removeprefix("until").removeprefix("-")
    here = datetime.fromtimestamp(now)
    if t in ("tomorrow", "midnight"):
        return (here.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)).timestamp()
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", t)
    if m and int(m[1]) < 24 and int(m[2]) < 60:
        at = here.replace(hour=int(m[1]), minute=int(m[2]), second=0, microsecond=0)
        return (at if at.timestamp() > now else at + timedelta(days=1)).timestamp()
    total, pos = 0.0, 0
    while pos < len(t):
        m = _DURATION.match(t, pos)
        if not m:
            raise ValueError(f"cannot understand the duration {text!r} "
                             "(examples: 30m, 2h, 1h30m, until-tomorrow, until-15:30)")
        total += float(m[1]) * _UNITS[m[2] or "m"]  # a bare number means minutes
        pos = m.end()
    if total <= 0:
        raise ValueError("the duration must be positive")
    return now + total


def encode(until: float | None) -> str:
    return FOREVER if until is None else f"{until:.0f}"


def decode(arg: str) -> float | None:
    return None if arg.strip() in ("", FOREVER) else float(arg)


def load(path: Path, now: float | None = None) -> tuple[bool, float | None]:
    """(paused, until). An expired or unreadable file means not paused (an expired one is removed)."""
    now = time.time() if now is None else now
    try:
        until = json.loads(path.read_text()).get("until")
    except (OSError, ValueError, AttributeError):
        return False, None
    if until is not None and until <= now:
        path.unlink(missing_ok=True)
        return False, None
    return True, until


def save(path: Path, until: float | None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"until": until}))


def clear(path: Path):
    path.unlink(missing_ok=True)


def describe(until: float | None, now: float | None = None) -> str:
    """`⏸ paused until 15:30` (with the date when it is not today), or `⏸ paused until you resume`."""
    if until is None:
        return "⏸ paused until you resume (taccuino resume)"
    now = time.time() if now is None else now
    d, today = datetime.fromtimestamp(until), datetime.fromtimestamp(now).date()
    when = f"{d:%H:%M}" if d.date() == today else f"{d:%a %d/%m %H:%M}"
    return f"⏸ paused until {when}"
