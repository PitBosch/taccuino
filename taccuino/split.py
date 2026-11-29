"""Splits a recording that holds several meetings in a row (two consecutive calls, microphone never released).

Silence is not enough: between back-to-back calls there is often no pause at all (in the real recording this
module was born from, the longest pause was 25 s, inside the same call). So:

  - at the end of the recording (`auto_split`) Haiku reads the transcript and, only when sure, says where each
    following meeting starts; the note states the reason for the cut;
  - by hand: `taccuino split DIR MM:SS` cuts where you say; `taccuino split DIR` lets Haiku decide;
  - during the call: `/split` closes the recording and opens another one right away.

The cut creates a new meeting folder (audio, live lines and corrections from the cut point, times shifted)
and shortens the original. No original audio is lost: `audio.flac` is just split in two.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

from .compat import NO_WINDOW
from .config import MEETINGS_DIR, Settings

DETECT_PROMPT = """Below is the automatic transcript, in 1-minute blocks, of ONE continuous recording.
Sometimes it holds several different meetings in a row (e.g. two consecutive calls: one ends with greetings and
wrap-up, another starts with different people, client, project or topic).

Mark a new meeting ONLY when you are sure. A change of topic inside the same meeting is NOT a new meeting.
Reply with one line for each meeting after the first, in this format (the reason in the language of the meeting):
START: <number of the block where it starts> | <short reason, with evidence from the text>
If it is a single meeting reply only: NONE
Do not use tools.

TRANSCRIPT:
{blocks}"""

REFINE_PROMPT = """In this excerpt one meeting ends and another starts (or is about to start).
Give the number of the FIRST line that belongs to the new meeting. Greetings, thanks and closing remarks
("ciao ciao", "grazie, buona giornata", "bye", "have a nice day") belong to the meeting that ends, not
to the new one: the new one starts with the first line of its content or of its opening.
Reply only: LINE: <number>
Do not use tools.

{lines}"""


def parse_ts(text: str) -> float:
    """"1:02:03", "62:03" or "3723" → seconds."""
    parts = [float(p) for p in text.strip().split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def _ts(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _blocks(lines, size: int = 60) -> list[tuple[int, str]]:
    """(block number, text) in blocks of `size` seconds; for each block its start and end, where greetings and openings are."""
    by: dict[int, list[str]] = {}
    for l in lines:
        by.setdefault(int(l.start // size), []).append(f"{l.speaker}: {l.text}")
    out = []
    for b in sorted(by):
        text = " ".join(by[b])
        out.append((b, text if len(text) <= 330 else f"{text[:160]} … {text[-160:]}"))
    return out


def find_splits(s: Settings, lines) -> list[tuple[float, str]]:
    """[(start second, reason)] of the meetings after the first; empty if it is a single meeting."""
    from .summarize import run_claude
    if not lines:
        return []
    blocks = _blocks(lines)
    out = run_claude(s, DETECT_PROMPT.format(blocks="\n".join(f"[{b}] {t}" for b, t in blocks)), timeout=300)
    found = []
    for m in re.finditer(r"^\W*(?:START|INIZIO)\W*:\s*(\d+)\s*\|?\s*(.*)$", out, re.M | re.I):
        block, why = int(m.group(1)), m.group(2).strip()
        near = [l for l in lines if (block - 1) * 60 <= l.start < (block + 2) * 60]
        if not near:
            continue
        try:  # second pass: the exact line where the new meeting starts
            r = run_claude(s, REFINE_PROMPT.format(lines="\n".join(
                f"{i}| [{_ts(l.start)}] {l.speaker}: {l.text[:200]}" for i, l in enumerate(near))), timeout=120)
            k = re.search(r"(?:LINE|RIGA)\W*:\s*(\d+)", r, re.I)
            start = near[int(k.group(1))].start if k and int(k.group(1)) < len(near) else block * 60.0
        except Exception:  # noqa: BLE001
            start = block * 60.0
        found.append((start, why))
    return sorted(found)


def _read_lines(mdir: Path) -> list[dict]:
    p = mdir / "live.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def split_meeting(mdir: Path, at: float, reason: str = "") -> Path:
    """Cuts the meeting folder at second `at` (moved to the start of the nearest line): the lines from there on
    move to a new folder; returns the new folder."""
    mdir = Path(mdir)
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    rows = _read_lines(mdir)
    if not rows:
        raise ValueError("no live transcript to split")
    idx = next((i for i, r in enumerate(rows) if r["start"] >= at - 1.0), None)
    if idx is None or idx == 0:
        raise ValueError(f"cut point {_ts(at)} outside the recording (0 – {_ts(rows[-1]['end'])})")
    cut = rows[idx]["start"]
    clean_p = mdir / "live.clean.json"
    clean = {int(k): v for k, v in json.loads(clean_p.read_text(encoding="utf-8")).items()} if clean_p.exists() else {}

    started = datetime.fromtimestamp(meta["started"] + cut)
    new = MEETINGS_DIR / f"{started:%Y-%m-%d_%H%M%S}"
    n = 1
    while new.exists():
        new, n = MEETINGS_DIR / f"{started:%Y-%m-%d_%H%M%S}-{n}", n + 1
    new.mkdir(parents=True)

    shift = lambda r: {**r, "start": round(r["start"] - cut, 1), "end": round(r["end"] - cut, 1)}  # noqa: E731
    (new / "live.jsonl").write_text("".join(json.dumps(shift(r), ensure_ascii=False) + "\n" for r in rows[idx:]),
                                    encoding="utf-8")
    (new / "live.clean.json").write_text(json.dumps({str(i - idx): clean[i] for i in clean if i >= idx},
                                                    ensure_ascii=False), encoding="utf-8")
    (mdir / "live.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[:idx]),
                                     encoding="utf-8")
    clean_p.write_text(json.dumps({str(i): clean[i] for i in clean if i < idx}, ensure_ascii=False), encoding="utf-8")

    audio = mdir / "audio.flac"
    if audio.exists():
        tmp = mdir / "audio.part1.flac"
        ff = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(audio)]
        subprocess.run([*ff, "-t", f"{cut:.2f}", "-c:a", "flac", str(tmp)], check=True, **NO_WINDOW)
        subprocess.run([*ff, "-ss", f"{cut:.2f}", "-c:a", "flac", str(new / "audio.flac")], check=True, **NO_WINDOW)
        os.replace(tmp, audio)

    # the live notes covered the whole recording: the final notes are regenerated from scratch for each part
    for d in (mdir, new):
        for f in ("live_notes.md", "live.draft", "live.cursor", "transcript.json"):
            (d / f).unlink(missing_ok=True)
    meta.update(split_checked=True, split_at=cut, split_reason=reason)
    (mdir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    meta2 = {k: v for k, v in meta.items() if k not in ("output", "folder", "folder_reason", "live_title", "processed",
                                                         "duration", "split_at")}
    meta2.update(started=meta["started"] + cut, title="", split_from=mdir.name, split_reason=reason,
                 split_checked=True)
    (new / "meta.json").write_text(json.dumps(meta2, indent=1), encoding="utf-8")
    return new


def maybe_split(mdir: Path, s: Settings, log=print) -> list[Path]:
    """At the end of a recording: if it is long and Haiku sees several meetings, splits them. Returns the new folders."""
    from .live import LiveTranscript
    meta_p = mdir / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    if not s.auto_split or meta.get("split_checked") or not (mdir / "live.jsonl").exists():
        return []
    lines = LiveTranscript(mdir, s).clean_lines()
    if not lines or lines[-1].end < s.split_min_minutes * 60:
        return []
    meta["split_checked"] = True  # one check per recording, even if Haiku does not answer
    meta_p.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log("Claude checks whether the recording holds several meetings …")
    try:
        cuts = find_splits(s, lines)
    except Exception as e:  # noqa: BLE001
        log(f"split check: {e}")
        return []
    made: list[Path] = []
    for at, why in reversed(cuts):  # from the last cut to the first, so the earlier times do not change
        try:
            made.insert(0, split_meeting(mdir, at, why))
            log(f"split at {_ts(at)}: {why}")
        except ValueError as e:
            log(f"cut at {_ts(at)} ignored: {e}")
    return made
