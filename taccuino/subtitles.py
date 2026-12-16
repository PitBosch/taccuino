"""Export committed live transcript lines without loading an ASR model."""
from __future__ import annotations

import json
from html import escape
from pathlib import Path


def _milliseconds(seconds: int | float) -> int:
    if type(seconds) not in (int, float) or seconds < 0:
        raise ValueError("Invalid timestamp")
    return round(seconds * 1000)


def _timestamp(ms: int, sep: str) -> str:
    seconds, ms = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{sep}{ms:03d}"


def export_subtitles(meeting: Path, *, webvtt: bool) -> Path:
    source = meeting / "live.jsonl"
    if not source.is_file():
        raise ValueError(f"No live transcript: {source}")

    cues = []
    with source.open(encoding="utf-8") as lines:
        for index, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                start, end = _milliseconds(row["start"]), _milliseconds(row["end"])
                if end <= start or not isinstance(row["text"], str):
                    raise ValueError("Invalid cue")
                text = " ".join(row["text"].split())
            except (KeyError, TypeError, ValueError, OverflowError):
                raise ValueError(f"Invalid live transcript line {index}: {source}") from None
            if text:
                cues.append((start, end, text))
    if not cues:
        raise ValueError(f"No subtitle cues in {source}")

    suffix = ".vtt" if webvtt else ".srt"
    target = meeting / f"transcript{suffix}"
    meta_path = meeting / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid meeting metadata: {meta_path}")
        if isinstance(meta.get("output"), str):
            note = Path(meta["output"]).expanduser()
            if note.suffix.lower() == ".md" and note.is_file():
                target = note.with_suffix(suffix)

    sep = "." if webvtt else ","
    with target.open("x", encoding="utf-8", newline="\n") as out:
        if webvtt:
            out.write("WEBVTT\n\n")
        for index, (start, end, text) in enumerate(sorted(cues, key=lambda cue: cue[0]), start=1):
            if not webvtt:
                out.write(f"{index}\n")
            out.write(f"{_timestamp(start, sep)} --> {_timestamp(end, sep)}\n")
            out.write((escape(text, quote=False) if webvtt else text) + "\n\n")
    return target
