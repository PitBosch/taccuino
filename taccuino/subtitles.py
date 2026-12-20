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

    # Validate the raw rows first (line numbers in errors), then take the text the user sees in the console:
    # Haiku's corrections, without the lines it emptied, with the voice names (LiveTranscript.clean_lines).
    with source.open(encoding="utf-8") as lines:
        for index, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                start, end = _milliseconds(row["start"]), _milliseconds(row["end"])
                if end <= start or not isinstance(row["text"], str) or not isinstance(row["speaker"], str):
                    raise ValueError("Invalid cue")
            except (KeyError, TypeError, ValueError, OverflowError):
                raise ValueError(f"Invalid live transcript line {index}: {source}") from None

    from .config import load_settings
    from .live import LiveTranscript  # reads files only: no ASR model is loaded
    try:
        rows = LiveTranscript(meeting, load_settings()).clean_lines()
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid live transcript: {source} ({e})") from None
    cues = []
    for row in rows:
        text = " ".join(str(row.text).split())
        if text:
            cues.append((_milliseconds(row.start), _milliseconds(row.end), " ".join(str(row.speaker).split()), text))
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
        for index, (start, end, speaker, text) in enumerate(sorted(cues, key=lambda cue: cue[0]), start=1):
            if not webvtt:
                out.write(f"{index}\n")
            out.write(f"{_timestamp(start, sep)} --> {_timestamp(end, sep)}\n")
            if webvtt:
                cue = f"<v {escape(speaker, quote=False)}>{escape(text, quote=False)}" if speaker \
                    else escape(text, quote=False)
            else:
                cue = f"{speaker}: {text}" if speaker else text
            out.write(cue + "\n\n")
    return target
