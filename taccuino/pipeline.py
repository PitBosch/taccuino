"""Recording → diarization → transcription → Markdown → Claude Code notes."""
from __future__ import annotations

import difflib
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import llm
from .audio import SR, load_channels, speech_ratio
from .config import Settings
from .engines import Diarizer, Turn, make_asr
from .summarize import summarize

MY_NOTES = "My notes"
# text that marks the provisional note written by the live worker (the Italian one comes from older versions)
PROVISIONAL_MARKERS = ("in progress…", "in corso…")
MAX_TURN = 25.0  # Whisper works on 30 s windows


@dataclass
class Line:
    start: float
    end: float
    speaker: str
    text: str


def _merge(turns: list[Turn], gap=1.0) -> list[Turn]:
    out: list[Turn] = []
    for t in turns:
        if out and out[-1].speaker == t.speaker and t.start - out[-1].end <= gap and t.end - out[-1].start <= MAX_TURN:
            out[-1].end = t.end
        else:
            out.append(Turn(t.start, t.end, t.speaker))
    # split turns that are too long
    res = []
    for t in out:
        s = t.start
        while t.end - s > MAX_TURN + 3:
            res.append(Turn(s, s + MAX_TURN, t.speaker))
            s += MAX_TURN
        res.append(Turn(s, t.end, t.speaker))
    return res


def _label_map(turns: list[Turn], channel: str) -> dict[int, str]:
    """Microphone: the speaker with the most speech is you ("Me"), the others are in the room.
    System: "Speaker 1, 2, …" in order of first appearance."""
    if channel == "mic":
        tot: dict[int, float] = {}
        for t in turns:
            tot[t.speaker] = tot.get(t.speaker, 0) + t.end - t.start
        order = sorted(tot, key=tot.get, reverse=True)
        return {spk: ("Me" if i == 0 else f"In room {i}") for i, spk in enumerate(order)}
    seen: dict[int, str] = {}
    for t in turns:
        seen.setdefault(t.speaker, f"Speaker {len(seen) + 1}")
    return seen


def _dedupe_echo(mic: list[Line], sys: list[Line]) -> list[Line]:
    """With loudspeakers the microphone also picks up the call: drops "duplicate" lines."""
    keep = []
    for m in mic:
        dup = any(s.start < m.end + 1 and m.start < s.end + 1 and
                  difflib.SequenceMatcher(None, m.text.lower(), s.text.lower()).ratio() > 0.55
                  for s in sys)
        if not dup:
            keep.append(m)
    return keep


def transcribe_recording(audio_path: Path, s: Settings, log=print) -> tuple[list[Line], float]:
    x = load_channels(audio_path)
    duration = len(x) / SR
    channels = {"mic": x[:, 0]} if x.shape[1] == 1 else {"mic": x[:, 0], "sys": x[:, 1]}
    diar = Diarizer(s.num_speakers, s.cluster_threshold)
    plans: dict[str, list[tuple[Turn, str]]] = {}
    for name, ch in channels.items():
        if speech_ratio(ch, 0.006) < 0.01:
            log(f"channel {name}: silence, skipping")
            continue
        t = time.time()
        turns = _merge(diar(ch))
        labels = _label_map(turns, name)
        log(f"channel {name}: {len(set(labels.values()))} speakers, {len(turns)} turns ({time.time() - t:.0f}s)")
        plans[name] = [(tr, labels[tr.speaker]) for tr in turns]
    del diar
    if not plans:
        return [], duration

    from .vocab import prompt_text
    asr = make_asr(*s.asr, language=s.language, vocabulary=prompt_text(s, 40))
    lines: dict[str, list[Line]] = {}
    t = time.time()
    for name, plan in plans.items():
        ch = channels[name]
        lines[name] = []
        for tr, label in plan:
            if tr.end - tr.start < 0.6:
                continue
            seg = ch[int(max(0, tr.start - 0.2) * SR): int((tr.end + 0.2) * SR)]
            text = asr.transcribe(seg)
            if text:
                lines[name].append(Line(round(tr.start, 1), round(tr.end, 1), label, text))
    log(f"transcription: {time.time() - t:.0f}s for {duration:.0f}s of audio")
    del asr
    mic = lines.get("mic", [])
    if "sys" in lines:
        mic = _dedupe_echo(mic, lines["sys"])
    out = sorted(mic + lines.get("sys", []), key=lambda l: l.start)
    return out, duration


def fmt_ts(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def transcript_text(lines: list[Line]) -> str:
    out, prev = [], None
    for l in lines:
        if l.speaker == prev and out:
            out[-1] += " " + l.text
        else:
            out.append(f"[{fmt_ts(l.start)}] **{l.speaker}:** {l.text}")
        prev = l.speaker
    return "\n\n".join(out)


def _slug(t: str) -> str:
    return re.sub(r"[^\w\- àèéìòù]+", "", t).strip()[:60]


def user_notes_of(mdir: Path) -> str:
    """The user's notes: the secretary's interpreted version if there is one, otherwise the raw notes."""
    for name in ("secretary.md", "notes.txt"):
        if (mdir / name).exists() and (t := (mdir / name).read_text().strip()):
            return t
    return ""


def _duration(path: Path) -> float:
    import subprocess
    from .compat import NO_WINDOW
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, **NO_WINDOW)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def process_meeting(mdir: Path, s: Settings, log=print) -> Path:
    """Processes a meeting folder (audio.flac, meta.json, notes.txt) and writes the Markdown."""
    from .split import maybe_split
    parts = maybe_split(mdir, s, log) if s.summarize else []  # back-to-back calls in one recording → one note each
    meta = json.loads((mdir / "meta.json").read_text()) if (mdir / "meta.json").exists() else {}
    audio = mdir / "audio.flac"
    if not s.final_transcribe and (mdir / "live.jsonl").exists():
        # by default the transcript made during the call is used (already corrected by Haiku): no
        # diarization and no second ASR pass, the note arrives in a few seconds
        from .live import LiveTranscript
        lines = LiveTranscript(mdir, s).clean_lines()
        duration = _duration(audio) if audio.exists() else (lines[-1].end if lines else 0.0)
        log(f"using the live transcript ({len(lines)} lines)")
    else:
        lines, duration = transcribe_recording(audio, s, log)
    (mdir / "transcript.json").write_text(json.dumps([asdict(l) for l in lines], ensure_ascii=False, indent=1))
    started = datetime.fromtimestamp(meta.get("started", audio.stat().st_mtime))
    user_notes = user_notes_of(mdir)
    transcript = transcript_text(lines)

    title, notes, folder = meta.get("title") or "", "", meta.get("folder", "")
    reason = meta.get("folder_reason", "")
    had_folder = bool(folder)  # folder already chosen before this run (the note may have been moved by hand)
    if s.summarize and lines and not folder:
        from .summarize import choose_folder
        log("the LLM looks at the archive to choose the folder …")
        try:
            folder, reason = choose_folder(s, transcript, user_notes)
        except Exception as e:  # noqa: BLE001
            log(f"folder choice: {e}")  # fallback: the summary proposes it
    if s.summarize and lines:
        log(f"asking {llm.label(s)} for the notes …")
        try:
            t_title, t_folder, notes = summarize(s, transcript, user_notes, started, duration, meta.get("apps", []),
                                                 folder)
            title = t_title or title  # the title Haiku wrote from the content wins over the provisional/manual one
            folder = folder or t_folder
        except Exception as e:  # noqa: BLE001
            log(f"{llm.label(s)} not available: {e}")
            notes = f"> Notes not generated: {e}\n> Regenerate with `taccuino summarize \"{mdir}\"`."
    title = title or "Meeting"

    md = [f"# {title}", "",
          f"*{started:%d/%m/%Y %H:%M} · {fmt_ts(duration)} · "
          f"{', '.join(sorted({l.speaker for l in lines})) or 'no speech'}*", ""]
    if reason:
        md += [f"*Folder `{folder or '/'}`: {reason}*", ""]
    if meta.get("split_reason"):
        md += [f"*Recording split into several meetings: {meta['split_reason']}*", ""]
    if user_notes:
        md += [f"## {MY_NOTES}", "", user_notes, ""]
    if notes:
        md += [notes.strip(), ""]
    live_notes = (mdir / "live_notes.md").read_text().strip() if (mdir / "live_notes.md").exists() else ""
    if live_notes:
        md += ["## Claude's notes during the meeting", "", live_notes, ""]
    md += ["---", "", "## Transcript", "", transcript or "_(no speech detected)_", ""]

    outdir = Path(s.output_dir) / folder  # subfolder chosen by Claude (empty = root)
    outdir.mkdir(parents=True, exist_ok=True)
    old = meta.get("output")
    name = f"{started:%Y-%m-%d %H.%M} - {_slug(title)}.md"
    oldp = Path(old) if old and Path(old).exists() else None
    head = oldp.read_text()[:300] if oldp else ""
    provisional = any(m in head for m in PROVISIONAL_MARKERS)
    # provisional note from the live worker → replaced by the final one in the chosen folder;
    # final note already there (re-processing) → same file, even if you moved it
    out = oldp if oldp and not provisional and (had_folder or oldp.parent == outdir) else outdir / name
    if out == oldp and oldp.name != name and not oldp.with_name(name).exists():
        out = oldp.with_name(name)  # re-processing: the note takes the new title and stays where you put it
    out.write_text("\n".join(md))
    if oldp and oldp != out:
        oldp.unlink()  # provisional note replaced, or file renamed with the new title
    meta.update(title=title, folder=folder, folder_reason=reason, output=str(out), processed=time.time(),
                duration=duration)
    (mdir / "meta.json").write_text(json.dumps(meta, indent=1))
    if s.keep_audio_days == 0:
        audio.unlink(missing_ok=True)
    log(f"written {out}")
    for part in parts:  # the other meetings of the same recording
        process_meeting(part, s, log)
    return out


def resummarize(mdir: Path, s: Settings, log=print) -> Path:
    """Regenerates only Claude's notes from transcript.json (without re-transcribing)."""
    meta = json.loads((mdir / "meta.json").read_text())
    lines = [Line(**d) for d in json.loads((mdir / "transcript.json").read_text())]
    transcript = transcript_text(lines)
    user_notes = user_notes_of(mdir)
    started = datetime.fromtimestamp(meta["started"])
    _, _, notes = summarize(s, transcript, user_notes, started, meta.get("duration", 0), meta.get("apps", []),
                            meta.get("folder", ""))
    out = Path(meta["output"])
    body = out.read_text()
    head, _, tail = body.partition("\n---\n")
    head_lines = head.split("\n")
    keep = head_lines[:3]
    if user_notes:
        keep += ["", f"## {MY_NOTES}", "", user_notes]
    out.write_text("\n".join(keep) + "\n\n" + notes.strip() + "\n\n---\n" + tail)
    log(f"updated {out}")
    return out


def cleanup_audio(meetings_dir: Path, days: int):
    if days <= 0:
        return
    limit = time.time() - days * 86400
    for f in meetings_dir.glob("*/audio.flac"):
        if f.stat().st_mtime < limit and (f.parent / "transcript.json").exists():
            f.unlink()
