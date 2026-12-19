"""Live transcription of the current meeting, reading the FLAC that ffmpeg is still writing.

The live worker started by the daemon transcribes during the call:
  1. `step()` every ~0.25-0.6 s: transcribes the audio after the last committed point → a **draft** that updates
     while you speak (only when someone is watching); at the first pause (or after 12 s) the sentence is
     **committed** to `live.jsonl`.
  2. `Cleaner`: every `live_clean_seconds`, in a pause, Claude Haiku corrects the committed lines (wrong words,
     punctuation, hallucinations such as "Grazie." on noise) using the vocabulary → `live.clean.json`. Recaps and
     questions use the corrected text.
No full diarization here: lines are "Me" (microphone) and "Call" (system audio); with `live_speakers`
"Call" lines become "Call A", "Call B", … via a lightweight voice embedding (see `speakers.py`), and Haiku, in the
same correction call, names them when the text makes it clear (`live.names.json`).
Meetings recorded by older versions use "Io" instead of "Me": both are accepted.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from .audio import SR
from .compat import NO_WINDOW, try_lock
from .config import Settings
from .pipeline import Line, _dedupe_echo
from .speakers import is_call
from .vocab import prompt_text as vocab_prompt

FRAME = 480          # 30 ms
FS = FRAME / SR
THRESH = 0.006       # RMS above which a frame is surely "speech"
MIN_THRESH = 0.0015  # minimum threshold for very quiet audio (adapts to the background noise)
MAX_SEG = 25.0       # Whisper works on 30 s windows
COMMIT_PAUSE = 0.7   # pause that closes a sentence
FORCE_COMMIT = 12.0  # beyond this length the sentence is committed anyway (the draft stays fast)
ME = "Me"            # microphone: you (and whoever is in the room)
OLD_ME = "Io"        # same label in meetings recorded by older versions
LABELS = (ME, "Call")
# Deterministic filter for Whisper hallucinations ("Grazie.", "Sì.", "Thank you." on noise and breathing).
# A word is never dropped as such: we check whether the text is plausible for the sound that was there.
_HALLU_SHORT = re.compile(r"^\W*(grazie( mille| a tutti| per l'attenzione| per la visione)?|ok|okay|ciao|sì|si|no|"
                          r"thank you|thanks|bye|"
                          r"sottotitoli.*|amara\.org.*|buonasera|buongiorno)\W*$", re.I)
MIN_RATE = 0.4  # words per second of detected "speech": below this it is noise the ASR filled in


def is_me(speaker: str) -> bool:
    return speaker in (ME, OLD_ME)


def _norm(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def _plausible(text: str, speech_secs: float, recent: list[str] = ()) -> str:
    """Returns the text if it is plausible, otherwise "".
    1. density: 1-2 words out of 3-12 s of sound are filler, not speech (a real "grazie" lasts ~0.5 s);
    2. typical hallucination phrases are accepted only when as short as when you really say them (≤ 2.5 s);
    3. repetition: the same short sentence just committed (Whisper repeats them in a row)."""
    t = (text or "").strip()
    words = len(re.findall(r"\w+", t))
    if not words:
        return ""
    if speech_secs >= 2.0 and words / speech_secs < MIN_RATE:
        return ""
    if _HALLU_SHORT.match(t) and speech_secs > 2.5:
        return ""
    if words <= 3 and any(_norm(t) == _norm(r) for r in recent):
        return ""
    return text


def _decode(path: Path, start: float) -> np.ndarray:
    """Decodes from `start` seconds on, shape (n, 2). Tolerates a file still being written."""
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "quiet", "-nostdin", "-ss", f"{start:.3f}",
                          "-i", str(path), "-ac", "2", "-ar", str(SR), "-f", "s16le", "pipe:1"],
                         capture_output=True, **NO_WINDOW).stdout
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return x[: len(x) // 2 * 2].reshape(-1, 2)


def _speech(x: np.ndarray) -> np.ndarray:
    """30 ms frames with speech: adaptive threshold (3× the background noise), between MIN_THRESH and THRESH."""
    n = len(x) // FRAME
    if n == 0:
        return np.zeros(0, dtype=bool)
    f = x[: n * FRAME].reshape(n, FRAME)
    rms = np.sqrt(np.mean(f * f, axis=1))
    thr = min(THRESH, max(MIN_THRESH, 3 * float(np.percentile(rms, 15))))
    return rms > thr


def _segments(mask: np.ndarray) -> list[tuple[float, float]]:
    """Speech regions (seconds): merges short pauses, splits beyond MAX_SEG."""
    regs: list[list[float]] = []
    for i in np.flatnonzero(mask):
        t = i * FS
        if regs and t - regs[-1][1] < 0.6:
            regs[-1][1] = t + FS
        else:
            regs.append([t, t + FS])
    merged: list[list[float]] = []
    for a, b in regs:
        if merged and a - merged[-1][1] < 2.0 and b - merged[-1][0] <= MAX_SEG:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        if b - a < 0.4:
            continue
        while b - a > MAX_SEG:
            out.append((a, a + MAX_SEG - 5))
            a += MAX_SEG - 5
        out.append((a, b))
    return out


class LiveTranscript:
    def __init__(self, mdir: Path, s: Settings):
        self.mdir, self.s = Path(mdir), s
        self.path = self.mdir / "live.jsonl"
        self.cursor_path = self.mdir / "live.cursor"
        self.clean_path = self.mdir / "live.clean.json"
        self.draft_path = self.mdir / "live.draft"
        self.names_path = self.mdir / "live.names.json"
        self.renames_path = self.mdir / "live.renames.json"
        self.asr = None
        self.voices = None  # CallSpeakers, created at the first "Call" line (only in the transcribing process)
        self.log = lambda m: print(m, flush=True)
        self.driving = False  # True if this process holds the transcription turn (lock)
        self._draft, self._draft_len = "", 0

    def _set_draft(self, text: str, n: int):
        if text != self._draft:
            self.draft_path.write_text(text)
        self._draft, self._draft_len = text, n

    # ---------- who transcribes ----------
    # During calls the "live worker" started by the daemon transcribes; console and captions only read.
    def beat(self):
        (self.mdir / "live.driver").write_text(f"{os.getpid()} {time.time():.1f}")

    def driver_alive(self) -> bool:
        """True if ANOTHER process is transcribing (recent heartbeat)."""
        try:
            pid, ts = (self.mdir / "live.driver").read_text().split()
            # 30 s: one worker step (transcribing a block, or loading the model) can take more than 5 s without
            # a heartbeat; with a low threshold console and captions loaded a second Whisper (~2 GB)
            return int(pid) != os.getpid() and time.time() - float(ts) < 30
        except (FileNotFoundError, ValueError):
            return False

    # Console and captions signal that they are watching: only then does the worker compute the draft.
    def watch(self):
        (self.mdir / "live.viewer").write_text(f"{time.time():.1f}")

    def viewer_active(self) -> bool:
        try:
            return time.time() - float((self.mdir / "live.viewer").read_text()) < 5
        except (FileNotFoundError, ValueError):
            return False

    def shared_draft(self) -> str:
        """Current draft, even when another process (console or captions) is producing it."""
        try:
            return self.draft_path.read_text()
        except FileNotFoundError:
            return ""

    # ---------- data ----------
    def lines(self) -> list[Line]:
        if not self.path.exists():
            return []
        return [Line(**json.loads(l)) for l in self.path.read_text().splitlines() if l.strip()]

    def cleaned(self) -> dict[int, str]:
        try:
            return {int(k): v for k, v in json.loads(self.clean_path.read_text()).items()}
        except (FileNotFoundError, ValueError):
            return {}

    def names(self) -> dict[str, str]:
        """Names Haiku gave to the call voices ("Call A" → name); empty for old meetings."""
        try:
            data = json.loads(self.names_path.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items() if v} if isinstance(data, dict) else {}
        except (FileNotFoundError, ValueError):
            return {}

    def renames(self) -> list[dict]:
        """Rules given by the user: from second `from` onward the lines of voice `speaker` are `name`'s."""
        try:
            data = json.loads(self.renames_path.read_text(encoding="utf-8"))
            return [r for r in data if isinstance(r, dict) and {"from", "speaker", "name"} <= r.keys()] \
                if isinstance(data, list) else []
        except (FileNotFoundError, ValueError):
            return []

    def who(self, speaker: str, names: dict[str, str] | None = None, at: float | None = None,
            rules: list[dict] | None = None) -> str:
        """How to show a speaker: a user rule valid at second `at`, else the name if known, else the label
        ("Me", "Call A", …)."""
        if at is not None:
            for r in reversed(self.renames() if rules is None else rules):  # the last rule wins
                if r["speaker"] == speaker and at >= r["from"]:
                    return r["name"]
        return (self.names() if names is None else names).get(speaker, speaker)

    def clean_lines(self) -> list[Line]:
        """Lines with Haiku's correction where available (lines Haiku emptied disappear) and the names of the
        call voices instead of the labels, when known."""
        fixed, names, rules = self.cleaned(), self.names(), self.renames()
        out = []
        for i, l in enumerate(self.lines()):
            t = fixed.get(i, l.text)
            if t:
                out.append(Line(l.start, l.end, self.who(l.speaker, names, l.start, rules), t))
        return out

    @property
    def cursor(self) -> float:
        try:
            return float(self.cursor_path.read_text())
        except (FileNotFoundError, ValueError):
            return 0.0

    def refresh_vocab(self) -> str:
        """Whisper prompt updated with the folder chosen for this meeting (at first the whole KB counts);
        returns the full text for Haiku."""
        try:
            folder = json.loads((self.mdir / "meta.json").read_text()).get("folder") or None
        except (OSError, ValueError):
            folder = None
        if self.asr is not None:
            self.asr.vocabulary = vocab_prompt(self.s, 40, folder)
        return vocab_prompt(self.s, None, folder)

    def load(self, log=lambda _: None):
        if self.asr is None:
            from .engines import make_asr
            self.asr = make_asr(*self.s.asr, language=self.s.language, quiet=True)
            self.refresh_vocab()

    # ---------- transcription ----------
    def _commit(self, x: np.ndarray, start: float, pause: bool = False) -> list[Line]:
        """Transcribes x (committed), appends it to live.jsonl and moves the cursor.
        pause=True: the block ends in a pause, so the draft (if it covers it) is already the right text."""
        if len(x) / SR <= MAX_SEG:
            return self._write(self._short(x, start, pause), start + len(x) / SR, x, start)
        per_ch: list[list[Line]] = []
        for c in range(2):
            ch = x[:, c]
            rows = []
            for a, b in _segments(_speech(ch)):
                seg = ch[int(max(0, a - 0.2) * SR): int((b + 0.2) * SR)]
                text = self.asr.transcribe(seg)
                if text:
                    rows.append(Line(round(start + a, 1), round(start + b, 1), LABELS[c], text))
            per_ch.append(rows)
        return self._write(sorted(_dedupe_echo(per_ch[0], per_ch[1]) + per_ch[1], key=lambda l: l.start),
                           start + len(x) / SR, x, start)

    def _short(self, x: np.ndarray, start: float, pause: bool = False) -> list[Line]:
        """Streaming block (≤ 25 s): normally ONE ASR call, reusing the draft if it covers it.
        The Me/Call label comes from the channel with more speech; only when both speak are they transcribed apart."""
        masks = [_speech(x[:, c]) for c in range(2)]
        secs = [m.sum() * FS for m in masks]
        same = float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]) > 0.5 if min(secs) > 0 else False  # echo / mono
        if min(secs) >= 1.5 and not same:
            rows = []
            for c in range(2):
                idx = np.flatnonzero(masks[c])
                if (text := _plausible(self.asr.transcribe(x[:, c]), secs[c], self._recent(start))):
                    rows.append(Line(round(start + idx[0] * FS, 1), round(start + (idx[-1] + 1) * FS, 1),
                                     LABELS[c], text))
            mic = [r for r in rows if is_me(r.speaker)]
            call = [r for r in rows if r.speaker == "Call"]
            return sorted(_dedupe_echo(mic, call) + call, key=lambda l: l.start)
        c = int(secs[1] > secs[0])
        idx = np.flatnonzero(masks[c])
        if len(idx) * FS < 0.3:
            return []
        if pause and self._draft and self._draft_len >= len(x) - int(0.2 * SR):
            text = self._draft  # the draft was already on this audio: no second call
        else:
            text = self.asr.transcribe(x[:, 0] * 0.5 + x[:, 1] * 0.5)
        text = _plausible(text, max(secs), self._recent(start))
        return [Line(round(start + idx[0] * FS, 1), round(start + (idx[-1] + 1) * FS, 1), LABELS[c], text)] \
            if text else []

    def _recent(self, now: float, window: float = 45.0) -> list[str]:
        """Texts of the last committed lines (to recognise Whisper's repetitions)."""
        return [l.text for l in self.lines()[-4:] if now - l.end < window]

    def _label_calls(self, new: list[Line], x: np.ndarray, start: float) -> list[Line]:
        """"Call" lines → "Call A", "Call B", … from the voice embedding (only the line's system channel)."""
        if not self.s.live_speakers or not any(l.speaker == "Call" for l in new):
            return new
        if self.voices is None:
            from .speakers import CallSpeakers
            self.voices = CallSpeakers(self.mdir, self.s.speaker_threshold, log=self.log)
        out = []
        for l in new:
            if l.speaker == "Call":
                ch = x[int(max(0.0, l.start - start) * SR): int(max(0.0, l.end - start) * SR), 1]
                try:
                    l = Line(l.start, l.end, self.voices.label(ch, _speech(ch), FRAME, SR), l.text)
                except Exception as e:  # noqa: BLE001  # never lose a line because of the voices
                    self.log(f"call voices: {e}")
            out.append(l)
        return out

    def _write(self, new: list[Line], cursor: float, x: np.ndarray | None = None, start: float = 0.0) -> list[Line]:
        if x is not None:
            new = self._label_calls(new, x, start)
        with open(self.path, "a") as f:
            for l in new:
                f.write(json.dumps(l.__dict__, ensure_ascii=False) + "\n")
        self.cursor_path.write_text(f"{cursor:.3f}")
        self._set_draft("", 0)
        return new

    def _locked(self):
        f = open(self.mdir / "live.lock", "w")
        if not try_lock(f):
            f.close()
            return None
        return f

    def update(self, final: bool = False, log=lambda _: None) -> int:
        """Catches up in one go on all audio not yet transcribed (late opening, recaps from scripts)."""
        audio = self.mdir / "audio.flac"
        if not audio.exists() or (not final and self.driver_alive()) or not (lock := self._locked()):
            return 0
        with lock:
            start = self.cursor
            x = _decode(audio, start)
            if not final:
                x = x[: max(0, len(x) - SR)]  # the last second can be an incomplete FLAC frame
            if len(x) < 2 * SR:
                return 0
            both = _speech(x[:, 0]) | _speech(x[:, 1])
            cut = len(both)
            if not final:  # cut in a pause within the last 10 s
                tail = both[-int(10 / FS):]
                quiet = np.flatnonzero(~tail)
                if len(quiet):
                    cut = len(both) - len(tail) + int(quiet[-1])
            if self.asr is None:
                log("loading the transcription model …")
                self.load()
            return len(self._commit(x[: cut * FRAME], start))

    def step(self, want_draft: bool = True) -> tuple[list[Line], str, float]:
        """One streaming step: (lines just committed, current draft, seconds of trailing silence).
        want_draft=False: no draft (nobody is watching), only sentences committed at pauses → much lighter."""
        audio = self.mdir / "audio.flac"
        lock = self._locked() if audio.exists() and not self.driver_alive() else None
        self.driving = bool(lock)
        if not lock:
            return [], self.shared_draft(), 0.0
        with lock:
            start = self.cursor
            x = _decode(audio, start)
            x = x[: max(0, len(x) - int(0.3 * SR))]
            if len(x) < SR // 2:
                return [], self._draft, 0.0
            both = _speech(x[:, 0]) | _speech(x[:, 1])
            idx = np.flatnonzero(both)
            if len(idx) and self.asr is None:
                self.load()
            if not len(idx):
                if len(x) > 5 * SR:  # silence only: move on without transcribing
                    self.cursor_path.write_text(f"{start + len(x) / SR - 1:.3f}")
                self._set_draft("", 0)
                return [], "", len(x) / SR
            trailing = (len(both) - 1 - idx[-1]) * FS
            pending = len(x) / SR
            cut, pause = None, False
            if trailing >= COMMIT_PAUSE:
                cut, pause = (idx[-1] + int(0.3 / FS)) * FRAME, True
            elif pending > FORCE_COMMIT:
                lo = int(FORCE_COMMIT * 0.6 / FS)  # cut at the "quietest" point towards the end
                win = both[lo: int(FORCE_COMMIT / FS)]
                quiet = np.flatnonzero(~win)
                cut = (lo + int(quiet[-1]) if len(quiet) else int(FORCE_COMMIT / FS)) * FRAME
            if cut:
                return self._commit(x[:cut], start, pause), "", trailing
            new_speech = both[int(self._draft_len / FRAME):].any() if self._draft_len < len(x) else False
            if want_draft and new_speech and len(x) - self._draft_len >= int(0.8 * SR):  # only if there is new speech
                mix = x[:, 0] * 0.5 + x[:, 1] * 0.5
                secs = max(_speech(x[:, 0]).sum(), _speech(x[:, 1]).sum()) * FS
                self._set_draft(_plausible(self.asr.transcribe(mix), secs), len(x))
            return [], self._draft, trailing


CLEAN_PROMPT = """Correct the automatic transcript (speech recognition) of a meeting in progress.
Keep every line in the language it was spoken in (usually Italian); never translate.
For each NEW line: fix misrecognised words (use the context and the vocabulary), punctuation,
capitalisation and accidental repetitions. Do NOT summarise, do NOT add content, do NOT merge or split lines.
If a line is clearly a hallucination on noise/silence (e.g. an isolated "Grazie.", "Sottotitoli a cura di…")
or a meaningless fragment, return it empty.
Vocabulary (recurring names and terms; "also transcribed as" lists typical recognition errors): {vocab}

Reply ONLY with the corrected new lines, one per line, in the format `N|text` (same N as the input).
{names_rule}Do not use tools.

CONTEXT ALREADY CORRECTED (do not change it):
{ctx}

NEW LINES:
{new}
"""

# Added to the prompt only when the lines contain call voices ("Call A", "Call B", …): no extra calls.
NAMES_RULE = """"Me" (or "Io") is the user; "Call A", "Call B", … are different voices of the remote participants
(recognised from the sound, they can be wrong: one label can hold several people). If the text makes the name of one
of these voices CLEAR, add at the end a line `NAME|Call X|Name`. Valid evidence: the voice introduces itself ("I'm
Marco", "sono Marco", "Marco here"); or someone asks a named person a question ("Marco, what do you think?") and the
VERY NEXT line is that voice answering it. Whoever SAYS a name is talking to or about that person: never give a voice
the name it pronounces. Never guess; when in doubt write nothing. Do not rename voices already known: {known}.
"""


class Cleaner:
    """Haiku corrects committed but not yet corrected lines, in blocks (not at every sentence)."""

    _last: dict[str, float] = {}  # last correction per meeting (per process)

    def __init__(self, lt: LiveTranscript):
        self.lt = lt

    def due(self, last_speech: float) -> bool:
        """Correct now? Every `live_clean_seconds` (default 15 min), in a pause. 0 = only at the end of the call."""
        every = self.lt.s.live_clean_seconds
        if every <= 0:
            return False
        todo = self.pending()
        if not todo:
            return False
        now = time.time()
        last = Cleaner._last.setdefault(str(self.lt.mdir), now)
        paused = now - last_speech > 1.2
        return now - last >= every and paused

    def mark(self):
        Cleaner._last[str(self.lt.mdir)] = time.time()

    def pending(self) -> list[int]:
        done = self.lt.cleaned()
        return [i for i in range(len(self.lt.lines())) if i not in done]

    def run(self) -> list[int]:
        """Corrects ALL pending lines, in blocks of 60; returns the corrected indices."""
        self.mark()
        done: list[int] = []
        while (chunk := self._run_chunk()):
            done += chunk
        return done

    def _run_chunk(self) -> list[int]:
        """Corrects up to 60 pending lines. If Claude fails, the raw text is kept."""
        from . import llm
        lines = self.lt.lines()
        todo = self.pending()[:60]
        if not todo:
            return []
        done = self.lt.cleaned()
        ctx_idx = [i for i in range(todo[0]) if i in done][-8:]
        ctx = "\n".join(f"{lines[i].speaker}: {done[i]}" for i in ctx_idx if done[i]) or "(start)"
        new = "\n".join(f"{i}|{lines[i].speaker}: {lines[i].text}" for i in todo)
        fixed = {i: lines[i].text for i in todo}
        voices = {l.speaker for l in lines if is_call(l.speaker) and l.speaker != "Call"}
        names = self.lt.names()
        rule = NAMES_RULE.format(known=", ".join(f"{k} = {v}" for k, v in sorted(names.items())) or "none") \
            if voices else ""
        try:
            out = llm.run_llm(self.lt.s, CLEAN_PROMPT.format(vocab=self.lt.refresh_vocab() or "-", ctx=ctx, new=new,
                                                            names_rule=rule), timeout=90)
            for row in out.splitlines():
                m = re.match(r"^\s*(\d+)\s*\|\s*(.*)$", row)
                if m and int(m.group(1)) in fixed:
                    t = re.sub(r"^(Me|Io|Call(?: [A-Z])?)\s*:\s*", "", m.group(2)).strip()
                    fixed[int(m.group(1))] = t
            found = parse_names(out, voices)
            # a name proposed by the LLM never replaces one already given (by the LLM or by the user): a voice that
            # "changes name" is usually several people under one label, and the new name would be applied to all
            # its lines, the old ones too
            for k, v in list(found.items()):
                if k in names:
                    if names[k] != v:
                        print(f"call voices: {k} is {names[k]}, LLM proposed {v}: kept {names[k]}", flush=True)
                    del found[k]
            if found:
                names.update(found)
                self.lt.names_path.write_text(json.dumps(names, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        cur = self.lt.cleaned()
        cur.update(fixed)
        self.lt.clean_path.write_text(json.dumps(cur, ensure_ascii=False))
        return todo


def apply_names(lt: LiveTranscript, found: dict[str, str] = (), timed: list[dict] = ()):
    """Saves what the user said: `found` = a voice is a name for the whole call, `timed` = from second `from` onward
    (rules {"from", "speaker", "name"}). For a meeting already processed the transcript and the note are rewritten
    too; the notes' text is regenerated by `taccuino summarize`."""
    if found:
        lt.names_path.write_text(json.dumps({**lt.names(), **found}, ensure_ascii=False, indent=1), encoding="utf-8")
    if timed:
        lt.renames_path.write_text(json.dumps(lt.renames() + list(timed), ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    tj = lt.mdir / "transcript.json"
    if not tj.exists() or lt.s.final_transcribe or not lt.path.exists():
        return  # still recording (clean_lines() shows the names) or transcript not made from the live lines
    from dataclasses import asdict

    from .pipeline import transcript_text
    lines = lt.clean_lines()
    tj.write_text(json.dumps([asdict(l) for l in lines], ensure_ascii=False, indent=1))
    try:
        note = Path(json.loads((lt.mdir / "meta.json").read_text())["output"])
        head, sep, _ = note.read_text().partition("\n---\n")
    except (OSError, KeyError, ValueError):
        return
    h = head.split("\n")
    if len(h) > 2 and h[2].startswith("*") and " · " in h[2]:  # "*date · duration · speakers*"
        h[2] = h[2].rsplit(" · ", 1)[0] + " · " + ", ".join(sorted({l.speaker for l in lines})) + "*"
    note.write_text("\n".join(h) + sep + "\n## Transcript\n\n" + transcript_text(lines) + "\n")


_NO_NAME = re.compile(r"^(\?+|-+|n/?a|none|nobody|unknown|not (known|clear).*|nessuno|sconosciut[oa]|ignoto|"
                      r"non (so|noto|chiaro).*|call( [a-z])?|io|me)$", re.I)


_ROW = r"^\W*(?:NAME|NOME)\W*\|\s*(Call [A-Z])\s*\|\s*([^|]+?)\s*(?:\|\s*(\d+(?::\d\d){1,2})\s*)?$"


def _rows(out: str, voices: set[str]):
    """(label, name, time or None) of the valid `NAME|Call X|Name[|MM:SS]` lines."""
    for row in out.splitlines():
        m = re.match(_ROW, row, re.I)
        if not m:
            continue
        label = "Call " + m.group(1)[-1].upper()
        name = m.group(2).strip().strip('"*`.,;:')
        if label in voices and name and not _NO_NAME.match(name) and len(name) <= 40 and len(name.split()) <= 4 \
                and not re.search(r"[|:\d]", name):
            yield label, name, m.group(3)


def parse_names(out: str, voices: set[str]) -> dict[str, str]:
    """`NAME|Call X|Name` lines of Haiku's reply → {"Call X": "Name"}, only for existing voices and plausible
    names (no "?", "unknown", sentences). The Italian `NOME|…` of older prompts is accepted too."""
    return {label: name for label, name, at in _rows(out, voices) if at is None}


def parse_renames(out: str, voices: set[str]) -> list[dict]:
    """`NAME|Call X|Name|MM:SS` lines (from that transcript time onward) → rules {"from", "speaker", "name"}."""
    return [{"from": float(sum(int(x) * 60 ** i for i, x in enumerate(reversed(at.split(":"))))),
             "speaker": label, "name": name} for label, name, at in _rows(out, voices) if at]
