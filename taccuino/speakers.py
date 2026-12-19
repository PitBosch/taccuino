"""Distinct voices on the "Call" channel during live transcription, lightweight.

For every committed "Call" line a voice embedding is computed (wespeaker via sherpa-onnx, 1 thread, at most the first
~3 s of speech: ~70-110 ms of CPU) and compared with the centroids of the voices heard so far (cosine similarity):
  - best similarity ≥ `speaker_threshold` → same voice; the centroid (running mean) moves only when the match is
    clear (≥ threshold + CONFIDENT_MARGIN), so borderline lines of another person do not drag it towards a "generic"
    voice that then swallows everyone (seen on Teams calls with many people);
  - otherwise, if the line has enough speech (≥ MIN_NEW_SECS), a new voice is born: "Call A", "Call B", …;
  - lines that are too short create no voices: they go to the most similar one if above threshold, else stay "Call".
Beyond MAX_VOICES voices a line that resembles none stays "Call" (an unlabelled line is better than a wrong voice).
Every decision is appended to `live.speakers.log.jsonl` (similarities and durations only, no audio, no text) to
calibrate `speaker_threshold` on real calls.

The state (centroids) lives in `live.speakers.json` in the meeting folder: if the worker restarts or the console
takes over transcription, the labels stay the same. Only the transcribing process writes (lock `live.lock`),
the others at most read. The model is loaded only at the first "Call" line; if sherpa_onnx or the model are missing,
lines stay "Call" (logged only once).
"""
from __future__ import annotations

import json
import os
import string
from pathlib import Path

import numpy as np

MAX_VOICES = 12
CONFIDENT_MARGIN = 0.05  # how far above the threshold a match must be to update the centroid
MAX_SECS = 3.0       # maximum speech used for the embedding (CPU time almost linear in the duration)
MIN_NEW_SECS = 1.0   # below this, the line creates no new voice (unreliable embedding)
MIN_SECS = 0.5       # below this, no recognition is even attempted
FILE = "live.speakers.json"
LOG_FILE = "live.speakers.log.jsonl"


def voice_label(i: int) -> str:
    return f"Call {string.ascii_uppercase[i]}"


def is_call(speaker: str) -> bool:
    """True for "Call" and for the voices "Call A", "Call B", … (not for the names Haiku gave)."""
    return speaker == "Call" or (speaker.startswith("Call ") and len(speaker) == 6 and speaker[5].isupper())


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class Voices:
    """Online clustering of the embeddings: normalised centroids, cosine similarity."""

    def __init__(self, path: Path | None, threshold: float, max_voices: int = MAX_VOICES):
        self.path, self.threshold, self.max_voices = path, threshold, max_voices
        self.sums: list[np.ndarray] = []  # sum of the normalised embeddings (the centroid is its direction)
        self.counts: list[int] = []
        self._mtime = None
        self.load()

    # ---------- state on disk ----------
    def load(self):
        """Reloads the state if the file changed (another process may have transcribed meanwhile)."""
        if self.path is None:
            return
        try:
            mtime = self.path.stat().st_mtime_ns
            if mtime == self._mtime:
                return
            data = json.loads(self.path.read_text(encoding="utf-8"))
            sums = [np.asarray(v, dtype=np.float32) for v in data["sums"]]
            counts = [int(c) for c in data["counts"]]
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            return
        if len(sums) == len(counts):
            self.sums, self.counts, self._mtime = sums, counts, mtime

    def save(self):
        if self.path is None:
            return
        data = {"threshold": self.threshold, "counts": self.counts,
                "sums": [[round(float(x), 5) for x in v] for v in self.sums]}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        try:
            os.replace(tmp, self.path)
        except OSError:  # Windows: a reader may have the file open
            self.path.write_text(tmp.read_text(encoding="utf-8"), encoding="utf-8")
            tmp.unlink(missing_ok=True)
        try:
            self._mtime = self.path.stat().st_mtime_ns
        except OSError:
            self._mtime = None

    # ---------- assignment ----------
    def sims(self, emb: np.ndarray) -> list[float]:
        e = _unit(emb)
        return [float(np.dot(_unit(s), e)) for s in self.sums]

    def best(self, emb: np.ndarray) -> tuple[int, float]:
        """(index, similarity) of the most similar voice; (-1, -1) if there are none yet."""
        if not self.sums:
            return -1, -1.0
        sims = self.sims(emb)
        i = int(np.argmax(sims))
        return i, sims[i]

    def assign(self, emb: np.ndarray, speech_secs: float) -> str:
        """Label for a "Call" line with this embedding and `speech_secs` seconds of speech."""
        self.load()
        sims = self.sims(emb) if self.sums else []
        i = int(np.argmax(sims)) if sims else -1
        sim = sims[i] if sims else -1.0
        if i >= 0 and sim >= self.threshold:
            label = voice_label(i)
            # short lines and borderline matches do not move the centroid
            if speech_secs >= MIN_NEW_SECS and sim >= self.threshold + CONFIDENT_MARGIN:
                self.sums[i] = self.sums[i] + _unit(emb)
                self.counts[i] += 1
                self.save()
        elif speech_secs < MIN_NEW_SECS or len(self.sums) >= self.max_voices:
            label = "Call"
        else:
            self.sums.append(_unit(emb))
            self.counts.append(1)
            self.save()
            label = voice_label(len(self.sums) - 1)
        self._log(label, sims, speech_secs)
        return label

    def _log(self, label: str, sims: list[float], secs: float):
        if self.path is None:
            return
        top = sorted(sims, reverse=True)
        row = {"label": label, "secs": round(secs, 2), "best": round(top[0], 3) if top else None,
               "second": round(top[1], 3) if len(top) > 1 else None, "voices": len(self.sums),
               "threshold": self.threshold}
        try:
            with open(self.path.with_name(LOG_FILE), "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError:
            pass


class Embedder:
    """Wespeaker embedding extractor, loaded on first use; None if not available."""

    def __init__(self, log=print):
        self.log, self.ex, self.failed = log, None, False

    def _load(self) -> bool:
        if self.ex is not None:
            return True
        if self.failed:
            return False
        try:
            import sherpa_onnx

            from .engines import embedding_model
            model = embedding_model()
            if model is None:
                raise FileNotFoundError("embedding model not downloaded (taccuino download)")
            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=model, num_threads=1)
            self.ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            return True
        except Exception as e:  # noqa: BLE001
            self.failed = True
            self.log(f"call voices: not available ({e}); lines stay \"Call\"")
            return False

    def __call__(self, samples: np.ndarray, sr: int) -> np.ndarray | None:
        if len(samples) < int(MIN_SECS * sr) or not self._load():
            return None
        try:
            st = self.ex.create_stream()
            st.accept_waveform(sr, np.ascontiguousarray(samples, dtype=np.float32))
            st.input_finished()
            if not self.ex.is_ready(st):
                return None
            return np.asarray(self.ex.compute(st), dtype=np.float32)
        except Exception as e:  # noqa: BLE001
            self.failed, self.ex = True, None
            self.log(f"call voices: embedding error ({e}); lines stay \"Call\"")
            return None


class CallSpeakers:
    """Connects `LiveTranscript` to embedding + clustering: labels the "Call" lines just committed."""

    def __init__(self, mdir: Path, threshold: float, log=print, embedder=None):
        self.voices = Voices(Path(mdir) / FILE, threshold)
        self.embed = embedder or Embedder(log)

    def label(self, call_audio: np.ndarray, speech: np.ndarray, frame: int, sr: int) -> str:
        """call_audio: the line's Call channel; speech: mask of frames with speech (length = whole frames)."""
        idx = np.flatnonzero(speech)
        if not len(idx):
            return "Call"
        idx = idx[: int(MAX_SECS * sr / frame)]
        samples = call_audio[: len(speech) * frame].reshape(-1, frame)[idx].ravel()
        secs = len(samples) / sr
        if secs < MIN_SECS:
            return "Call"
        emb = self.embed(samples, sr)
        if emb is None:
            return "Call"
        return self.voices.assign(emb, secs)
