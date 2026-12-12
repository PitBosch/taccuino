"""Audio capture on Windows (WASAPI), recording only.

Two threads read the microphone and system audio (loopback of the default output) with `soundcard`;
a third thread aligns them to the clock, interleaves them and pipes them to ffmpeg, which writes the same
16 kHz stereo FLAC as on Linux: L channel = microphone, R channel = system audio.
Clock alignment is needed because WASAPI loopback sends nothing while nothing is playing:
the missing channel is filled with silence.

The writer runs LATENCY behind the wall clock (jitter buffer). A channel that delivered recently is
waited for instead of being padded: padding a late block with zeros punched ~50 ms holes into speech.
Only a channel that has been silent for longer than LATENCY (idle loopback) is filled with zeros.
Capture runs at 48 kHz and ffmpeg resamples to 16 kHz with a proper low-pass filter.
"""
from __future__ import annotations

import collections
import ctypes
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from .system import NO_WINDOW

SR = 16000                    # sample rate of the FLAC
CAPTURE_SR = 48000            # typical Windows mix format; ffmpeg resamples to SR
BLOCK = CAPTURE_SR // 20      # 50 ms
LATENCY = 0.4                 # the writer stays this far behind real time to absorb capture jitter
MAX_WAIT = 2.0                # a "live" channel that stalls longer than this is padded anyway
MAX_LAG = int(1.5 * CAPTURE_SR)  # beyond 1.5 s of backlog on a channel the oldest audio is dropped (clock drift)
DEVICE_CHECK = 5.0            # seconds between checks of the default devices


def _audio_thread() -> int | None:
    """Registers the calling thread with the Multimedia Class Scheduler ("Audio"): Windows then schedules it ahead
    of normal work, so a busy CPU (transcription, Teams) does not delay the reads. Returns the handle to revert."""
    try:
        task = ctypes.c_ulong(0)
        f = ctypes.windll.avrt.AvSetMmThreadCharacteristicsW
        f.restype = ctypes.c_void_p  # a HANDLE: 64 bit
        return f("Audio", ctypes.byref(task)) or None
    except (AttributeError, OSError):
        return None


def _end_audio_thread(h: int | None) -> None:
    if h:
        try:
            f = ctypes.windll.avrt.AvRevertMmThreadCharacteristics
            f.argtypes = [ctypes.c_void_p]
            f(h)
        except (AttributeError, OSError):
            pass


def _open_devices(mic: str, system: str):
    import soundcard as sc
    m = sc.default_microphone() if mic in ("", "default") else sc.get_microphone(mic)
    spk = sc.default_speaker() if system in ("", "default", "@DEFAULT_MONITOR@") else sc.get_speaker(system)
    loop = sc.get_microphone(id=str(spk.name), include_loopback=True)
    return m, loop


class Recorder:
    """Same interface as the Linux Recorder: start / stop / alive / pid."""

    def __init__(self, mic: str, system: str, out: Path):
        self.mic, self.system, self.out = mic, system, out
        self.proc: subprocess.Popen | None = None
        self._stop = threading.Event()
        self._bufs = [collections.deque(), collections.deque()]
        self._have = [0, 0]                     # samples buffered per channel
        self._last = [float("-inf")] * 2        # monotonic time of the last block per channel
        self._switch = [threading.Event(), threading.Event()]
        self._devs: list = []
        self._t0, self._written = 0.0, 0
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self.error = ""

    @property
    def pid(self) -> int | None:
        # this process (python) opens the microphone, not ffmpeg
        return os.getpid()

    def _watch_devices(self):
        # Enumerating devices can take a while: done here, never inside the capture loop,
        # so the capture threads never stop reading (a late read loses audio in WASAPI).
        while not self._stop.wait(DEVICE_CHECK):
            try:
                new = _open_devices(self.mic, self.system)
            except Exception:  # noqa: BLE001
                continue
            with self._lock:
                for i in (0, 1):
                    if str(new[i].name) != str(self._devs[i].name):
                        self._devs[i] = new[i]
                        self._switch[i].set()

    def _capture(self, idx: int, channels: int):
        # Reopens the device when the default changes (headphones plugged in, Teams switching output).
        mm = _audio_thread()
        try:
            while not self._stop.is_set():
                self._switch[idx].clear()
                with self._lock:
                    dev = self._devs[idx]
                with dev.recorder(samplerate=CAPTURE_SR, channels=channels, blocksize=BLOCK) as rec:
                    while not self._stop.is_set() and not self._switch[idx].is_set():
                        x = rec.record(numframes=BLOCK)
                        if x is None or len(x) == 0:
                            continue
                        self._push(idx, x)
        except Exception as e:  # noqa: BLE001
            self.error = f"{'microphone' if idx == 0 else 'system'} capture: {e}"
            self._stop.set()
        finally:
            _end_audio_thread(mm)

    def _push(self, idx: int, x) -> None:
        x = np.asarray(x, dtype=np.float32)
        x = x.mean(axis=1) if x.ndim == 2 else x
        with self._lock:
            self._bufs[idx].append(x)
            self._have[idx] += len(x)
            self._last[idx] = time.monotonic()

    def _take(self, idx: int, n: int) -> np.ndarray:
        with self._lock:
            buf = self._bufs[idx]
            while self._have[idx] - n > MAX_LAG and buf:  # too far behind: drop the oldest
                self._have[idx] -= len(buf.popleft())
            out, got = [], 0
            while buf and got < n:
                b = buf.popleft()
                if got + len(b) > n:
                    buf.appendleft(b[n - got:])
                    b = b[: n - got]
                out.append(b)
                got += len(b)
            self._have[idx] -= got
        x = np.concatenate(out) if out else np.zeros(0, np.float32)
        return np.pad(x, (0, n - len(x))) if len(x) < n else x

    def _due(self, now: float) -> int:
        """How many samples to write now: what the clock asks for, minus what a live channel has not
        delivered yet (it is late, not silent: wait for it rather than writing zeros)."""
        due = int((now - self._t0 - LATENCY) * CAPTURE_SR) - self._written
        if due <= 0:
            return 0
        n = due
        with self._lock:
            for i in (0, 1):
                if now - self._last[i] < LATENCY:
                    n = min(n, self._have[i])
        if due - n > MAX_WAIT * CAPTURE_SR:  # stalled too long: give up waiting
            n = due
        return n

    def _writer(self):
        self._t0 = time.monotonic()
        mm = _audio_thread()
        try:
            while not self._stop.is_set():
                time.sleep(0.05)
                n = self._due(time.monotonic())
                if n <= 0:
                    continue
                st = np.stack([self._take(0, n), self._take(1, n)], axis=1)
                pcm = (np.clip(st, -1, 1) * 32767).astype("<i2").tobytes()
                self.proc.stdin.write(pcm)
                self.proc.stdin.flush()
                self._written += n
        except (BrokenPipeError, OSError, ValueError) as e:
            self.error = self.error or f"ffmpeg: {e}"
            self._stop.set()
        finally:
            _end_audio_thread(mm)

    def start(self) -> None:
        self._devs = list(_open_devices(self.mic, self.system))
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-f", "s16le", "-ar", str(CAPTURE_SR), "-ac", "2", "-i", "pipe:0",
               "-ar", str(SR), "-c:a", "flac", "-flush_packets", "1", str(self.out)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, **NO_WINDOW)
        self._threads = [threading.Thread(target=self._capture, args=(0, 1), daemon=True),
                         threading.Thread(target=self._capture, args=(1, 2), daemon=True),
                         threading.Thread(target=self._writer, daemon=True),
                         threading.Thread(target=self._watch_devices, daemon=True)]
        for t in self._threads:
            t.start()

    def alive(self) -> bool:
        return bool(self.proc and self.proc.poll() is None and not self._stop.is_set())

    def stop(self) -> str:
        if not self.proc:
            return ""
        self._stop.set()
        for t in self._threads:
            t.join(timeout=3)
        try:
            self.proc.stdin.close()  # EOF: ffmpeg closes the FLAC cleanly (no SIGINT on Windows)
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        err = (self.proc.stderr.read() if self.proc.stderr else b"").decode(errors="ignore")
        return (self.error + "\n" + err).strip()


def list_devices() -> str:
    try:
        return _list_devices()
    except Exception as e:  # noqa: BLE001 - e.g. no audio endpoint at all (VMs, CI): Error 0x80070490
        return f"Audio devices: none found ({e}). Taccuino needs a microphone and an output device to record."


def _list_devices() -> str:
    import soundcard as sc
    rows = ["Microphones:"]
    dm, ds = sc.default_microphone(), sc.default_speaker()
    for m in sc.all_microphones():
        rows.append(f"  {'*' if m.name == dm.name else ' '} {m.name}")
    rows.append("Outputs (system audio is recorded from the loopback of the default one):")
    for s in sc.all_speakers():
        rows.append(f"  {'*' if s.name == ds.name else ' '} {s.name}")
    rows.append("(* = default; to change them: taccuino config mic_source \"name\" / system_source \"name\")")
    return "\n".join(rows)
