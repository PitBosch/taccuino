"""Always-on daemon: records meetings while an app uses the microphone and processes them at the end.

Manual control (also for in-person meetings, without an app):
  taccuino start "title"   → writes "start" to the control file
  taccuino stop            → "stop"
  taccuino note "text"     → adds a note to the current meeting
"""
from __future__ import annotations

import json
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

from . import pause
from .audio import Recorder
from . import platforms
from .compat import IS_WIN, NO_WINDOW
from .config import CONTROL_PATH, MEETINGS_DIR, PAUSE_PATH, STATE_PATH, load_settings
from .detect import mic_users
from .pipeline import cleanup_audio


def log(msg: str):
    print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)


class Meeting:
    def __init__(self, manual: bool, title: str = "", apps: list[str] | None = None):
        self.started = time.time()
        self.manual = manual
        self.dir = MEETINGS_DIR / datetime.fromtimestamp(self.started).strftime("%Y-%m-%d_%H%M%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.apps = set(apps or [])
        self.title = title
        self.rec: Recorder | None = None
        self.live: subprocess.Popen | None = None
        self.save_meta()

    def save_meta(self):
        p = self.dir / "meta.json"
        try:
            meta = json.loads(p.read_text())  # keep the folder/note written by the live worker
        except (FileNotFoundError, ValueError):
            meta = {}
        meta.update(started=self.started, manual=self.manual, title=self.title, apps=sorted(self.apps))
        p.write_text(json.dumps(meta, indent=1))


class Daemon:
    def __init__(self):
        self.s = load_settings()
        self.meeting: Meeting | None = None
        self.jobs: queue.Queue[Path] = queue.Queue()
        self.processing: str | None = None
        self.mic_since: float | None = None
        self.free_since: float | None = None
        self.running = True
        self.vocab_check, self.vocab_proc = 0.0, None
        self.paused, self.pause_until = pause.load(PAUSE_PATH)  # survives a restart of the daemon
        self.skipping = False  # ignore the current mic session (`taccuino skip`) until the microphone is free
        self.tray: subprocess.Popen | None = None
        self.tray_started = 0.0
        threading.Thread(target=self._worker, daemon=True).start()

    # ---------- recording ----------
    def start(self, manual: bool, title="", apps=None):
        if self.meeting:
            return
        m = Meeting(manual, title, apps)
        m.rec = Recorder(self.s.mic_source, self.s.system_source, m.dir / "audio.flac")
        m.rec.start()
        if self.s.live_transcribe:  # live transcription + notes in a separate process
            out = sys.stdout if IS_WIN and hasattr(sys.stdout, "fileno") else None
            m.live = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "taccuino.cli", "live-worker", str(m.dir)],
                                      stdin=subprocess.DEVNULL, stdout=out, stderr=out, **NO_WINDOW)
        self.meeting = m
        log(f"● recording started ({'manual' if manual else ', '.join(m.apps)}) → {m.dir.name}")

    def stop(self, reason="", discard=False):
        """Closes the recording and queues it for processing; with `discard` deletes it (audio and folder) instead."""
        m = self.meeting
        if not m:
            return
        self.meeting = None
        err = m.rec.stop() if m.rec else ""
        dur = time.time() - m.started
        m.save_meta()
        if err.strip():
            log(f"ffmpeg: {err.strip()[-300:]}")
        short = dur < self.s.min_meeting_seconds and not m.manual
        if m.live and m.live.poll() is None:
            if short or discard:
                m.live.kill()
                m.live.wait()
            else:
                (m.dir / "live.stop").touch()  # the worker does a last round of corrections/notes, then exits
        if discard:
            log(f"■ recording skipped and deleted {reason}".strip())
            shutil.rmtree(m.dir, ignore_errors=True)
            return
        if short:
            log(f"■ {dur:.0f}s recording discarded (too short)")
            shutil.rmtree(m.dir, ignore_errors=True)  # on Windows a file kept open (e.g. by the console) must not block the daemon
            return
        log(f"■ recording closed after {dur / 60:.1f} min {reason}; queued for processing")

        def enqueue(live=m.live, d=m.dir):  # wait for the live worker without blocking detection
            if live:
                try:
                    live.wait(timeout=150)
                except subprocess.TimeoutExpired:
                    live.kill()
            self.jobs.put(d)
        threading.Thread(target=enqueue, daemon=True).start()

    # ---------- processing ----------
    def _worker(self):
        while True:
            d = self.jobs.get()
            self.processing = d.name
            self.write_state()
            try:
                # separate process: diarization and ASR do not block call detection
                # (native libraries hold the GIL and would stall the main loop)
                out = sys.stdout if IS_WIN and hasattr(sys.stdout, "fileno") else None  # on Windows: into the log
                r = subprocess.run([sys.executable, "-X", "utf8", "-m", "taccuino.cli", "process", str(d)],
                                   stdin=subprocess.DEVNULL, stdout=out, stderr=out, **NO_WINDOW)
                if r.returncode:
                    log(f"[{d.name}] processing failed (exit {r.returncode})")
            except Exception:  # noqa: BLE001
                log(f"[{d.name}] error:\n{traceback.format_exc()}")
            finally:
                self.processing = None
                self.write_state()
                cleanup_audio(MEETINGS_DIR, self.s.keep_audio_days)

    # ---------- state and control ----------
    def write_state(self, users=None):
        m = self.meeting
        STATE_PATH.write_text(json.dumps({
            "pid": __import__("os").getpid(),
            "live_pid": m.live.pid if m and m.live and m.live.poll() is None else None,
            "updated": time.time(),
            "recording": bool(m), "meeting_dir": str(m.dir) if m else None,
            "manual": m.manual if m else None, "since": m.started if m else None,
            "apps": sorted(m.apps) if m else [], "mic_users": users or [],
            "processing": self.processing, "queue": self.jobs.qsize(),
            "paused": self.paused, "pause_until": self.pause_until, "skipping": self.skipping}, indent=1))

    def _control(self):
        if not CONTROL_PATH.exists():
            return
        cmd = CONTROL_PATH.read_text().strip()
        CONTROL_PATH.unlink(missing_ok=True)
        verb, _, arg = cmd.partition(" ")
        if verb == "start":
            if self.meeting and not self.meeting.manual:
                self.meeting.manual = True  # from now on it no longer stops by itself
                self.meeting.title = arg or self.meeting.title
                self.meeting.save_meta()
            else:
                self.start(True, arg)
        elif verb == "stop":
            self.stop("(manual)")
        elif verb == "split":  # back-to-back calls: close this recording and open another one right away
            if self.meeting:
                manual, apps = self.meeting.manual, self.meeting.apps
                self.stop("(split)")
                self.start(manual, arg, apps)
            else:
                self.start(True, arg)
        elif verb == "pause":  # arg: deadline (epoch seconds) or "forever"; the CLI parses the human duration
            try:
                until = pause.decode(arg)
            except ValueError:
                log(f"invalid pause {arg!r} ignored")
                return
            self.paused, self.pause_until = True, until
            pause.save(PAUSE_PATH, until)
            if self.meeting:  # stops and KEEPS the recording (it is processed as usual); `skip` is the one that deletes
                self.stop("(paused)")
            self.mic_since = None
            log(pause.describe(until))
        elif verb == "resume":
            self.resume()
        elif verb == "skip":
            if self.meeting:
                self.stop("(skip)", discard=True)
            self.skipping = True  # cleared by _detect when the microphone is released
            self.mic_since = None
            log("skip: this call will not be recorded")
        elif verb == "quit":  # used by `taccuino quit` / uninstall-service (Windows has no SIGTERM)
            log("shutdown requested")
            self.running = False
        elif verb == "reload":
            self.s = load_settings()
            log("settings reloaded")

    def resume(self):
        if self.paused:
            log("resumed")
        self.paused, self.pause_until = False, None
        pause.clear(PAUSE_PATH)

    def _detect(self, users, now: float):
        """Automatic start/stop from the microphone users. Nothing starts while paused or skipping."""
        if self.paused and self.pause_until is not None and now >= self.pause_until:
            log("pause over")
            self.resume()
        if not users:
            self.skipping = False  # the app released the microphone: the next session is recorded again
        elif self.paused:
            self.skipping = True   # a call that started during the pause is not picked up when the pause ends
        blocked = self.paused or self.skipping
        if users:
            self.free_since = None
            self.mic_since = None if blocked else (self.mic_since or now)
            if self.meeting:
                self.meeting.apps |= {u.app for u in users}
            elif not blocked and now - self.mic_since >= self.s.start_delay:
                self.start(False, apps=[u.app for u in users])
        else:
            self.mic_since = None
            self.free_since = self.free_since or now
            if self.meeting and not self.meeting.manual and now - self.free_since >= self.s.stop_delay:
                self.stop("(microphone free)")

    def _maybe_start_tray(self):
        """Tray icon (Windows, Linux desktops) in its own process (a crash there never touches the recording)."""
        if not (self.s.tray and platforms.tray_supported):
            return
        if self.tray is None or self.tray.poll() is not None:
            if self.tray is not None and time.time() - self.tray_started < 60:
                return  # it exited by itself right away: do not respawn in a loop
            out = sys.stdout if IS_WIN and hasattr(sys.stdout, "fileno") else None
            self.tray = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "taccuino.cli", "tray"],
                                         stdin=subprocess.DEVNULL, stdout=out, stderr=out, **NO_WINDOW)
            self.tray_started = time.time()

    def _maybe_refresh_vocab(self):
        """When idle (no call, no processing) rebuilds the vocabulary from the vault every vocab_refresh_days."""
        if self.vocab_proc and self.vocab_proc.poll() is None:
            return
        if self.meeting or self.processing or time.time() - self.vocab_check < 3600:
            return
        self.vocab_check = time.time()
        from .vocab import stale
        try:
            if not stale(self.s):
                return
        except Exception:  # noqa: BLE001
            return
        log("rebuilding the vocabulary from the Obsidian vault …")
        out = sys.stdout if IS_WIN and hasattr(sys.stdout, "fileno") else None
        self.vocab_proc = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "taccuino.cli", "vocabulary"],
                                           stdin=subprocess.DEVNULL, stdout=out, stderr=out, **NO_WINDOW)

    def loop(self):
        MEETINGS_DIR.mkdir(parents=True, exist_ok=True)
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "running", False))
        if IS_WIN and hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, lambda *_: setattr(self, "running", False))
        log(f"taccuino listening (ASR {self.s.asr[0].split('/')[-1]} @ {self.s.asr[1]}, "
            f"auto-detect {'on' if self.s.auto_detect else 'off'}{', ' + pause.describe(self.pause_until) if self.paused else ''}, output {self.s.output_dir})")
        # resume processing left half-done (e.g. after a reboot)
        for d in sorted(MEETINGS_DIR.glob("*/audio.flac")):
            if not (d.parent / "transcript.json").exists():
                self.jobs.put(d.parent)
        try:
            while self.running:
                self._control()
                pids = {self.meeting.rec.pid} if self.meeting and self.meeting.rec and self.meeting.rec.pid else set()
                users = mic_users(self.s.ignore_apps, pids) if self.s.auto_detect else []
                now = time.time()
                self._detect(users, now)
                if self.meeting and self.meeting.rec and not self.meeting.rec.alive():
                    log(f"audio capture ended unexpectedly {getattr(self.meeting.rec, 'error', '')}".strip())
                    self.stop("(capture error)")
                self.write_state([f"{u.app} ({u.binary})" for u in users])
                self._maybe_refresh_vocab()
                self._maybe_start_tray()
                time.sleep(2)
        finally:
            # unfinished processing resumes at the next start
            self.stop("(daemon stopped)")
            if self.tray and self.tray.poll() is None:
                self.tray.terminate()
            STATE_PATH.unlink(missing_ok=True)


def run():
    if IS_WIN and (sys.stdout is None or not sys.stdout.isatty()):
        # with pythonw there is no console: everything goes to daemon.log
        from .config import DATA_DIR
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        path = DATA_DIR / "daemon.log"
        try:  # keep it small: one previous file, a few MB each
            if path.stat().st_size > 5 * 1024 * 1024:
                path.replace(path.with_suffix(".log.1"))
        except OSError:
            pass
        f = open(path, "a", buffering=1, encoding="utf-8")
        sys.stdout = sys.stderr = f
    try:
        Daemon().loop()
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:  # remembered so the console can offer `taccuino send-diagnostic`
        from .diagnostics import record_crash
        record_crash(e)
        raise
