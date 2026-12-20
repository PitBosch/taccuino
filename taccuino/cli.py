"""taccuino — records, diarizes and transcribes meetings locally (CPU or Intel GPU/NPU); a coding-agent harness (Claude Code by default) writes the notes.

  taccuino                        interactive console (recap the last 5 min, questions, notes…)
  taccuino recap [MIN]            recaps the last MIN minutes (default 5) of the meeting
  taccuino ask "question"         asks the LLM about the current (or last) meeting
  taccuino captions               small always-on-top window with the live transcript
  taccuino daemon                 runs the always-on service (usually via systemd / Task Scheduler)
  taccuino install-service        installs and starts the service (systemd user unit on Linux, login task on Windows)
  taccuino uninstall-service      stops and removes the service
  taccuino quit                   stops the daemon (closing the current recording cleanly)
  taccuino status                 daemon state and apps using the microphone
  taccuino start ["title"]        starts a manual recording (e.g. an in-person meeting)
  taccuino stop                   stops the current recording
  taccuino pause [DURATION]       no automatic recording for 30m, 2h, 1h30m, until-tomorrow, until-15:30 (no argument:
                                  until `resume`); a recording in progress is stopped and kept
  taccuino resume                 automatic recording on again
  taccuino skip                   this call must not be recorded: stops and DELETES the recording in progress and
                                  ignores the microphone until the app releases it
  taccuino wake [WORDS…|off]      silent notification when someone in the call says one of WORDS (your name, a
                                  project…; a phrase goes in quotes); no argument: shows them; off: no words
  taccuino tray                   tray icon, Windows and Linux desktops (started by the daemon; `tray` setting)
  taccuino split [DIR [MM:SS]]    no arguments: closes the meeting and opens a new one (back-to-back calls);
                                  with DIR: splits a recording (at MM:SS, or where Haiku decides)
  taccuino note "text"            note for the secretary (Haiku): note + optional Jira task
  taccuino jira [ok N|no N]       the secretary's Jira proposals
  taccuino vocabulary [--show]    Haiku builds the vocabulary (names, projects, terms) from the Obsidian vault
  taccuino process FILE|DIR       processes an audio/video file or a meeting folder
  taccuino summarize DIR          regenerates only the LLM's notes
  taccuino export MEETING --srt|--vtt  exports the live transcript as subtitles
  taccuino list                   latest processed meetings
  taccuino devices                OpenVINO devices and audio sources
  taccuino doctor                 checks requirements and configuration (read-only)
  taccuino setup [--yes …]        configures profile and model for this machine (see --help)
  taccuino download               downloads the models (ASR + diarization) and the native library if needed
  taccuino parakeet-build         builds the native library from source instead (git + cmake + a compiler)
  taccuino config [KEY [VALUE]]   shows/changes the settings
  taccuino version [--check]      installed version (with --check: asks GitHub for the latest release)
  taccuino update [--yes]         upgrades to the latest release (re-runs the installer; settings and notes stay)
  taccuino send-diagnostic ["note"] [--yes|--save]
                                  shows a short report (versions, hardware, last crash, log tail; never audio or
                                  transcripts) and sends it to the developers only if you confirm; --save: zip only

The old Italian command names (riassumi, chiedi, sottotitoli, vocabolario) still work.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import platforms
from .platforms import IS_WIN
from .split import parse_ts
from . import pause as pause_mod
from .config import CONTROL_PATH, DATA_DIR, MEETINGS_DIR, STATE_PATH, load_settings, save_settings

# old Italian command names, kept so scripts and habits keep working
ALIASES = {"riassumi": "recap", "chiedi": "ask", "sottotitoli": "captions", "vocabolario": "vocabulary",
           "diagnostic": "send-diagnostic"}


def _state():
    for _ in range(5):  # the daemon rewrites the file: for an instant it can be empty or partial
        try:
            st = json.loads(STATE_PATH.read_text())
            return st if time.time() - st.get("updated", 0) < 30 else None
        except FileNotFoundError:
            return None
        except (ValueError, OSError):
            time.sleep(0.05)
    return None


def _send(cmd: str):
    if not _state():
        sys.exit("The daemon is not running (taccuino install-service, or taccuino daemon).")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CONTROL_PATH.write_text(cmd)
    for _ in range(10):
        time.sleep(0.5)
        if not CONTROL_PATH.exists():
            return
    sys.exit("The daemon did not answer.")


def wake_command(s, words: list[str]) -> str:
    """`taccuino wake`: shows, replaces (`wake Anna "budget review"`) or clears (`wake off`) the wake words.
    Comma-separated words are split (`wake Anna,budget`). The live worker reads the change at once."""
    from .wake import word_list
    if not words:
        return ("wake words: " + ", ".join(word_list(s.wake_words))) if word_list(s.wake_words) else \
            'no wake words (e.g. taccuino wake YourName "your project")'
    if [w.lower() for w in words] in (["off"], ["none"], ["no"]):
        s.wake_words = []
        save_settings(s)
        return "wake words off"
    out: list[str] = []
    for w in words:
        for part in w.split(","):
            part = " ".join(part.split())
            if part and part not in out:
                out.append(part)
    s.wake_words = out
    save_settings(s)
    return f"wake words: {', '.join(out)} (a silent notification when someone in the call says them)"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="taccuino", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", help="parakeet | xe | whisper-cpu | npu | cpu")
    sub = ap.add_subparsers(dest="cmd")
    for c in ("daemon", "install-service", "uninstall-service", "quit", "status", "stop", "list", "devices",
              "download"):
        sub.add_parser(c)
    sub.add_parser("parakeet-build").add_argument("--portable", choices=["avx2", "avx512"], default="",
                                                  help="build for any CPU with this SIMD level (release builds)")
    sub.add_parser("doctor")
    st = sub.add_parser("setup")
    st.add_argument("--yes", action="store_true", help="apply without asking (required without a terminal)")
    st.add_argument("--profile", default=argparse.SUPPRESS, help="xe | parakeet | whisper-cpu | npu | cpu")
    st.add_argument("--output-dir", default="", help="folder where notes are written")
    st.add_argument("--language", default="", help="language of the meetings: it, en… or auto (default: the system's)")
    st.add_argument("--model", default="", help="parakeet-q4 | turbo-q8-cpu | turbo-int8 | turbo-int4 | small-int8 | small-int4 | base-int8")
    st.add_argument("--download", action="store_true", help="download the ASR model")
    st.add_argument("--with-diarization", action="store_true", help="with --download: also download diarization")
    st.add_argument("--llm", default="", help="harness that writes the notes: claude | codex | gemini | opencode | custom "
                    "(default: Claude Code if installed, else the first one found)")
    st.add_argument("--service", action="store_true", help="install the start-at-login service")
    sub.add_parser("console").add_argument("--plain", action="store_true", help="simple console, no TUI")
    sub.add_parser("recap", aliases=["riassumi"]).add_argument("minutes", nargs="?", default="5")
    sub.add_parser("ask", aliases=["chiedi"]).add_argument("question", nargs="+")
    sub.add_parser("captions", aliases=["sottotitoli"])
    sub.add_parser("live-worker").add_argument("dir")
    sub.add_parser("jira").add_argument("args", nargs="*")
    v = sub.add_parser("vocabulary", aliases=["vocabolario"])
    v.add_argument("--vault", default=""); v.add_argument("--show", action="store_true")
    sp = sub.add_parser("split"); sp.add_argument("dir", nargs="?"); sp.add_argument("at", nargs="?")
    sub.add_parser("pause").add_argument("duration", nargs="?", default="")
    sub.add_parser("wake").add_argument("words", nargs="*")
    for c in ("resume", "skip", "tray"):
        sub.add_parser(c)
    sub.add_parser("start").add_argument("title", nargs="?", default="")
    sub.add_parser("note").add_argument("text", nargs="+")
    p = sub.add_parser("process"); p.add_argument("path"); p.add_argument("--title", default="")
    p.add_argument("--no-summary", action="store_true")
    sub.add_parser("summarize").add_argument("dir")
    ex = sub.add_parser("export", help="export the live transcript as subtitles")
    ex.add_argument("dir", metavar="MEETING", help="meeting folder path or ID")
    formats = ex.add_mutually_exclusive_group(required=True)
    formats.add_argument("--srt", action="store_true", help="write SubRip subtitles")
    formats.add_argument("--vtt", action="store_true", help="write WebVTT subtitles")
    c = sub.add_parser("config"); c.add_argument("key", nargs="?"); c.add_argument("value", nargs="?")
    sub.add_parser("version").add_argument("--check", action="store_true")
    u = sub.add_parser("update"); u.add_argument("--yes", action="store_true")
    u.add_argument("--ref", default="", help="install this tag or branch instead of the latest release")
    d = sub.add_parser("send-diagnostic", aliases=["diagnostic"])
    d.add_argument("note", nargs="*", help="what happened, in a few words (optional)")
    d.add_argument("--yes", action="store_true", help="send without asking (the report is still printed)")
    d.add_argument("--save", action="store_true", help="only save the zip, send nothing")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["send"] and argv[1:2] in (["diagnostic"], ["diagnostics"]):  # `taccuino send diagnostic`
        argv = ["send-diagnostic", *argv[2:]]
    a = ap.parse_args(argv)
    a.cmd = ALIASES.get(a.cmd, a.cmd)
    if IS_WIN and not sys.flags.utf8_mode and a.cmd not in ("daemon", "process"):
        print("⚠ Python is not in UTF-8 mode: run `setx PYTHONUTF8 1` once and reopen the terminal "
              "(otherwise accents and notes can get garbled).", file=sys.stderr)
    if a.cmd == "export":
        from .subtitles import export_subtitles
        mdir = Path(a.dir).expanduser()
        if not mdir.is_absolute() and not mdir.exists():
            mdir = MEETINGS_DIR / a.dir
        try:
            print(export_subtitles(mdir, webvtt=a.vtt))
        except FileExistsError as e:
            sys.exit(f"Subtitle file already exists: {e.filename}")
        except (OSError, ValueError) as e:
            sys.exit(str(e))
        return
    if a.profile:
        os.environ["TACCUINO_PROFILE"] = a.profile
    if a.cmd == "daemon":
        platforms.set_priority("capture")      # the recording must never wait for the transcription
    elif a.cmd in ("live-worker", "process", "vocabulary"):
        platforms.set_priority("background")
    s = load_settings()

    if a.cmd in (None, "console"):
        plain = getattr(a, "plain", False) or not (sys.stdin.isatty() and sys.stdout.isatty())
        try:
            if plain:
                raise ImportError
            from .tui import run
        except ImportError:  # no terminal (or prompt_toolkit missing): simple console
            from .console import run
        run()

    elif a.cmd == "doctor":
        from .setup_wizard import doctor
        sys.exit(1 if doctor() else 0)

    elif a.cmd == "setup":
        from .setup_wizard import setup
        setup(a.yes, a.output_dir, a.model, a.profile or "", a.download, a.service, a.with_diarization, a.language,
              a.llm)

    elif a.cmd == "vocabulary":
        from .vocab import VOCAB_PATH, build, terms
        if a.show:
            t = terms(s)
            print(f"{len(t)} terms ({VOCAB_PATH}):\n" + ", ".join(t))
        else:
            build(s, Path(a.vault).expanduser() if a.vault else None)

    elif a.cmd == "jira":
        from .console import Console
        Console().handle("jira " + " ".join(a.args))

    elif a.cmd == "live-worker":
        from .live_worker import run
        run(a.dir)

    elif a.cmd == "captions":
        from .captions import run
        run()

    elif a.cmd in ("recap", "ask"):
        from .console import Console
        c = Console()
        c.handle(f"r {a.minutes}") if a.cmd == "recap" else c.question(" ".join(a.question))

    elif a.cmd == "daemon":
        from .daemon import run
        run()

    elif a.cmd == "install-service":
        platforms.install_service()

    elif a.cmd == "uninstall-service":
        if _state():
            _send("quit")
        platforms.uninstall_service()

    elif a.cmd == "quit":
        _send("quit"); print("daemon stopped")

    elif a.cmd == "status":
        st = _state()
        if not st:
            print("daemon: not running")
        else:
            if st.get("paused"):
                print(pause_mod.describe(st.get("pause_until")))
            if st["recording"]:
                mins = (time.time() - st["since"]) / 60
                print(f"● recording for {mins:.1f} min ({'manual' if st['manual'] else ', '.join(st['apps'])})")
            elif st.get("skipping"):
                print("○ skipping this call (not recorded) until the microphone is released")
            elif not st.get("paused"):
                print("○ listening, no meeting")
            print(f"microphone used by: {', '.join(st['mic_users']) or 'nobody'}")
            if st["processing"]:
                print(f"processing: {st['processing']} (+{st['queue']} queued)")
            daemon_mb = platforms.process_memory_mb(st["pid"]) if st.get("pid") else None
            worker_mb = platforms.process_memory_mb(st["live_pid"]) if st.get("live_pid") else None
            mem_parts = []
            if daemon_mb is not None:
                mem_parts.append(f"daemon {daemon_mb:.0f} MB")
            if worker_mb is not None:
                mem_parts.append(f"live worker {worker_mb:.0f} MB")
            if mem_parts:
                print(f"memory: {', '.join(mem_parts)}")
        print(f"profile: {s.profile} ({s.asr[0].split('/')[-1]} @ {s.asr[1]}), output: {s.output_dir}")
        from .wake import word_list
        if word_list(getattr(s, "wake_words", None)):
            print(f"wake words: {', '.join(word_list(s.wake_words))}")
        from .updates import startup_notices
        for n in startup_notices(s):
            print(n)

    elif a.cmd == "wake":
        print(wake_command(s, a.words))

    elif a.cmd == "pause":
        try:
            until = pause_mod.parse_deadline(a.duration)
        except ValueError as e:
            sys.exit(str(e))
        _send(f"pause {pause_mod.encode(until)}"); print(pause_mod.describe(until))
    elif a.cmd == "resume":
        _send("resume"); print("▶ automatic recording on again (a call already in progress is not recorded: taccuino start)")
    elif a.cmd == "skip":
        _send("skip"); print("✖ this call will not be recorded (recording in progress deleted)")
    elif a.cmd == "tray":
        from .tray import run
        run(s)

    elif a.cmd == "start":
        _send(f"start {a.title}".strip()); print("● recording started")
    elif a.cmd == "split" and not a.dir:
        _send("split"); print("✂ recording split: the new meeting starts now")

    elif a.cmd == "split":
        from .pipeline import process_meeting
        from .split import find_splits, split_meeting
        from .live import LiveTranscript
        mdir = Path(a.dir).expanduser()
        if not mdir.is_absolute() and not mdir.exists():
            mdir = MEETINGS_DIR / a.dir
        if a.at:
            cuts = [(parse_ts(a.at), "manual cut")]
        else:
            print("the LLM is looking for where the next meeting starts …")
            cuts = find_splits(s, LiveTranscript(mdir, s).clean_lines())
            if not cuts:
                sys.exit("Haiku sees only one meeting in this recording. Give the point yourself: taccuino split DIR MM:SS")
        parts = []
        for at, why in reversed(cuts):
            parts.insert(0, split_meeting(mdir, at, why))
        for d in (mdir, *parts):
            print(process_meeting(d, s))

    elif a.cmd == "stop":
        _send("stop"); print("■ recording stopped, processing queued")

    elif a.cmd == "note":
        from .console import Console
        Console().handle("n " + " ".join(a.text))
        time.sleep(0.2)
        import threading
        for t in threading.enumerate():  # wait for the secretary before exiting
            if t is not threading.main_thread():
                t.join(timeout=120)

    elif a.cmd == "list":
        rows = []
        for m in sorted(MEETINGS_DIR.glob("*/meta.json"), reverse=True)[:20]:
            meta = json.loads(m.read_text())
            state = "✓" if meta.get("output") else "…"
            rows.append(f"{state} {datetime.fromtimestamp(meta['started']):%d/%m %H:%M}  "
                        f"{meta.get('title') or '-':40.40}  {meta.get('output', m.parent)}")
        print("\n".join(rows) or "no meetings")

    elif a.cmd == "devices":
        from .config import require_whisper
        require_whisper("Listing OpenVINO devices")
        import openvino as ov
        core = ov.Core()
        for d in core.available_devices:
            print(f"{d:6} {core.get_property(d, 'FULL_DEVICE_NAME')}")
        if "NPU" not in core.available_devices:
            print("NPU    not found (needs a Core Ultra + Intel NPU driver"
                  f"{'' if IS_WIN else ': intel/linux-npu-driver'})")
        print("\n" + platforms.list_audio_devices())
        if not shutil.which("ffmpeg"):
            print("\n⚠ ffmpeg not found in PATH" + (f" ({platforms.ffmpeg_hint})" if platforms.ffmpeg_hint else ""))

    elif a.cmd == "download":
        from .engines import ensure_diarization_models, ensure_whisper
        print(ensure_whisper(s.asr[0])); print(*ensure_diarization_models(), sep="\n")
        from .config import is_native
        from .native import install, lib_status
        if is_native(s.asr[0]) and lib_status():
            install()

    elif a.cmd == "parakeet-build":
        from .native import build
        build(portable=a.portable)

    elif a.cmd == "process":
        from .pipeline import process_meeting
        src = Path(a.path).expanduser().resolve()
        if src.is_dir():
            mdir = src
        else:
            MEETINGS_DIR.mkdir(parents=True, exist_ok=True)
            started = src.stat().st_mtime
            mdir = MEETINGS_DIR / f"{datetime.fromtimestamp(started):%Y-%m-%d_%H%M%S}-import"
            mdir.mkdir(exist_ok=True)
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(src),
                            "-ac", "1", "-ar", "16000", "-c:a", "flac", str(mdir / "audio.flac")], check=True)
            (mdir / "meta.json").write_text(json.dumps({"started": started, "manual": True,
                                                        "title": a.title, "apps": [], "source": str(src)}))
        if a.no_summary:
            s.summarize = False
        print(process_meeting(mdir, s))

    elif a.cmd == "summarize":
        from .pipeline import resummarize
        resummarize(Path(a.dir).expanduser(), s)

    elif a.cmd == "version":
        from .updates import available, current_version, fetch_latest
        print(f"taccuino {current_version()}")
        if a.check:
            try:
                latest = fetch_latest(timeout=10)
            except Exception as e:
                sys.exit(f"could not reach GitHub: {e}")
            print(f"latest release: {latest or 'none'}" + ("  →  taccuino update" if available(latest) else ""))

    elif a.cmd == "update":
        from .updates import update
        update(a.yes, a.ref)

    elif a.cmd == "send-diagnostic":
        from .diagnostics import run as diagnose
        diagnose(s, " ".join(a.note), a.yes, a.save)

    elif a.cmd == "config":
        from dataclasses import asdict
        if not a.key:
            print(json.dumps(asdict(s), indent=2, ensure_ascii=False)); return
        cur = getattr(s, a.key)
        val = a.value or ""
        if isinstance(cur, bool):
            val = val.lower() in ("1", "true", "yes", "si", "sì", "on")
        elif isinstance(cur, (int, float)) and not isinstance(cur, bool):
            val = type(cur)(val)
        elif isinstance(cur, (list, dict)):
            val = json.loads(val)
        elif val.lower() in ("none", "auto", ""):
            val = None
        setattr(s, a.key, val)
        save_settings(s)
        if _state():
            CONTROL_PATH.write_text("reload")
        print(f"{a.key} = {val!r}")


if __name__ == "__main__":
    main()
