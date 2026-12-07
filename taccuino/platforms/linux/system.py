"""Linux: file locks, paths, RAM."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path

IS_WIN = False
NO_WINDOW: dict = {}
claude_exe_name = "claude"
ffmpeg_hint = ""
native_lib_name = "libtaccuino-asr.so"  # Parakeet library built by `taccuino parakeet-build`
build_hint = "sudo apt install git cmake g++"


def try_lock(f) -> bool:
    """NON-blocking exclusive lock on a file open for writing. False if another process holds it."""
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def command(exe: str, *args: str) -> list[str]:
    return [exe, *args]


def data_dir() -> Path:
    return Path.home() / ".local/share/taccuino"


def documents_roots() -> list[Path]:
    return [Path.home()]


def total_ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1024 / 1024
    except (OSError, ValueError):
        pass
    return 0.0


def set_priority(role: str) -> None:
    """role "capture" (daemon): unchanged (raising priority needs privileges; the systemd unit sets Nice=5);
    role "background" (live worker, processing, vocabulary): 5 steps nicer than the daemon."""
    if role == "background":
        try:
            os.nice(5)
        except OSError:
            pass
