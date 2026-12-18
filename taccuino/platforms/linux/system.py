"""Linux: file locks, paths, RAM."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path

IS_WIN = False
NO_WINDOW: dict = {}
claude_exe_name = "claude"


def harness_exe_names(name: str) -> list[str]:
    """File names under which a harness CLI ("claude", "codex", "gemini", "opencode") can be on PATH."""
    return [name]


ffmpeg_hint = ""
native_lib_name = "libtaccuino-asr.so"  # Parakeet library (downloaded or built)
build_hint = "sudo apt install git cmake g++"
native_platform = "linux-x64"  # name of the prebuilt native library in the GitHub releases


def cpu_simd() -> str:
    """"avx512", "avx2" or "" (not x86-64 or too old): which prebuilt native library this CPU can run."""
    import platform
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return ""
    try:
        flags = next(set(line.split(":", 1)[1].split()) for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("flags"))
    except (OSError, StopIteration):
        return ""
    if {"avx512f", "avx512bw", "avx512vl", "avx512dq"} <= flags:
        return "avx512"
    return "avx2" if {"avx2", "fma", "f16c"} <= flags else ""


def system_language() -> str:
    """Two-letter language of the user's locale ("it", "en"…), "" if unknown."""
    for var in ("LC_ALL", "LC_MESSAGES", "LANG"):
        code = os.environ.get(var, "")[:2].lower()
        if code.isalpha() and len(code) == 2:
            return code
    return ""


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


def process_memory_mb(pid: int) -> float | None:
    """Memory in MB used by ``pid`` (PSS from ``/proc/<pid>/smaps_rollup``), or ``None``."""
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                return int(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        pass
    return None


def set_priority(role: str) -> None:
    """role "capture" (daemon): unchanged (raising priority needs privileges; the systemd unit sets Nice=5);
    role "background" (live worker, processing, vocabulary): 5 steps nicer than the daemon."""
    if role == "background":
        try:
            os.nice(5)
        except OSError:
            pass


def notify(title: str, body: str) -> bool:
    """Silent desktop notification (wake words) with `notify-send`; False if it is not installed."""
    import shutil
    import subprocess
    exe = shutil.which("notify-send")
    if not exe:
        return False
    r = subprocess.run([exe, "-a", "Taccuino", "-u", "critical", "-h", "boolean:suppress-sound:true", title, body],
                       capture_output=True, timeout=10)
    return r.returncode == 0
