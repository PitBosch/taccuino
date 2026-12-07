"""Windows: file locks, paths, RAM."""
from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

IS_WIN = True
# The daemon runs under pythonw (no console): without this flag every ffmpeg/claude call would briefly
# open a black window.
NO_WINDOW: dict = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
claude_exe_name = "claude.exe"
ffmpeg_hint = "winget install Gyan.FFmpeg"
native_lib_name = "taccuino-asr.dll"  # Parakeet library built by `taccuino parakeet-build`
build_hint = ("winget install Git.Git Kitware.CMake Microsoft.VisualStudio.2022.BuildTools "
              "(with the \"Desktop development with C++\" workload)")


def try_lock(f) -> bool:
    """NON-blocking exclusive lock on a file open for writing. False if another process holds it."""
    import msvcrt
    try:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        return True
    except OSError:
        return False


def command(exe: str, *args: str) -> list[str]:
    """A .cmd/.bat (e.g. claude.cmd installed by npm) must be launched through cmd.exe."""
    if exe.lower().endswith((".cmd", ".bat")):
        return ["cmd.exe", "/c", exe, *args]
    return [exe, *args]


def data_dir() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "taccuino"


def documents_roots() -> list[Path]:
    """Documents is often redirected to OneDrive: look there first."""
    roots = [Path.home()]
    if os.environ.get("OneDrive"):
        roots.insert(0, Path(os.environ["OneDrive"]))
    return roots


def total_ram_gb() -> float:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return st.ullTotalPhys / 1024 ** 3
    return 0.0


def set_priority(role: str) -> None:
    """role "capture": the daemon, which records; it must never be starved by the transcription, and Windows 11
    must not put it in efficiency mode (EcoQoS) because it has no window. role "background": live worker, final
    processing, vocabulary; below normal, so neither the recording nor the call app (Teams) waits for them."""
    k = ctypes.windll.kernel32
    try:
        k.SetPriorityClass(k.GetCurrentProcess(), 0x8000 if role == "capture" else 0x4000)  # ABOVE/BELOW_NORMAL
        if role == "capture":
            class THROTTLE(ctypes.Structure):
                _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong),
                            ("StateMask", ctypes.c_ulong)]
            st = THROTTLE(1, 1, 0)  # EXECUTION_SPEED controlled, not throttled
            k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st))  # ProcessPowerThrottling
    except (AttributeError, OSError):
        pass  # older Windows: keep the defaults
