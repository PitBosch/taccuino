"""Windows: file locks, paths, RAM."""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

IS_WIN = True
# The daemon runs under pythonw (no console): without this flag every ffmpeg/claude call would briefly
# open a black window.
NO_WINDOW: dict = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
claude_exe_name = "claude.exe"


def harness_exe_names(name: str) -> list[str]:
    """npm installs the harnesses as .cmd shims, others as .exe."""
    return [f"{name}.exe", f"{name}.cmd", f"{name}.bat"]


ffmpeg_hint = "winget install Gyan.FFmpeg, or re-run the Taccuino installer (it downloads a portable ffmpeg)"
native_lib_name = "taccuino-asr.dll"  # Parakeet library (downloaded or built)
build_hint = ("winget install Git.Git Kitware.CMake Microsoft.VisualStudio.2022.BuildTools "
              "(with the \"Desktop development with C++\" workload)")
native_platform = "windows-x64"  # name of the prebuilt native library in the GitHub releases


def bundled_ffmpeg_dir() -> Path:
    """Where install.ps1 puts a portable ffmpeg when the system has none (ffmpeg.exe and ffprobe.exe directly inside)."""
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "taccuino" / "ffmpeg"


def use_bundled_ffmpeg() -> bool:
    """If ffmpeg is not in PATH but the installer's copy exists, add it to PATH of THIS process (and so of the
    ffmpeg/ffprobe children). The system and user PATH are never edited. True if the bundled copy is now used."""
    d = bundled_ffmpeg_dir()
    if shutil.which("ffmpeg") or not (d / "ffmpeg.exe").is_file():
        return False
    os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
    return True


use_bundled_ffmpeg()


def cpu_simd() -> str:
    """"avx512", "avx2" or "" (not x86-64 or too old): which prebuilt native library this CPU can run."""
    import platform
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return ""
    present = ctypes.windll.kernel32.IsProcessorFeaturePresent
    if present(41):  # PF_AVX512F_INSTRUCTIONS_AVAILABLE
        return "avx512"
    return "avx2" if present(40) else ""  # PF_AVX2_INSTRUCTIONS_AVAILABLE


def system_language() -> str:
    """Two-letter language of the user's locale ("it", "en"…), "" if unknown."""
    buf = ctypes.create_unicode_buffer(85)
    if not ctypes.windll.kernel32.GetUserDefaultLocaleName(buf, 85):
        return ""
    code = buf.value[:2].lower()
    return code if code.isalpha() and len(code) == 2 else ""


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


def process_memory_mb(pid: int) -> float | None:
    """Memory in MB used by ``pid`` (private bytes), or ``None``."""
    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    handle = k32.OpenProcess(0x1000 | 0x0010, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ
    if not handle:
        return None
    try:
        pmc = PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.PrivateUsage / (1024 * 1024)
    except OSError:
        pass
    finally:
        k32.CloseHandle(handle)
    return None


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


def notify(title: str, body: str) -> bool:
    """Wake-word notification: on Windows the tray process shows it as a silent balloon (it reads `wake.json`,
    written by the caller), because a balloon needs the tray's own icon. Nothing to do here."""
    return False
