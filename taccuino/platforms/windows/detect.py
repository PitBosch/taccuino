"""Windows: which apps are using the microphone. Two independent sources, merged:

1. the "microphone privacy" registry (CapabilityAccessManager), where every app currently using the microphone has
   LastUsedTimeStop = 0;
2. the WASAPI audio sessions of every active capture endpoint: a session in the Active state belongs to a process
   that is capturing right now. This covers the cases where the registry stays silent (seen with the new Teams on a
   managed Windows 11 machine)."""
from __future__ import annotations

import os
import queue
import sys
import threading

from ..base import MicUser

CONSENT_KEY = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"


def _win_entries() -> list[tuple[str, bool, int, int]]:
    """(key name, non-packaged?, LastUsedTimeStart, LastUsedTimeStop) for every app in the registry."""
    import winreg
    out = []

    def scan(path: str, nonpackaged: bool):
        try:
            root = winreg.OpenKey(winreg.HKEY_CURRENT_USER, path)
        except OSError:
            return
        with root:
            i = 0
            while True:
                try:
                    name = winreg.EnumKey(root, i)
                except OSError:
                    break
                i += 1
                if name == "NonPackaged":
                    continue
                try:
                    with winreg.OpenKey(root, name) as k:
                        start = int(winreg.QueryValueEx(k, "LastUsedTimeStart")[0])
                        stop = int(winreg.QueryValueEx(k, "LastUsedTimeStop")[0])
                except OSError:
                    continue
                out.append((name, nonpackaged, start, stop))

    scan(CONSENT_KEY, False)
    scan(CONSENT_KEY + r"\NonPackaged", True)
    return out


def _app_name(key: str, nonpackaged: bool) -> tuple[str, str]:
    """Readable name and "binary": C:#Program Files#Google#Chrome#Application#chrome.exe → (chrome, chrome.exe);
    MSTeams_8wekyb3d8bbwe → (MSTeams, MSTeams)."""
    if nonpackaged:
        exe = key.replace("#", "\\").rsplit("\\", 1)[-1]
        return exe.rsplit(".", 1)[0], exe
    pkg = key.split("_", 1)[0]
    return pkg.rsplit(".", 1)[-1], pkg


def _ignored(app: str, binary: str, ignore: set[str]) -> bool:
    return bool({app.lower(), binary.lower(), binary.lower().removesuffix(".exe")} & ignore)


def users_from_entries(entries, ignore_apps: list[str], own_exes: set[str]) -> list[MicUser]:
    ignore = {a.lower() for a in ignore_apps}
    users = []
    for key, nonpackaged, start, stop in entries:
        if not (start > 0 and stop == 0):  # in use right now
            continue
        app, binary = _app_name(key, nonpackaged)
        path = key.replace("#", "\\").lower()
        if nonpackaged and path in own_exes:
            continue
        if _ignored(app, binary, ignore):
            continue
        users.append(MicUser(0, app, binary, None))
    return users


# --- WASAPI capture sessions (ctypes COM, no extra dependencies) ---

_CLSID_MMDeviceEnumerator = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
_IID_IMMDeviceEnumerator = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"
_IID_IAudioSessionManager2 = "{77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F}"
_IID_IAudioSessionControl2 = "{BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D}"
_E_CAPTURE, _DEVICE_STATE_ACTIVE, _CLSCTX_ALL, _SESSION_ACTIVE = 1, 1, 0x17, 1
_RPC_E_CHANGED_MODE = -2147417850


def _com_init() -> None:
    """COM for the probe thread, once for its whole life (as soundcard does: multithreaded)."""
    import ctypes
    hr = ctypes.windll.ole32.CoInitializeEx(None, 0)
    if hr < 0 and hr != _RPC_E_CHANGED_MODE:  # RPC_E_CHANGED_MODE: COM is already usable on this thread
        raise OSError(f"CoInitializeEx {hr & 0xFFFFFFFF:#x}")


def _wasapi_capture_pids() -> set[int]:
    """Pids of the processes with an Active audio session on any active capture endpoint (microphone).
    Needs COM initialised on the calling thread (`_com_init`)."""
    import ctypes
    from ctypes import POINTER, byref, c_int, c_long, c_uint, c_ulong, c_void_p, WINFUNCTYPE

    class GUID(ctypes.Structure):
        _fields_ = [("d1", c_ulong), ("d2", ctypes.c_ushort), ("d3", ctypes.c_ushort), ("d4", ctypes.c_ubyte * 8)]

    ole32 = ctypes.windll.ole32

    def guid(s: str) -> GUID:
        g = GUID()
        hr = ole32.CLSIDFromString(ctypes.c_wchar_p(s), byref(g))
        if hr < 0:
            raise OSError(f"CLSIDFromString {hr:#x}")
        return g

    def call(obj, index: int, *args, argtypes=()):
        vtbl = ctypes.cast(obj, POINTER(POINTER(c_void_p)))[0]
        fn = WINFUNCTYPE(c_long, c_void_p, *argtypes)(vtbl[index])
        hr = fn(obj, *args)
        if hr < 0:
            raise OSError(f"COM call {index}: {hr & 0xFFFFFFFF:#x}")
        return hr

    def release(obj):
        if obj:
            vtbl = ctypes.cast(obj, POINTER(POINTER(c_void_p)))[0]
            WINFUNCTYPE(c_ulong, c_void_p)(vtbl[2])(obj)

    pids: set[int] = set()
    enum = coll = None
    try:
        enum = c_void_p()
        hr = ole32.CoCreateInstance(byref(guid(_CLSID_MMDeviceEnumerator)), None, _CLSCTX_ALL,
                                    byref(guid(_IID_IMMDeviceEnumerator)), byref(enum))
        if hr < 0:
            raise OSError(f"CoCreateInstance {hr & 0xFFFFFFFF:#x}")
        coll = c_void_p()
        # IMMDeviceEnumerator::EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE, &collection)
        call(enum, 3, _E_CAPTURE, _DEVICE_STATE_ACTIVE, byref(coll), argtypes=(c_int, c_ulong, POINTER(c_void_p)))
        n = c_uint()
        call(coll, 3, byref(n), argtypes=(POINTER(c_uint),))  # IMMDeviceCollection::GetCount
        iid_mgr2, iid_ctl2 = guid(_IID_IAudioSessionManager2), guid(_IID_IAudioSessionControl2)
        for i in range(n.value):
            dev = mgr = sessions = None
            try:
                dev = c_void_p()
                call(coll, 4, i, byref(dev), argtypes=(c_uint, POINTER(c_void_p)))  # Item
                mgr = c_void_p()
                # IMMDevice::Activate(IID_IAudioSessionManager2, CLSCTX_ALL, NULL, &mgr)
                call(dev, 3, byref(iid_mgr2), _CLSCTX_ALL, None, byref(mgr),
                     argtypes=(POINTER(GUID), c_ulong, c_void_p, POINTER(c_void_p)))
                sessions = c_void_p()
                call(mgr, 5, byref(sessions), argtypes=(POINTER(c_void_p),))  # GetSessionEnumerator
                count = c_int()
                call(sessions, 3, byref(count), argtypes=(POINTER(c_int),))  # IAudioSessionEnumerator::GetCount
                for j in range(count.value):
                    ctl = ctl2 = None
                    try:
                        ctl = c_void_p()
                        call(sessions, 4, j, byref(ctl), argtypes=(c_int, POINTER(c_void_p)))  # GetSession
                        state = c_int()
                        call(ctl, 3, byref(state), argtypes=(POINTER(c_int),))  # IAudioSessionControl::GetState
                        if state.value != _SESSION_ACTIVE:
                            continue
                        ctl2 = c_void_p()
                        call(ctl, 0, byref(iid_ctl2), byref(ctl2), argtypes=(POINTER(GUID), POINTER(c_void_p)))
                        pid = c_ulong()
                        call(ctl2, 14, byref(pid), argtypes=(POINTER(c_ulong),))  # GetProcessId
                        if pid.value:
                            pids.add(pid.value)
                    except OSError:
                        continue
                    finally:
                        release(ctl2)
                        release(ctl)
            except OSError:
                continue
            finally:
                release(sessions)
                release(mgr)
                release(dev)
    finally:
        release(coll)
        release(enum)
    return pids


class _Job:
    def __init__(self):
        self.done = threading.Event()
        self.result = None
        self.error: BaseException | None = None


class Background:
    """Runs `fn` on one long-lived daemon thread, where `init` runs once (COM). A call waits at most `timeout`
    seconds: if the audio service hangs, the daemon loop goes on with None, and while that call is still stuck
    the following ones return None at once (no pile of blocked threads). When it unblocks, the probe works again."""

    def __init__(self, fn, init=None, timeout: float = 1.0):
        self.fn, self.init, self.timeout = fn, init, timeout
        self._jobs: queue.Queue[_Job] = queue.Queue()
        self._lock = threading.Lock()
        self._last: _Job | None = None
        self._thread: threading.Thread | None = None

    def _run(self):
        init_error = None
        if self.init:
            try:
                self.init()
            except BaseException as e:  # noqa: BLE001
                init_error = e
        while True:
            job = self._jobs.get()
            try:
                if init_error is not None:
                    job.error = init_error  # not raised here: see __call__
                else:
                    job.result = self.fn()
            except BaseException as e:  # noqa: BLE001
                job.error = e
            finally:
                job.done.set()

    def __call__(self):
        with self._lock:
            if self._last is not None and not self._last.done.is_set():
                return None  # the previous call is still stuck
            job = self._last = _Job()
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="taccuino-mic-probe", daemon=True)
                self._thread.start()
            self._jobs.put(job)
        if not job.done.wait(self.timeout):
            return None
        if job.error is not None:
            # a failed init hands the same exception to every call: raising it as is would chain one more
            # traceback (holding this frame) onto it at every daemon poll, forever
            raise job.error.with_traceback(None)
        return job.result


_probe = Background(lambda: _wasapi_capture_pids(), init=lambda: _com_init())


def _capture_pids() -> set[int] | None:
    """Pids capturing from a microphone, None when the audio service did not answer within the timeout."""
    return _probe()


def _exe_path(pid: int) -> str | None:
    """Full path of the process' executable (None when Windows does not let us open it)."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = wintypes.HANDLE
    h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        buf = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buf))
        if k32.QueryFullProcessImageNameW(wintypes.HANDLE(h), 0, buf, ctypes.byref(size)):
            return buf.value
        return None
    finally:
        k32.CloseHandle(wintypes.HANDLE(h))


def users_from_sessions(sessions: list[tuple[int, str | None]], ignore_apps: list[str], ignore_pids: set[int],
                        own_exes: set[str]) -> list[MicUser]:
    """MicUser for every (pid, exe path) with an active capture session, minus Taccuino itself and ignored apps."""
    ignore = {a.lower() for a in ignore_apps}
    users = []
    for pid, path in sorted(sessions):
        if pid in ignore_pids:
            continue
        if path and os.path.normcase(path).lower() in own_exes:
            continue
        binary = path.replace("/", "\\").rsplit("\\", 1)[-1] if path else f"pid {pid}"
        app = binary.rsplit(".", 1)[0] if path else binary
        if _ignored(app, binary, ignore):
            continue
        users.append(MicUser(0, app, binary, pid))
    return users


def merge_users(registry: list[MicUser], sessions: list[MicUser]) -> list[MicUser]:
    """Registry users first; a session user is added only if no user with the same name is already listed."""
    seen = {n.lower() for u in registry for n in (u.app, u.binary.removesuffix(".exe"))}
    out = list(registry)
    for u in sessions:
        names = {u.app.lower(), u.binary.lower().removesuffix(".exe")}
        if names & seen:
            continue
        seen |= names
        out.append(u)
    return out


def mic_users(ignore_apps: list[str], ignore_pids: set[int] = frozenset()) -> list[MicUser]:
    # the capture is done by this same python (soundcard): not a meeting
    own = {os.path.normcase(os.path.abspath(p)).lower() for p in (sys.executable, getattr(sys, "_base_executable", ""))
           if p}
    own |= {o.replace("python.exe", "pythonw.exe") for o in own} | {o.replace("pythonw.exe", "python.exe") for o in own}
    try:
        registry = users_from_entries(_win_entries(), ignore_apps, own)
    except Exception:  # noqa: BLE001
        registry = []
    try:
        pids = _capture_pids() or set()
        sessions = users_from_sessions([(p, _exe_path(p)) for p in pids], ignore_apps,
                                       set(ignore_pids) | {os.getpid()}, own)
    except Exception:  # noqa: BLE001
        sessions = []
    return merge_users(registry, sessions)
