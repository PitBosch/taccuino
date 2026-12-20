"""The two platform folders expose the same interface; microphone detection works on both."""
import os
import sys
import types
import unittest
from unittest import mock

sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))  # missing on Windows: only needed to import the Linux module

from taccuino.platforms import linux, windows  # noqa: E402
from taccuino.platforms.linux.detect import users_from_objects  # noqa: E402
from taccuino.platforms.windows import detect as wdetect  # noqa: E402
from taccuino.platforms.windows.detect import _app_name, users_from_entries  # noqa: E402

INTERFACE = {"IS_WIN", "NO_WINDOW", "try_lock", "command", "data_dir", "documents_roots", "claude_exe_name", "harness_exe_names",
             "total_ram_gb", "set_priority", "native_platform", "cpu_simd", "system_language", "Recorder", "list_audio_devices", "mic_users", "install_service", "uninstall_service",
             "ffmpeg_hint", "native_lib_name", "build_hint", "tray_supported", "run_tray"}


class Interface(unittest.TestCase):
    def test_same_interface(self):
        for mod in (linux, windows):
            self.assertEqual(INTERFACE - set(dir(mod)), set(), mod.__name__)

    def test_command_cmd_only_on_windows(self):
        self.assertEqual(windows.command("claude.cmd", "-p"), ["cmd.exe", "/c", "claude.cmd", "-p"])
        self.assertEqual(linux.command("claude.cmd", "-p"), ["claude.cmd", "-p"])


class BundledFfmpeg(unittest.TestCase):
    def test_added_to_path_only_when_ffmpeg_is_missing(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest import mock
        from taccuino.platforms.windows import system
        with tempfile.TemporaryDirectory() as d:
            ff = Path(d) / "taccuino" / "ffmpeg"
            ff.mkdir(parents=True)
            with mock.patch.dict(os.environ, {"LOCALAPPDATA": d, "PATH": "/nowhere"}):
                self.assertFalse(system.use_bundled_ffmpeg())  # no ffmpeg.exe there yet
                (ff / "ffmpeg.exe").write_text("")
                with mock.patch.object(system.shutil, "which", return_value="C:/sys/ffmpeg.exe"):
                    self.assertFalse(system.use_bundled_ffmpeg())  # the system one wins
                with mock.patch.object(system.shutil, "which", return_value=None):
                    self.assertTrue(system.use_bundled_ffmpeg())
                    self.assertTrue(os.environ["PATH"].startswith(str(ff)))


class WindowsDetect(unittest.TestCase):
    def test_only_apps_in_use_and_not_ignored(self):
        entries = [("MSTeams_8wekyb3d8bbwe", False, 5, 0),                                # in use
                   ("C:#Program Files#Google#Chrome#Application#chrome.exe", True, 5, 9),  # finished
                   ("C:#tools#obs.exe", True, 5, 0)]                                      # in use but ignored
        users = users_from_entries(entries, ["obs"], own_exes=set())
        self.assertEqual([u.app for u in users], ["MSTeams"])

    def test_app_name(self):
        self.assertEqual(_app_name("MSTeams_8wekyb3d8bbwe", False), ("MSTeams", "MSTeams"))
        self.assertEqual(_app_name("C:#x#chrome.exe", True), ("chrome", "chrome.exe"))

    def test_our_python_does_not_count(self):
        entries = [("C:#py#pythonw.exe", True, 5, 0)]
        self.assertEqual(users_from_entries(entries, [], own_exes={"c:\\py\\pythonw.exe"}), [])

    def test_teams_in_call_with_silent_registry(self):
        # real case: new Teams in a call on a managed Windows 11 machine, the privacy registry shows nobody;
        # the WASAPI capture sessions show the Teams process (and our own capture, which must not count)
        teams = 4242
        paths = {teams: "C:\\Program Files\\WindowsApps\\MSTeams_x64\\ms-teams.exe", os.getpid(): sys.executable}
        with mock.patch.object(wdetect, "_win_entries", return_value=[]), \
             mock.patch.object(wdetect, "_capture_pids", return_value={teams, os.getpid()}), \
             mock.patch.object(wdetect, "_exe_path", side_effect=paths.get):
            users = wdetect.mic_users([])
        self.assertEqual([(u.app, u.pid) for u in users], [("ms-teams", teams)])

    def test_sources_merge_and_fail_independently(self):
        with mock.patch.object(wdetect, "_win_entries", return_value=[("C:#x#zoom.exe", True, 5, 0)]), \
             mock.patch.object(wdetect, "_capture_pids", return_value={7, 8, 9}), \
             mock.patch.object(wdetect, "_exe_path", side_effect={7: "C:\\x\\Zoom.exe", 8: None,
                                                                  9: "C:\\tools\\obs64.exe"}.get):
            users = wdetect.mic_users(["obs64"], {9})
        self.assertEqual([u.app for u in users], ["zoom", "pid 8"])  # Zoom listed once, pid 9 ignored
        with mock.patch.object(wdetect, "_win_entries", side_effect=OSError), \
             mock.patch.object(wdetect, "_capture_pids", return_value={7}), \
             mock.patch.object(wdetect, "_exe_path", return_value="C:\\x\\Zoom.exe"):
            self.assertEqual([u.app for u in wdetect.mic_users([])], ["Zoom"])
        with mock.patch.object(wdetect, "_win_entries", return_value=[("MSTeams_8wekyb3d8bbwe", False, 5, 0)]), \
             mock.patch.object(wdetect, "_capture_pids", side_effect=OSError):
            self.assertEqual([u.app for u in wdetect.mic_users([])], ["MSTeams"])



class WindowsProbeGuard(unittest.TestCase):
    """The WASAPI probe runs on its own thread: a hung audio service must not stop the daemon loop."""

    def test_hung_probe_times_out_then_recovers(self):
        import threading
        release, calls = threading.Event(), []

        def fn():
            calls.append(1)
            if len(calls) == 1:
                release.wait(5)  # the audio service hangs on the first call
            return {len(calls)}

        probe = wdetect.Background(fn, timeout=0.05)
        self.assertIsNone(probe())          # timed out: the loop goes on
        self.assertIsNone(probe())          # still stuck: no new thread, no wait
        self.assertEqual(len(calls), 1)
        release.set()
        for _ in range(100):                # the stuck call finishes on its own
            if probe._last.done.wait(0.05):
                break
        self.assertEqual(probe(), {2})      # works again

    def test_init_once_and_errors_reach_the_caller(self):
        inits = []
        probe = wdetect.Background(lambda: {1}, init=lambda: inits.append(1), timeout=1)
        self.assertEqual([probe(), probe(), probe()], [{1}, {1}, {1}])
        self.assertEqual(inits, [1])       # COM initialised once for the thread's life
        failing = wdetect.Background(lambda: {1}, init=lambda: (_ for _ in ()).throw(OSError("no COM")), timeout=1)
        with self.assertRaises(OSError):
            failing()

    def test_failed_init_does_not_grow_a_traceback(self):
        # the daemon polls every 2 s for days: re-raising the one init exception would chain a traceback (and the
        # frames it holds) onto it at every poll
        failing = wdetect.Background(lambda: {1}, init=lambda: (_ for _ in ()).throw(OSError("no COM")), timeout=1)
        depths = []
        for _ in range(20):
            try:
                failing()
            except OSError as e:
                tb, n = e.__traceback__, 0
                while tb:
                    tb, n = tb.tb_next, n + 1
                depths.append(n)
        self.assertEqual(len(set(depths)), 1, depths)

    @unittest.skipUnless(sys.platform == "win32", "real WASAPI calls: Windows only")
    def test_real_wasapi_probe_runs(self):
        # exercises the ctypes COM code for real (vtable slots, signatures): a wrong slot shows up as an access
        # violation. CI runners have no audio device, so this only proves the calls are well formed.
        import threading
        out = {}

        def run():
            try:
                wdetect._com_init()
                out["pids"] = wdetect._wasapi_capture_pids()
            except OSError as e:
                out["error"] = e
        t = threading.Thread(target=run)
        t.start()
        t.join(10)
        err = out.get("error")
        if err is not None and "access violation" not in str(err).lower():
            self.skipTest(f"audio service not usable here: {err}")
        self.assertIsNone(err)
        self.assertIsInstance(out["pids"], set)
        self.assertNotIn(0, out["pids"])

    def test_probe_timeout_falls_back_to_registry(self):
        with mock.patch.object(wdetect, "_win_entries", return_value=[("MSTeams_8wekyb3d8bbwe", False, 5, 0)]), \
             mock.patch.object(wdetect, "_capture_pids", return_value=None):
            self.assertEqual([u.app for u in wdetect.mic_users([])], ["MSTeams"])


class Tray(unittest.TestCase):
    def test_support_flags_and_linux_message(self):
        self.assertFalse(linux.tray_supported)
        self.assertTrue(windows.tray_supported)
        with self.assertRaises(SystemExit) as e:
            linux.run_tray(None)
        self.assertIn("only available on Windows", str(e.exception))

    def test_win32_structs_and_icon(self):
        import ctypes
        from taccuino.platforms.windows import tray
        if ctypes.sizeof(ctypes.c_void_p) == 8 and ctypes.sizeof(ctypes.c_wchar) == 2 and ctypes.sizeof(ctypes.c_long) == 4:  # SDK sizes (64-bit Windows only)
            self.assertEqual(ctypes.sizeof(tray.NOTIFYICONDATAW), 976)
            self.assertEqual(ctypes.sizeof(tray.ICONINFO), 32)
            self.assertEqual(ctypes.sizeof(tray.WNDCLASSW), 72)
            self.assertEqual(ctypes.sizeof(tray.BITMAPINFOHEADER), 40)
        px = tray.icon_pixels(tray.COLORS["recording"], 8)
        self.assertEqual(len(px), 8 * 8 * 4)
        self.assertEqual(px[0:4], bytes(4))                                # corner transparent
        centre = px[(4 * 8 + 4) * 4:(4 * 8 + 4) * 4 + 4]
        self.assertEqual((centre[2], centre[3]), (220, 255))              # red, opaque


def node(i, **props):
    return {"id": i, "info": {"props": {"media.class": "Stream/Input/Audio", **props}}}


class LinuxDetect(unittest.TestCase):
    def test_input_streams(self):
        objs = [node(1, **{"application.name": "Zoom", "application.process.binary": "zoom",
                           "application.process.id": "42"}),
                node(2, **{"application.name": "Monitor", "stream.capture.sink": "true"}),   # system audio
                node(3, **{"application.name": "taccuino"}),                                   # us
                node(4, **{"application.name": "obs", "application.process.binary": "obs"}),   # ignored
                {"id": 5, "info": {"props": {"media.class": "Audio/Sink"}}}]                   # not an input
        users = users_from_objects(objs, ["obs"])
        self.assertEqual([(u.app, u.pid) for u in users], [("Zoom", 42)])


if __name__ == "__main__":
    unittest.main()


class NoAudioDevices(unittest.TestCase):
    def test_windows_listing_survives_a_machine_without_audio(self):
        # real case (CI windows-latest, also VMs): soundcard raised "Error 0x80070490" and taccuino doctor crashed
        import types
        from unittest import mock
        from taccuino.platforms.windows import audio
        broken = types.SimpleNamespace(default_microphone=mock.Mock(side_effect=RuntimeError("Error 0x80070490")))
        with mock.patch.dict(sys.modules, {"soundcard": broken}):
            self.assertIn("none found", audio.list_devices())
