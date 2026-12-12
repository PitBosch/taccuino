"""The two platform folders expose the same interface; microphone detection works on both."""
import sys
import types
import unittest

sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))  # missing on Windows: only needed to import the Linux module

from taccuino.platforms import linux, windows  # noqa: E402
from taccuino.platforms.linux.detect import users_from_objects  # noqa: E402
from taccuino.platforms.windows.detect import _app_name, users_from_entries  # noqa: E402

INTERFACE = {"IS_WIN", "NO_WINDOW", "try_lock", "command", "data_dir", "documents_roots", "claude_exe_name", "harness_exe_names",
             "total_ram_gb", "set_priority", "native_platform", "cpu_simd", "system_language", "Recorder", "list_audio_devices", "mic_users", "install_service", "uninstall_service",
             "ffmpeg_hint", "native_lib_name", "build_hint"}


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
