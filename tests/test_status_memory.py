import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from taccuino import cli
from taccuino.platforms.linux import system as linux_sys


class StatusMemoryTest(unittest.TestCase):
    def test_linux_process_memory_mb_parses_pss(self):
        fake_smaps = "Rss:              102400 kB\nPss:               51200 kB\n"
        with patch.object(linux_sys, "Path") as mock_path:
            mock_path.return_value.read_text.return_value = fake_smaps
            mb = linux_sys.process_memory_mb(1234)
        self.assertAlmostEqual(mb, 50.0)

    def test_linux_process_memory_mb_returns_none_on_oserror(self):
        with patch.object(linux_sys, "Path") as mock_path:
            mock_path.return_value.read_text.side_effect = OSError("missing")
            self.assertIsNone(linux_sys.process_memory_mb(99999))

    def test_status_prints_daemon_and_worker_memory(self):
        state = {
            "pid": 111,
            "live_pid": 222,
            "recording": True,
            "since": 1000.0,
            "manual": True,
            "apps": [],
            "mic_users": [],
            "processing": None,
            "queue": 0,
            "paused": False,
            "skipping": False,
        }
        settings = SimpleNamespace(profile="cpu", asr=("whisper", "int8"), output_dir="/tmp/notes")
        buf = io.StringIO()
        with (
            patch.object(cli, "load_settings", return_value=settings),
            patch.object(cli, "_state", return_value=state),
            patch.object(cli.platforms, "process_memory_mb", side_effect=[180.4, 95.2]),
            redirect_stdout(buf),
        ):
            cli.main(["status"])
        out = buf.getvalue()
        self.assertIn("memory: daemon 180 MB, live worker 95 MB", out)


if __name__ == "__main__":
    unittest.main()
