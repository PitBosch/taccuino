"""Console behaviour that does not need a terminal."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from taccuino.console import Console


class FakeLive:
    def __init__(self, worker_alive: bool):
        self.asr, self.worker_alive, self.updated = None, worker_alive, False

    def driver_alive(self):
        return self.worker_alive

    def update(self, final=False):
        self.updated = True

    def clean_lines(self):
        return []


def console(mdir: Path, live: FakeLive) -> tuple[Console, list[str]]:
    c = Console.__new__(Console)  # no load_settings(): never read the real config
    c.lock, c.live = threading.Lock(), None
    shown: list[str] = []
    c.info = shown.append
    c.meeting = lambda: (mdir, {"recording": True, "meeting_dir": str(mdir)})
    c._lt = lambda _mdir: live
    return c, shown


class LoadingMessage(unittest.TestCase):
    def test_no_loading_message_while_the_live_worker_transcribes(self):
        # real case (seen while recording the demo): a question or a recap during a call printed
        # "loading the transcription model …" although the live worker does the transcription
        with tempfile.TemporaryDirectory() as d:
            c, shown = console(Path(d), FakeLive(worker_alive=True))
            c.lines()
        self.assertFalse([m for m in shown if "loading" in m])

    def test_loading_message_when_the_console_transcribes_itself(self):
        with tempfile.TemporaryDirectory() as d:
            c, shown = console(Path(d), FakeLive(worker_alive=False))
            c.lines()
        self.assertTrue([m for m in shown if "loading" in m])


if __name__ == "__main__":
    unittest.main()
