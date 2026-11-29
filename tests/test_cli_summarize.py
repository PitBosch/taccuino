"""Daemon state read tolerantly; archive folders proposed to Haiku."""
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from taccuino import cli
from taccuino.summarize import existing_folders


class State(unittest.TestCase):
    def test_incomplete_then_complete_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "state.json"
            p.write_text('{"pid": 1, "upd')  # the daemon is rewriting it
            good = json.dumps({"pid": 1, "updated": time.time()})
            calls = []

            def sleep(t):
                calls.append(t)
                p.write_text(good)  # at the first wait the file is complete

            with mock.patch.object(cli, "STATE_PATH", p), mock.patch.object(cli.time, "sleep", sleep):
                self.assertEqual(cli._state()["pid"], 1)
            self.assertEqual(len(calls), 1)

    def test_missing_or_stale(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "state.json"
            with mock.patch.object(cli, "STATE_PATH", p):
                self.assertIsNone(cli._state())
                p.write_text(json.dumps({"updated": time.time() - 60}))
                self.assertIsNone(cli._state())


class Folders(unittest.TestCase):
    def test_hidden_and_excluded_with_subtree(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for sub in ("Clients/Alpha", ".obsidian/x", "TaskNotes/y", "Personal"):
                (root / sub).mkdir(parents=True)
            self.assertEqual(existing_folders(root, ["tasknotes"]), ["Clients", "Personal", "Clients/Alpha"])


if __name__ == "__main__":
    unittest.main()
