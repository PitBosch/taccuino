"""Backward compatibility after the switch to English: Italian answers from Haiku, old files and old commands."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from taccuino import console, secretary
from taccuino.config import Settings
from taccuino.live import is_me
from taccuino.summarize import choose_folder


class HaikuKeywords(unittest.TestCase):
    def folder(self, reply: str) -> tuple[str, str]:
        with tempfile.TemporaryDirectory() as d, mock.patch("taccuino.summarize.run_claude", return_value=reply):
            return choose_folder(Settings(output_dir=d), "transcript")

    def test_english_and_italian(self):
        self.assertEqual(self.folder("FOLDER: Work/Alpha\nREASON: same project"), ("Work/Alpha", "same project"))
        self.assertEqual(self.folder("CARTELLA: Lavoro/Alfa\nMOTIVO: stesso progetto"),
                         ("Lavoro/Alfa", "stesso progetto"))

    def test_no_folder_is_an_error(self):
        with self.assertRaises(RuntimeError):
            self.folder("I don't know")


class OldFiles(unittest.TestCase):
    def test_italian_jira_proposals(self):
        with tempfile.TemporaryDirectory() as d:
            m = Path(d)
            secretary.proposals_path(m).write_text(json.dumps([
                {"titolo": "Send the offer", "descrizione": "x", "scadenza": None, "stato": "proposta"},
                {"titolo": "Old", "stato": "scartata"}]))
            props = secretary.load_proposals(m)
            self.assertEqual([(p["title"], p["state"]) for p in props],
                             [("Send the offer", secretary.PROPOSED), ("Old", secretary.DROPPED)])
            self.assertEqual(secretary.jira_command(Settings(), m, ""),
                             ["1. [proposed] Send the offer", "2. [dropped] Old"])

    def test_user_label(self):
        self.assertTrue(is_me("Me") and is_me("Io"))
        self.assertFalse(is_me("Call A"))


class OldCommands(unittest.TestCase):
    def test_italian_names_are_known(self):
        for v in ("riassumi", "trascrizione", "nota", "stato", "aiuto", "esci"):
            self.assertIn(v, console.SLASH_ALIASES)
        self.assertIn("riassumi", console.RECAP_CMDS)
        self.assertIn("esci", console.QUIT_CMDS)


if __name__ == "__main__":
    unittest.main()
