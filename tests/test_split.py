"""Splitting a recording with several meetings: cutting the files and reading Haiku's reply."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from taccuino import split
from taccuino.config import Settings
from taccuino.pipeline import Line


def meeting(d: Path) -> Path:
    m = d / "2026-01-01_100000"
    m.mkdir(parents=True)
    rows = [{"start": float(i * 10), "end": float(i * 10 + 8), "speaker": "Call", "text": f"line {i}"} for i in range(10)]
    (m / "live.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (m / "live.clean.json").write_text(json.dumps({str(i): f"corrected {i}" for i in range(10)}), encoding="utf-8")
    (m / "live_notes.md").write_text("notes")
    (m / "meta.json").write_text(json.dumps({"started": 1_700_000_000.0, "manual": False, "title": "T",
                                             "apps": ["Teams"], "folder": "A", "output": "x.md"}))
    return m


class SplitMeeting(unittest.TestCase):
    def test_cut_lines_corrections_and_meta(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(split, "MEETINGS_DIR", Path(d)):
            m = meeting(Path(d))
            new = split.split_meeting(m, 50.0, "call change")
            a = [json.loads(x) for x in (m / "live.jsonl").read_text().splitlines()]
            b = [json.loads(x) for x in (new / "live.jsonl").read_text().splitlines()]
            self.assertEqual((len(a), len(b)), (5, 5))
            self.assertEqual((b[0]["start"], b[0]["text"]), (0.0, "line 5"))  # times shifted from the cut
            cb = json.loads((new / "live.clean.json").read_text())
            self.assertEqual(cb["0"], "corrected 5")  # indices realigned
            self.assertEqual(len(json.loads((m / "live.clean.json").read_text())), 5)
            meta = json.loads((new / "meta.json").read_text())
            self.assertEqual((meta["started"], meta["title"], meta["split_reason"]), (1_700_000_050.0, "", "call change"))
            self.assertNotIn("folder", meta)  # the folder of the second part is chosen again
            self.assertFalse((m / "live_notes.md").exists())  # the live notes covered everything: they are regenerated

    def test_cut_outside_the_recording(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(split, "MEETINGS_DIR", Path(d)):
            m = meeting(Path(d))
            for at in (0.0, 5000.0):
                with self.assertRaises(ValueError):
                    split.split_meeting(m, at)

    def test_parse_ts(self):
        self.assertEqual(split.parse_ts("36:21"), 2181.0)
        self.assertEqual(split.parse_ts("1:02:03"), 3723.0)
        self.assertEqual(split.parse_ts("90"), 90.0)


class FindSplits(unittest.TestCase):
    lines = [Line(float(i * 30), float(i * 30 + 20), "Call", f"text {i}") for i in range(20)]

    def ask(self, answers):
        it = iter(answers)
        return mock.patch("taccuino.summarize.run_claude", side_effect=lambda *a, **k: next(it))

    def test_single_meeting(self):
        with self.ask(["NONE"]):
            self.assertEqual(split.find_splits(Settings(), self.lines), [])

    def test_exact_line_from_the_second_pass(self):
        # block 4 (240 s): window from 180 s to 360 s → lines 6..11; line 2 of the window is the one at 240 s
        with self.ask(["START: 4 | greetings and new topic", "LINE: 2"]):
            cuts = split.find_splits(Settings(), self.lines)
        self.assertEqual(cuts, [(240.0, "greetings and new topic")])

    def test_unreadable_reply_falls_back_to_the_block(self):
        with self.ask(["START: 4 | reason", "dunno"]):
            self.assertEqual(split.find_splits(Settings(), self.lines)[0][0], 240.0)

    def test_italian_keywords_still_read(self):
        with self.ask(["INIZIO: 4 | saluti", "RIGA: 2"]):
            self.assertEqual(split.find_splits(Settings(), self.lines), [(240.0, "saluti")])


if __name__ == "__main__":
    unittest.main()
