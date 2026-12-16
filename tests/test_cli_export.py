"""Subtitle export through the public CLI; no real media or transcript data."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class SubtitleExport(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.meeting = self.root / "meetings" / "sample"
        self.meeting.mkdir(parents=True)
        self.source = self.meeting / "live.jsonl"

    def write_transcript(self, *rows):
        self.source.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )

    def run_export(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-m", "taccuino.cli", "export", *map(str, args)],
            cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ, TACCUINO_HOME=str(self.root), PYTHONUTF8="1"),
            capture_output=True, text=True, encoding="utf-8", timeout=10,
        )

    def test_srt_is_written_next_to_note_with_sorted_timestamps(self):
        note = self.root / "Example note.md"
        note.write_text("# Example", encoding="utf-8")
        (self.meeting / "meta.json").write_text(json.dumps({"output": str(note)}), encoding="utf-8")
        self.write_transcript(
            {"start": 3600.005, "end": 3602.1, "speaker": "Me", "text": "Résumé"},
            {"start": 0.125, "end": 1.87, "speaker": "Call", "text": "First cue"},
        )
        original = self.source.read_bytes()
        result = self.run_export(self.meeting, "--srt")
        self.assertEqual(result.returncode, 0, result.stderr)
        output = note.with_suffix(".srt")
        self.assertEqual(result.stdout.strip(), str(output))
        self.assertEqual(
            output.read_text(encoding="utf-8"),
            "1\n00:00:00,125 --> 00:00:01,870\nFirst cue\n\n"
            "2\n01:00:00,005 --> 01:00:02,100\nRésumé\n\n",
        )
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(note.read_text(encoding="utf-8"), "# Example")

    def test_vtt_accepts_meeting_id_and_preserves_literal_text(self):
        self.write_transcript({"start": 1.005, "end": 2.2, "text": "سلام & <ok>\n\nNext --> end"})
        result = self.run_export("sample", "--vtt")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.meeting / "transcript.vtt").read_text(encoding="utf-8"),
            "WEBVTT\n\n00:00:01.005 --> 00:00:02.200\nسلام &amp; &lt;ok&gt; Next --&gt; end\n\n",
        )

    def test_missing_and_invalid_transcript_do_not_create_output(self):
        result = self.run_export(self.meeting, "--srt")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No live transcript", result.stderr)
        self.write_transcript(
            {"start": 1.0, "end": 2.0, "text": "Valid cue"},
            {"start": 3.0, "end": 2.0, "text": "Invalid time"},
        )
        result = self.run_export(self.meeting, "--srt")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid live transcript line 2", result.stderr)
        self.assertFalse((self.meeting / "transcript.srt").exists())

    def test_existing_export_is_not_overwritten(self):
        self.write_transcript({"start": 0, "end": 1, "text": "New cue"})
        output = self.meeting / "transcript.srt"
        output.write_text("Existing subtitles", encoding="utf-8")
        result = self.run_export(self.meeting, "--srt")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already exists", result.stderr)
        self.assertEqual(output.read_text(encoding="utf-8"), "Existing subtitles")
