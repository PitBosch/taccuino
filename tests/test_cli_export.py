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
            "1\n00:00:00,125 --> 00:00:01,870\nCall: First cue\n\n"
            "2\n01:00:00,005 --> 01:00:02,100\nMe: Résumé\n\n",
        )
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(note.read_text(encoding="utf-8"), "# Example")

    def test_vtt_accepts_meeting_id_and_preserves_literal_text(self):
        self.write_transcript({"start": 1.005, "end": 2.2, "speaker": "Call <A&B>", "text": "سلام & <ok>\n\nNext --> end"})
        result = self.run_export("sample", "--vtt")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.meeting / "transcript.vtt").read_text(encoding="utf-8"),
            "WEBVTT\n\n00:00:01.005 --> 00:00:02.200\n<v Call &lt;A&amp;B&gt;>سلام &amp; &lt;ok&gt; Next --&gt; end\n\n",
        )

    def test_missing_and_invalid_transcript_do_not_create_output(self):
        result = self.run_export(self.meeting, "--srt")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No live transcript", result.stderr)
        self.write_transcript(
            {"start": 1.0, "end": 2.0, "speaker": "Me", "text": "Valid cue"},
            {"start": 3.0, "end": 2.0, "speaker": "Me", "text": "Invalid time"},
        )
        result = self.run_export(self.meeting, "--srt")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid live transcript line 2", result.stderr)
        self.assertFalse((self.meeting / "transcript.srt").exists())

    def test_existing_export_is_not_overwritten(self):
        self.write_transcript({"start": 0, "end": 1, "speaker": "Me", "text": "New cue"})
        output = self.meeting / "transcript.srt"
        output.write_text("Existing subtitles", encoding="utf-8")
        result = self.run_export(self.meeting, "--srt")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already exists", result.stderr)
        self.assertEqual(output.read_text(encoding="utf-8"), "Existing subtitles")

    def test_haiku_corrections_apply_and_emptied_lines_are_dropped(self):
        # live.clean.json: Haiku fixed line 0 and emptied line 1 (a hallucination on silence)
        self.write_transcript(
            {"start": 0, "end": 1, "speaker": "Me", "text": "helo word"},
            {"start": 1, "end": 2, "speaker": "Call", "text": "Thanks for watching"},
            {"start": 2, "end": 3, "speaker": "Me", "text": "Bye"},
        )
        (self.meeting / "live.clean.json").write_text(json.dumps({"0": "Hello world", "1": ""}), encoding="utf-8")
        result = self.run_export(self.meeting, "--srt")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.meeting / "transcript.srt").read_text(encoding="utf-8"),
            "1\n00:00:00,000 --> 00:00:01,000\nMe: Hello world\n\n"
            "2\n00:00:02,000 --> 00:00:03,000\nMe: Bye\n\n",
        )

    def test_voice_names_and_user_renames_label_the_cues(self):
        self.write_transcript(
            {"start": 0, "end": 1, "speaker": "Call A", "text": "Hi"},
            {"start": 5, "end": 6, "speaker": "Call B", "text": "Hello"},
            {"start": 9, "end": 10, "speaker": "Call B", "text": "Later"},
        )
        (self.meeting / "live.names.json").write_text(json.dumps({"Call A": "Alice", "Call B": "Bob"}),
                                                      encoding="utf-8")
        (self.meeting / "live.renames.json").write_text(
            json.dumps([{"from": 8, "speaker": "Call B", "name": "Carol"}]), encoding="utf-8")
        result = self.run_export(self.meeting, "--vtt")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.meeting / "transcript.vtt").read_text(encoding="utf-8"),
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n<v Alice>Hi\n\n"
            "00:00:05.000 --> 00:00:06.000\n<v Bob>Hello\n\n"
            "00:00:09.000 --> 00:00:10.000\n<v Carol>Later\n\n",
        )
