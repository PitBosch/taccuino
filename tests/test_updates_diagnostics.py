"""Update check (release tags, cache, notices) and the diagnostic report (masking, Sentry envelope, consent)."""
import io
import json
import os
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from taccuino import diagnostics, updates
from taccuino.config import Settings


class ReleaseTags(unittest.TestCase):
    def test_newest_app_release_skips_native_drafts_and_prereleases(self):
        releases = [{"tag_name": "native-a6a94fb62a9a"}, {"tag_name": "v0.1.0"}, {"tag_name": "v0.10.0", "draft": True},
                    {"tag_name": "v0.3.0", "prerelease": True}, {"tag_name": "v0.2.1"}, {"tag_name": "v0.2.0"}]
        self.assertEqual(updates.newest_tag(releases), "v0.2.1")
        self.assertIsNone(updates.newest_tag([{"tag_name": "native-x"}]))

    def test_numeric_comparison(self):
        self.assertTrue(updates.available("v0.10.0", "0.9.0"))
        self.assertFalse(updates.available("v0.1.0", "0.1.0"))
        self.assertFalse(updates.available(None, "0.1.0"))
        self.assertFalse(updates.available("v0.2.0", "0.0.0.dev1"))  # unknown local version: stay quiet


class Notice(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = Path(self.tmp.name) / "update_check.json"
        self.p = mock.patch.object(updates, "CACHE_PATH", self.cache)
        self.p.start()
        self.addCleanup(self.p.stop)
        self.addCleanup(self.tmp.cleanup)

    def test_fresh_cache_with_newer_release(self):
        self.cache.write_text(json.dumps({"checked": time.time(), "latest": "v9.0.0"}))
        with mock.patch.object(updates, "current_version", return_value="0.1.0"), \
                mock.patch.object(updates.threading, "Thread") as th:
            n = updates.notice(Settings())
        self.assertIn("v9.0.0", n)
        th.assert_not_called()  # fresh cache: no network

    def test_stale_cache_refreshes_in_background_only(self):
        with mock.patch.object(updates.threading, "Thread") as th:
            self.assertIsNone(updates.notice(Settings()))
        th.assert_called_once()

    def test_disabled(self):
        self.cache.write_text(json.dumps({"checked": time.time(), "latest": "v9.0.0"}))
        s = Settings()
        s.check_updates = False
        self.assertIsNone(updates.notice(s))
        with mock.patch.dict(os.environ, {"TACCUINO_NO_UPDATE_CHECK": "1"}):
            self.assertIsNone(updates.notice(Settings()))

    def test_refresh_failure_stores_nothing(self):
        with mock.patch.object(updates, "fetch_latest", side_effect=OSError("offline")):
            self.assertIsNone(updates.refresh())
        self.assertFalse(self.cache.exists())


class Redact(unittest.TestCase):
    def test_masks_paths_user_emails_and_quoted_text(self):
        s = Settings()
        home = str(Path.home())
        s.output_dir = str(Path(home) / "Notes")
        text = (f'note written to {s.output_dir}/x.md\nmodel in {home}/models\n'
                f'mail a.b@example.com\nrecording started "Weekly with ACME"\n')
        with mock.patch.object(diagnostics.getpass, "getuser", return_value="jdoe"):
            out = diagnostics.redact(text + "user jdoe here, jdoes stays\n", s)
        self.assertIn("<notes>/x.md", out)
        self.assertIn("~/models", out)
        self.assertNotIn(home, out)
        self.assertIn("<email>", out)
        self.assertNotIn("ACME", out)
        self.assertIn("user <user> here, jdoes stays", out)


class Envelope(unittest.TestCase):
    REPORT = {"taccuino": "0.1.0", "python": "3.12.1", "os": "Windows-11", "machine": "AMD64", "ram_gb": 16.0,
              "profile": "parakeet", "asr_device": "CPU", "llm": "claude", "crash": "Traceback…\nValueError: bad",
              "log_tail": "x", "note": ""}

    def test_dsn_parsing(self):
        self.assertEqual(diagnostics._parse_dsn("https://abc@o1.ingest.sentry.io/42"),
                         ("https://o1.ingest.sentry.io/api/42/envelope/", "abc"))
        self.assertEqual(diagnostics._parse_dsn("https://k@host/sub/7"), ("https://host/sub/api/7/envelope/", "k"))
        with self.assertRaises(ValueError):
            diagnostics._parse_dsn("not a dsn")

    def test_envelope_items(self):
        body, event_id = diagnostics.envelope(self.REPORT, "the report\n", "https://abc@host/42")
        lines = body.split(b"\n")
        self.assertEqual(json.loads(lines[0])["event_id"], event_id)
        self.assertEqual(json.loads(lines[1]), {"type": "event"})
        ev = json.loads(lines[2])
        self.assertEqual(ev["level"], "error")
        self.assertEqual(ev["exception"]["values"][0], {"type": "ValueError", "value": "bad"})
        self.assertNotIn("log_tail", ev["extra"])
        att = json.loads(lines[3])
        self.assertEqual(att["length"], len("the report\n".encode()))
        self.assertEqual(lines[4], b"the report")


class Run(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for name, val in (("OUT_DIR", Path(self.tmp.name) / "diag"), ("CRASH_PATH", Path(self.tmp.name) / "c.json")):
            p = mock.patch.object(diagnostics, name, val)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(diagnostics, "collect", return_value=dict(Envelope.REPORT))
        p.start()
        self.addCleanup(p.stop)

    def _run(self, s, answer=None, **kw):
        tty = answer is not None
        with mock.patch("sys.stdin.isatty", return_value=tty), mock.patch("builtins.input", return_value=answer or ""), \
                mock.patch.object(diagnostics, "send", return_value="evt1") as send, \
                mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            diagnostics.run(s, **kw)
        return send, out.getvalue()

    def test_no_destination_saves_zip_and_sends_nothing(self):
        s = Settings()
        s.diagnostics_dsn = "off"
        send, out = self._run(s)
        send.assert_not_called()
        z = next((Path(self.tmp.name) / "diag").glob("*.zip"))
        with zipfile.ZipFile(z) as f:
            self.assertIn("profile: parakeet", f.read("taccuino-diagnostic.txt").decode())
        self.assertIn("Nothing was sent", out)

    def test_needs_an_explicit_yes(self):
        s = Settings()
        s.diagnostics_dsn = "https://k@host/1"
        send, out = self._run(s, answer="")  # Enter = no
        send.assert_not_called()
        self.assertIn("Not sent", out)
        send, out = self._run(s, answer="y")
        send.assert_called_once()
        self.assertIn("evt1", out)

    def test_without_a_terminal_it_does_not_send(self):
        s = Settings()
        s.diagnostics_dsn = "https://k@host/1"
        with self.assertRaises(SystemExit):
            self._run(s)

    def test_sent_crash_is_not_offered_again(self):
        s = Settings()
        s.diagnostics_dsn = "https://k@host/1"
        diagnostics.CRASH_PATH.write_text(json.dumps({"time": time.time(), "traceback": "x"}))
        self.assertIsNotNone(diagnostics.crash_notice())
        self._run(s, yes=True)
        self.assertIsNone(diagnostics.crash_notice())


class Cli(unittest.TestCase):
    def test_send_diagnostic_spellings(self):
        from taccuino import cli
        for argv in (["send", "diagnostic", "it froze"], ["send-diagnostic", "it froze"], ["diagnostic", "it froze"]):
            with mock.patch("taccuino.diagnostics.run") as run, mock.patch.object(cli, "load_settings"):
                cli.main(argv)
            self.assertEqual(run.call_args.args[1], "it froze", argv)


if __name__ == "__main__":
    unittest.main()
