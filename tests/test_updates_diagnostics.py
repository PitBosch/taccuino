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

    def test_pre_release_newer_than_latest_says_so(self):
        import io
        with mock.patch.object(updates, "fetch_latest", return_value="v0.1.0"), \
                mock.patch.object(updates, "current_version", return_value="0.2.2"), \
                mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            updates.update(yes=True)
        self.assertIn("newer than the latest release (v0.1.0)", out.getvalue())

    def test_release_candidate_is_told_about_the_final_release(self):
        self.assertTrue(updates.available("v0.2.0", "0.2.0rc1"))
        self.assertTrue(updates.available("v0.3.0", "0.2.0rc1"))
        self.assertFalse(updates.available("v0.1.0", "0.2.0rc1"))
        self.assertFalse(updates.available("v0.2.0", "0.2.0"))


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
    def test_masks_a_vault_found_automatically(self):
        # real case: vault_path empty (found by find_vault), the journal line showed the vault's folder name
        s = Settings()
        vault = Path.home() / "my-brain"
        text = (f"vault {vault}: 1200 candidate terms (0.6s), passing them to Haiku\n"
                "vault ~/my-brain: 1200 candidate terms\n")
        with mock.patch("taccuino.vocab.find_vault", return_value=vault):
            out = diagnostics.redact(text, s)
        self.assertNotIn("my-brain", out)
        self.assertIn("vault <vault>: 1200 candidate terms", out)

    def test_masks_paths_user_emails_and_quoted_text(self):
        s = Settings()
        home = str(Path.home())
        s.output_dir = str(Path(home) / "Notes")
        text = (f'note written to {s.output_dir}/x.md\nmodel in {home}/models\n'
                f'mail a.b@example.com\nrecording started "Weekly with ACME"\n')
        with mock.patch.object(diagnostics.getpass, "getuser", return_value="jdoe"):
            out = diagnostics.redact(text + "user jdoe here, jdoes stays\n", s)
        self.assertIn("<notes>/…", out)
        self.assertNotIn("x.md", out)
        self.assertIn("~/models", out)
        self.assertNotIn(home, out)
        self.assertIn("<email>", out)
        self.assertNotIn("ACME", out)
        self.assertIn("user <user> here, jdoes stays", out)


    def test_masks_meeting_titles_project_folders_and_host_name(self):
        # real daemon/worker log lines: the note path names the project folder and the meeting title
        s = Settings()
        s.output_dir = "/data/Notes"
        text = ("10:01:02 written /data/Notes/Clients/ACME/2026-01-02 Kickoff with ACME.md\n"
                "live notes: +3 (00:10–00:12) → Clients/ACME\n"
                "split at 00:31:10: the second call is about the Initech budget\n"
                "2026-01-02T10:00:00+0100 jdoe-laptop taccuino[123]: ● recording started (manual)\n")
        with mock.patch.object(diagnostics.platform, "node", return_value="jdoe-laptop.lan"):
            out = diagnostics.redact(text, s)
        for secret in ("ACME", "Kickoff", "Initech", "Clients", "jdoe-laptop"):
            self.assertNotIn(secret, out)
        self.assertIn("written <notes>/…", out)
        self.assertIn("live notes: +3 (00:10–00:12) → …", out)
        self.assertIn("split at 00:31:10: …", out)
        self.assertIn("<host> taccuino[123]: ● recording started", out)


class Tolerant(unittest.TestCase):
    """Files written by another version (or half-written) never break the console or send-diagnostic."""
    def test_bad_crash_record_and_cache(self):
        with tempfile.TemporaryDirectory() as d:
            for bad in ("[]", '{"time": "x"}', '{"time": 1}', "{"):
                (Path(d) / "c.json").write_text(bad)
                (Path(d) / "u.json").write_text(bad)
                with mock.patch.object(diagnostics, "CRASH_PATH", Path(d) / "c.json"), \
                        mock.patch.object(updates, "CACHE_PATH", Path(d) / "u.json"), \
                        mock.patch.object(updates.threading, "Thread"):
                    self.assertIsNone(diagnostics.last_crash(), bad)
                    self.assertIsNone(diagnostics.crash_notice(), bad)
                    self.assertIsNone(updates.notice(Settings()), bad)


class Update(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = Path(self.tmp.name) / "state.json"
        p = mock.patch("taccuino.config.STATE_PATH", self.state)
        p.start()
        self.addCleanup(p.stop)

    def test_keeps_a_no_service_install_without_service(self):
        with mock.patch("taccuino.platforms.service_installed", return_value=False):
            self.assertEqual(updates._installed_extras().get("TACCUINO_NO_SERVICE"), "1")
        with mock.patch("taccuino.platforms.service_installed", return_value=True):
            self.assertNotIn("TACCUINO_NO_SERVICE", updates._installed_extras())

    def _update(self, daemon_exits: bool):
        self.state.write_text("{}")
        def quit_(cmd):
            if daemon_exits:
                self.state.unlink()
        real_wait = updates._wait_daemon_exit
        with mock.patch("taccuino.cli._state", return_value={"recording": False}), \
                mock.patch("taccuino.cli._send", side_effect=quit_), \
                mock.patch.object(updates, "_installed_extras", return_value={}), \
                mock.patch.object(updates, "_wait_daemon_exit", side_effect=lambda: real_wait(0.6)), \
                mock.patch("taccuino.platforms.run_installer", return_value=True) as inst, \
                mock.patch("sys.stdout", new_callable=io.StringIO):
            try:
                updates.update(yes=True, ref="v9.9.9")
            except SystemExit as e:
                return inst, e
        return inst, None

    def test_installer_starts_only_after_the_daemon_has_exited(self):
        # Windows: the installer cannot replace files the daemon still has open
        inst, err = self._update(daemon_exits=True)
        self.assertIsNone(err)
        inst.assert_called_once()
        inst, err = self._update(daemon_exits=False)
        self.assertIsNotNone(err)
        inst.assert_not_called()


class Installers(unittest.TestCase):
    def test_windows_script_quotes_paths_waits_and_keeps_the_window(self):
        from taccuino.platforms.windows import service
        with mock.patch.object(service.sys, "prefix", r"C:\Users\O'Brien\AppData\Roaming\uv\tools\taccuino"):
            ps = service.update_script("o/r", "v1.2.3", {"TACCUINO_NO_SERVICE": "1"}, r"C:\d\update.log")
        self.assertIn(r"$venv = 'C:\Users\O''Brien\AppData\Roaming\uv\tools\taccuino'", ps)
        self.assertIn("$env:TACCUINO_NO_SERVICE = '1'", ps)
        self.assertIn("$env:TACCUINO_REF = 'v1.2.3'", ps)
        self.assertIn("irm 'https://raw.githubusercontent.com/o/r/v1.2.3/install.ps1' | iex", ps)
        self.assertLess(ps.index("while (InUse)"), ps.index("irm "))  # waits for Taccuino to close first
        self.assertIn("finally", ps)  # the window stays open on failure too

    def test_linux_failed_download_is_not_an_upgrade(self):
        # `curl … | sh` exits 0 when curl fails: the old code printed "upgraded"
        from taccuino.platforms.linux import service
        calls = []
        def run(cmd, **kw):
            calls.append(cmd)
            return mock.Mock(returncode=22 if cmd[0] in ("curl", "wget") else 0)  # like `curl -f` on a 404
        with mock.patch.object(service.subprocess, "run", side_effect=run), self.assertRaises(SystemExit):
            service.run_installer("o/r", "nope", {})
        self.assertEqual(len(calls), 1)  # sh never ran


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
