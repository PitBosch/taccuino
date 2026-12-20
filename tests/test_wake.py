"""Wake words: matching, notification of remote lines only, cooldown, live changes, tray balloon, CLI."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from taccuino import cli, tray, wake
from taccuino.config import Settings
from taccuino.pipeline import Line


class Match(unittest.TestCase):
    def test_case_accents_punctuation(self):
        self.assertEqual(wake.find("Ciao Niccolò, ci sei?", ["niccolo"]), ["niccolo"])
        self.assertEqual(wake.find("NICCOLÒ!", ["Niccolò"]), ["Niccolò"])

    def test_whole_words_only(self):
        self.assertEqual(wake.find("ho sentito Annalisa", ["Anna"]), [])
        self.assertEqual(wake.find("e tu, Anna?", ["Anna"]), ["Anna"])

    def test_phrases(self):
        self.assertEqual(wake.find("parliamo della budget review di marzo", ["budget review"]), ["budget review"])
        self.assertEqual(wake.find("il budget, poi la review", ["budget review"]), [])


class FakeLT:
    def __init__(self, mdir: Path):
        self.mdir = mdir
        self.rows: list[Line] = []

    def lines(self):
        return list(self.rows)

    def who(self, speaker, at=None):
        return {"Call A": "Marco"}.get(speaker, speaker)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Watch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.mdir = d / "meeting"
        self.mdir.mkdir()
        self.lt = FakeLT(self.mdir)
        self.sent = []
        self.clock = Clock()
        self.wake_path = d / "wake.json"
        self.config = d / "config.json"

    def tearDown(self):
        self.tmp.cleanup()

    def watch(self, words, cooldown=120.0):
        s = Settings(wake_words=words, wake_cooldown_seconds=cooldown)
        return wake.WakeWatch(self.lt, s, wake_path=self.wake_path, config_path=self.config,
                              notify=lambda t, b: self.sent.append((t, b)), clock=self.clock)

    def add(self, speaker, text, start=10.0):
        self.lt.rows.append(Line(start, start + 2, speaker, text))

    def test_remote_line_notifies_own_line_does_not(self):
        w = self.watch(["Pietro"])
        self.add("Me", "sono Pietro", start=0.0)
        self.add("Call A", "Pietro, cosa ne pensi?", start=10.0)
        events = w.check()
        self.assertEqual(len(events), 1)
        self.assertEqual(self.sent, [("Taccuino", "Wake")])  # nothing from the call on screen
        self.assertEqual(set(json.loads(self.wake_path.read_text(encoding="utf-8"))), {"t", "words"})
        logged = [json.loads(l) for l in (self.mdir / "wake.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(logged[0]["words"], ["Pietro"])
        self.assertEqual(w.check(), [])  # the same line is read once

    def test_cooldown_per_word(self):
        w = self.watch(["Pietro", "budget"], cooldown=60)
        self.add("Call", "Pietro?")
        w.check()
        self.clock.t += 30
        self.add("Call", "Pietro, ci sei? E il budget?")
        self.assertEqual([e["words"] for e in w.check()], [["budget"]])  # Pietro still in cooldown
        self.clock.t += 31
        self.add("Call", "Pietro!")
        self.assertEqual([e["words"] for e in w.check()], [["Pietro"]])

    def test_lines_before_start_do_not_ring(self):
        self.add("Call", "Pietro")  # already in live.jsonl when the worker (re)starts
        w = self.watch(["Pietro"])
        self.assertEqual(w.check(), [])
        self.assertEqual(self.sent, [])

    def test_words_changed_during_the_call(self):
        w = self.watch([])
        self.add("Call", "Pietro")
        self.assertEqual(w.check(), [])
        self.config.write_text("{}")  # `taccuino wake Pietro` rewrote the config
        with mock.patch.object(wake, "load_settings", return_value=Settings(wake_words=["Pietro"])):
            self.assertEqual(w.check(), [])  # old lines are not read back
            self.add("Call", "Pietro, a te")
            self.assertEqual(len(w.check()), 1)

    def test_no_words_does_not_read_the_transcript(self):
        w = self.watch([])
        with mock.patch.object(self.lt, "lines", side_effect=AssertionError("read")):
            self.assertEqual(w.check(), [])

    def test_failing_notification_keeps_the_event(self):
        w = self.watch(["Pietro"])
        w.notify = mock.Mock(side_effect=OSError("no display"))
        self.add("Call", "Pietro")
        self.assertEqual(len(w.check()), 1)
        self.assertTrue(self.wake_path.exists())

    def test_not_while_you_are_talking(self):
        w = self.watch(["Pietro"])
        self.add("Me", "allora io direi", start=10.0)            # 10–12
        self.add("Call A", "sì Pietro, giusto", start=11.0)       # overlaps your line
        self.add("Call A", "Pietro, e quindi?", start=14.0)       # 2 s after you stopped
        self.add("Call A", "Pietro, ci sei?", start=30.0)         # you have been quiet for a while
        self.assertEqual([e["text"] for e in w.check()], ["Pietro, ci sei?"])

    def test_notification_says_only_wake(self):
        self.assertEqual(wake.message({"words": ["x"], "speaker": "Marco", "text": "secret plan"}), ("Taccuino", "Wake"))


class TrayBalloon(unittest.TestCase):
    def test_new_events_shown_once_old_ones_never(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "wake.json"
            p.write_text(json.dumps({"t": 100.0, "words": ["Pietro"], "speaker": "Call", "text": "old"}))
            c = tray.TrayController(d, read_state=lambda: None, control_path=Path(d) / "control", wake_path=p)
            c.poll(now=200.0)
            self.assertIsNone(c.take_balloon())  # from before the tray started
            p.write_text(json.dumps({"t": 300.0, "words": ["Pietro"], "speaker": "Marco", "text": "Pietro?"}))
            c.poll(now=301.0)
            self.assertEqual(c.take_balloon(), ("Taccuino", "Wake"))
            c.poll(now=302.0)
            self.assertIsNone(c.take_balloon())
            p.write_text(json.dumps({"t": 400.0, "words": ["Pietro"], "speaker": "Marco", "text": "late"}))
            c.poll(now=400.0 + tray.WAKE_MAX_AGE + 1)
            self.assertIsNone(c.take_balloon())  # too old by the time the tray saw it


class Command(unittest.TestCase):
    def test_set_show_clear(self):
        s = Settings()
        with mock.patch.object(cli, "save_settings") as save:
            self.assertIn("no wake words", cli.wake_command(s, []))
            cli.wake_command(s, ["Pietro,budget", "budget  review", "Pietro"])
            self.assertEqual(s.wake_words, ["Pietro", "budget", "budget review"])
            self.assertIn("Pietro, budget, budget review", cli.wake_command(s, []))
            cli.wake_command(s, ["off"])
            self.assertEqual(s.wake_words, [])
            self.assertEqual(save.call_count, 2)


class LinuxNotify(unittest.TestCase):
    def test_silent_notify_send(self):
        import sys
        import types
        sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))  # missing on Windows
        from taccuino.platforms.linux import system
        with mock.patch("shutil.which", return_value=None):
            self.assertFalse(system.notify("t", "b"))
        with mock.patch("shutil.which", return_value="/usr/bin/notify-send"), \
             mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)) as run:
            self.assertTrue(system.notify("t", "b"))
        argv = run.call_args[0][0]
        self.assertIn("boolean:suppress-sound:true", argv)
        self.assertNotIn("critical", argv)  # must not override Do Not Disturb
        self.assertEqual(argv[-2:], ["t", "b"])


if __name__ == "__main__":
    unittest.main()
