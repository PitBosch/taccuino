"""Pause / resume / skip: deadline parsing, persistence, detection while paused, tray logic."""
import json
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from taccuino import daemon, pause, tray
from taccuino.config import Settings
from taccuino.platforms.base import MicUser

NOW = datetime(2026, 3, 10, 14, 0, 0).timestamp()


def user(app="Zoom"):
    return MicUser(1, app, app.lower(), 42)


class Parse(unittest.TestCase):
    def test_durations(self):
        self.assertEqual(pause.parse_deadline("30m", NOW), NOW + 1800)
        self.assertEqual(pause.parse_deadline("2h", NOW), NOW + 7200)
        self.assertEqual(pause.parse_deadline("1h30m", NOW), NOW + 5400)
        self.assertEqual(pause.parse_deadline("90", NOW), NOW + 5400)  # bare number = minutes

    def test_until_resume(self):
        self.assertIsNone(pause.parse_deadline("", NOW))
        self.assertIsNone(pause.parse_deadline(None, NOW))

    def test_tomorrow_and_clock(self):
        self.assertEqual(datetime.fromtimestamp(pause.parse_deadline("until-tomorrow", NOW)),
                         datetime(2026, 3, 11, 0, 0))
        self.assertEqual(datetime.fromtimestamp(pause.parse_deadline("until-15:30", NOW)), datetime(2026, 3, 10, 15, 30))
        self.assertEqual(datetime.fromtimestamp(pause.parse_deadline("until-09:00", NOW)), datetime(2026, 3, 11, 9, 0))

    def test_invalid(self):
        for bad in ("soon", "0m", "5x", "25:99h"):
            with self.assertRaises(ValueError, msg=bad):
                pause.parse_deadline(bad, NOW)

    def test_describe(self):
        self.assertEqual(pause.describe(datetime(2026, 3, 10, 15, 30).timestamp(), NOW), "⏸ paused until 15:30")
        self.assertIn("until you resume", pause.describe(None, NOW))
        self.assertIn("11/03", pause.describe(datetime(2026, 3, 11, 9, 0).timestamp(), NOW))

    def test_encode_roundtrip(self):
        self.assertIsNone(pause.decode(pause.encode(None)))
        self.assertEqual(pause.decode(pause.encode(1234.0)), 1234.0)


class Persistence(unittest.TestCase):
    def test_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "pause.json"
            self.assertEqual(pause.load(p, NOW), (False, None))
            pause.save(p, NOW + 60)
            self.assertEqual(pause.load(p, NOW), (True, NOW + 60))
            self.assertEqual(pause.load(p, NOW + 61), (False, None))  # expired: removed
            self.assertFalse(p.exists())
            pause.save(p, None)
            self.assertEqual(pause.load(p, NOW + 10 ** 6), (True, None))
            p.write_text("{broken")
            self.assertEqual(pause.load(p, NOW), (False, None))


class DaemonCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        t = Path(self.tmp.name)
        self.paths = {"PAUSE_PATH": t / "pause.json", "CONTROL_PATH": t / "control",
                      "STATE_PATH": t / "state.json", "MEETINGS_DIR": t / "meetings"}
        for k, v in self.paths.items():
            patcher = mock.patch.object(daemon, k, v)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(daemon.Daemon, "_worker", lambda self: None)  # never run the real pipeline
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(daemon, "load_settings", return_value=Settings(start_delay=5, stop_delay=20))
        patcher.start()
        self.addCleanup(patcher.stop)

    def make(self) -> daemon.Daemon:
        d = daemon.Daemon()
        d.started = []
        d.start = lambda manual, title="", apps=None: (d.started.append(apps), self.record(d, manual, apps))
        return d

    def record(self, d, manual, apps):
        m = daemon.Meeting(manual, "", apps)
        m.rec = mock.Mock(pid=None)
        m.rec.stop.return_value = ""
        d.meeting = m

    def send(self, d, cmd):
        self.paths["CONTROL_PATH"].write_text(cmd)
        d._control()

    def run_detect(self, d, users, t0, seconds=10):
        for i in range(seconds + 1):
            d._detect(users, t0 + i)


class Detection(DaemonCase):
    def test_auto_detect_starts_without_pause(self):
        d = self.make()
        self.run_detect(d, [user()], NOW)
        self.assertEqual(len(d.started), 1)

    def test_ignored_while_paused_and_after_expiry_for_the_same_call(self):
        d = self.make()
        self.send(d, "pause " + pause.encode(NOW + 100))
        self.run_detect(d, [user()], NOW, 50)
        self.assertEqual(d.started, [])
        d._detect([user()], NOW + 101)           # the pause expires while the call is still going on
        self.assertFalse(d.paused)
        self.run_detect(d, [user()], NOW + 102)
        self.assertEqual(d.started, [])          # that call is not picked up
        d._detect([], NOW + 200)                 # microphone released
        self.run_detect(d, [user()], NOW + 300)  # next call is recorded
        self.assertEqual(len(d.started), 1)

    def test_pause_persists_across_restart_and_expires(self):
        d = self.make()
        self.send(d, "pause " + pause.encode(time.time() + 3600))
        d2 = self.make()  # "restart"
        self.assertTrue(d2.paused)
        self.run_detect(d2, [user()], time.time())
        self.assertEqual(d2.started, [])
        pause.save(self.paths["PAUSE_PATH"], time.time() - 5)
        self.assertFalse(self.make().paused)

    def test_pause_until_resume_and_resume(self):
        d = self.make()
        self.send(d, "pause forever")
        self.assertTrue(d.paused)
        self.run_detect(d, [user()], NOW, 3600)
        self.assertEqual(d.started, [])
        self.send(d, "resume")
        self.assertFalse(d.paused)
        self.assertFalse(self.paths["PAUSE_PATH"].exists())
        d._detect([], NOW + 4000)
        self.run_detect(d, [user()], NOW + 5000)
        self.assertEqual(len(d.started), 1)

    def test_state_reports_pause(self):
        d = self.make()
        self.send(d, "pause 1800000000")
        d.write_state()
        st = json.loads(self.paths["STATE_PATH"].read_text())
        self.assertTrue(st["paused"])
        self.assertEqual(st["pause_until"], 1800000000)

    def test_invalid_pause_ignored(self):
        d = self.make()
        self.send(d, "pause banana")
        self.assertFalse(d.paused)


class Recordings(DaemonCase):
    def test_pause_stops_and_keeps_recording(self):
        d = self.make()
        self.run_detect(d, [user()], NOW)
        mdir = d.meeting.dir
        d.meeting.started -= 600  # long enough not to be discarded as too short
        self.send(d, "pause " + pause.encode(time.time() + 1800))
        self.assertIsNone(d.meeting)
        self.assertTrue(mdir.exists())            # kept: it is queued for processing
        deadline = time.time() + 5
        while d.jobs.empty() and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual(d.jobs.get_nowait(), mdir)
        self.assertTrue(d.paused)

    def test_skip_deletes_and_does_not_retrigger(self):
        d = self.make()
        self.run_detect(d, [user()], NOW)
        mdir = d.meeting.dir
        self.send(d, "skip")
        self.assertIsNone(d.meeting)
        self.assertFalse(mdir.exists())           # audio and folder gone
        self.assertTrue(d.jobs.empty())           # never queued
        self.run_detect(d, [user()], NOW + 100, 60)  # same mic session keeps going
        self.assertEqual(len(d.started), 1)
        d._detect([], NOW + 200)                  # app releases the microphone
        self.assertFalse(d.skipping)
        self.run_detect(d, [user()], NOW + 300)
        self.assertEqual(len(d.started), 2)       # next call is recorded again

    def test_skip_before_recording_started(self):
        d = self.make()
        d._detect([user()], NOW)
        self.send(d, "skip")
        self.run_detect(d, [user()], NOW + 1, 30)
        self.assertEqual(d.started, [])

    def test_manual_start_still_works_while_paused(self):
        d = self.make()
        self.send(d, "pause forever")
        self.send(d, "start")
        self.assertIsNotNone(d.meeting)


class TrayLogic(unittest.TestCase):
    def state(self, **kw):
        return {"recording": False, "mic_users": [], "paused": False, **kw}

    def test_views(self):
        self.assertEqual(tray.view_for(None).status, "off")
        self.assertEqual(tray.view_for(self.state()).status, "listening")
        self.assertEqual(tray.view_for(self.state(recording=True, since=NOW - 125), NOW).tooltip,
                         "Taccuino: recording (2 min)")
        v = tray.view_for(self.state(paused=True, pause_until=datetime(2026, 3, 10, 15, 30).timestamp()), NOW)
        self.assertEqual((v.status, v.tooltip), ("paused", "Taccuino: paused until 15:30"))
        self.assertEqual(tray.view_for(self.state(skipping=True)).status, "skipping")
        self.assertEqual(tray.view_for(self.state(recording=True, paused=True, since=NOW), NOW).status, "recording")

    def test_menu_enabled(self):
        def en(st):
            return {i.id: i.enabled for i in tray.menu_for(st)}
        self.assertEqual(en(self.state()), {"pause 1h": True, "skip": False, "resume": False, "open": True, "quit": True})
        self.assertTrue(en(self.state(mic_users=["Zoom (zoom)"]))["skip"])
        self.assertTrue(en(self.state(recording=True))["skip"])
        paused = en(self.state(paused=True))
        self.assertTrue(paused["resume"])
        self.assertFalse(paused["pause 1h"])
        off = en(None)
        self.assertEqual((off["open"], off["quit"], off["pause 1h"]), (True, False, False))

    def test_commands_go_to_control_file(self):
        with tempfile.TemporaryDirectory() as d:
            c = tray.TrayController(d, read_state=lambda: None, control_path=Path(d) / "control")
            self.assertTrue(c.send("skip"))
            self.assertEqual((Path(d) / "control").read_text(), "skip")
            self.assertTrue(c.send("pause 1h"))
            verb, arg = (Path(d) / "control").read_text().split()
            self.assertEqual(verb, "pause")
            self.assertAlmostEqual(float(arg), time.time() + 3600, delta=5)
            self.assertFalse(c.send("open"))  # handled by the platform layer, never a daemon command
            self.assertFalse(c.send("rm -rf"))

    def test_exits_when_daemon_gone(self):
        c = tray.TrayController("x", read_state=lambda: None)
        c.poll(NOW)
        self.assertFalse(c.should_exit(NOW + 5))
        self.assertTrue(c.should_exit(NOW + 30))
        c.read_state = lambda: {"recording": False}
        c.poll(NOW + 31)
        self.assertFalse(c.should_exit(NOW + 100))


if __name__ == "__main__":
    unittest.main()
