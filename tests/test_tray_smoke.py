"""Runs the real Windows tray (Win32 window, icons, message loop) for a few seconds: on Windows only (CI's
windows-latest). The state→menu logic is tested everywhere in test_pause.py; this catches ctypes/Win32 mistakes."""
import subprocess
import sys
import textwrap
import unittest

SCRIPT = textwrap.dedent('''
    import time
    from taccuino import platforms
    from taccuino.tray import TrayController

    states = [{"pid": 1}, {"recording": True, "since": time.time()}, {"paused": True, "pause_until": time.time() + 3600},
              {"skipping": True}]
    t0 = time.time()

    class Fake(TrayController):
        def __init__(self):
            super().__init__(".", read_state=lambda: states[int(time.time() - t0) % len(states)])
        def should_exit(self, now=None):
            return time.time() - t0 > 6

    platforms.run_tray(Fake())
    print("tray ok")
''')


@unittest.skipUnless(sys.platform == "win32", "Windows tray")
class TraySmoke(unittest.TestCase):
    def test_tray_starts_cycles_states_and_exits(self):
        r = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertIn("tray ok", r.stdout)


if __name__ == "__main__":
    unittest.main()
