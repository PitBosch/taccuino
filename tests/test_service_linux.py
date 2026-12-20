"""Linux service: re-running the installer must put the new version to work (real case: the old daemon kept running)."""
import unittest
from unittest import mock

from taccuino.platforms.linux import service


class Reinstall(unittest.TestCase):
    def _install(self, active: bool, state: dict | None):
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            return mock.Mock(returncode=0 if (active and "is-active" in cmd) else (3 if "is-active" in cmd else 0))
        with mock.patch.object(service.subprocess, "run", side_effect=run), \
                mock.patch.object(service, "UNIT") as unit, \
                mock.patch("taccuino.cli._state", return_value=state), \
                mock.patch("taccuino.llm.bin_dirs", return_value=[]), \
                mock.patch("builtins.print"):
            unit.parent.mkdir = mock.Mock()
            service.install_service()
        return [c for c in calls if "restart" in c]

    def test_running_daemon_is_restarted_on_the_new_version(self):
        self.assertEqual(self._install(active=True, state={"recording": False}),
                         [["systemctl", "--user", "restart", "taccuino.service"]])

    def test_recording_in_progress_is_not_cut(self):
        self.assertEqual(self._install(active=True, state={"recording": True}), [])

    def test_first_install_is_only_started(self):
        self.assertEqual(self._install(active=False, state=None), [])


if __name__ == "__main__":
    unittest.main()
