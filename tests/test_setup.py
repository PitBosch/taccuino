"""`taccuino setup`: profile and model chosen for the machine; never touches what is already configured."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from taccuino import config, setup_wizard
from taccuino.config import ASR_MODELS, ASR_PROFILES


class Recommend(unittest.TestCase):
    def test_parakeet_is_the_default(self):
        for ram in (4, 16):
            self.assertEqual(setup_wizard.recommend(ram)[:2], ("parakeet", "parakeet-q4"))

    def test_whisper_with_gpu_model_depends_on_ram(self):
        gpu = ["CPU", "GPU", "NPU"]
        self.assertEqual(setup_wizard.recommend_whisper(16, gpu)[:2], ("xe", "turbo-int8"))
        self.assertEqual(setup_wizard.recommend_whisper(8, gpu)[:2], ("xe", "turbo-int4"))
        self.assertEqual(setup_wizard.recommend_whisper(4, gpu)[:2], ("xe", "small-int8"))

    def test_whisper_without_gpu_cpu_and_small_model(self):
        self.assertEqual(setup_wizard.recommend_whisper(32, ["CPU"])[:2], ("cpu", "small-int8"))

    def test_npu_is_never_picked_automatically(self):
        self.assertEqual(setup_wizard.recommend_whisper(32, ["CPU", "NPU"])[0], "cpu")

    def test_models_exist_in_the_catalogue(self):
        for key in ("parakeet-q4", "turbo-int8", "turbo-int4", "small-int8"):
            self.assertIn(key, ASR_MODELS)
        self.assertIn(ASR_PROFILES["xe"][0], ASR_MODELS.values())
        self.assertIn(ASR_PROFILES["parakeet"][0], ASR_MODELS.values())


class Setup(unittest.TestCase):
    def run_setup(self, raw: dict | None, **kw):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "config.json"
            if raw is not None:
                cfg.write_text(json.dumps(raw))
            with mock.patch.object(config, "CONFIG_PATH", cfg), mock.patch.object(setup_wizard, "CONFIG_PATH", cfg), \
                    mock.patch.object(config, "DATA_DIR", Path(d)), mock.patch.object(setup_wizard, "DATA_DIR", Path(d)), \
                    mock.patch.object(setup_wizard, "ov_devices", return_value=["CPU", "GPU"]), \
                    mock.patch.object(config, "whisper_available", return_value=kw.pop("whisper", True)), \
                    mock.patch.object(setup_wizard.platforms, "total_ram_gb", return_value=kw.pop("ram", 16.0)), \
                    mock.patch.object(setup_wizard.platforms, "system_language", return_value=kw.pop("syslang", "it")), \
                    mock.patch("taccuino.vocab.find_vault", return_value=None):
                setup_wizard.setup(yes=True, **kw)
            return json.loads(cfg.read_text()) if cfg.exists() else {}

    def test_first_install_writes_parakeet_even_with_gpu(self):
        out = self.run_setup(None)
        self.assertEqual((out["profile"], out["asr_model"]), ("parakeet", None))

    def test_whisper_profile_with_low_ram_picks_int4(self):
        out = self.run_setup(None, ram=9.0, profile="xe")
        self.assertEqual((out["profile"], out["asr_model"]), ("xe", ASR_MODELS["turbo-int4"]))

    def test_whisper_profile_without_the_extra_says_how_to_install_it(self):
        for kw in ({"profile": "xe"}, {"profile": "cpu"}, {"profile": "npu"}, {"model": "small-int8"}):
            with self.assertRaises(SystemExit) as cm:
                self.run_setup(None, whisper=False, **kw)
            self.assertIn("whisper extra", str(cm.exception))

    def test_parakeet_setup_needs_no_whisper_extra(self):
        out = self.run_setup(None, whisper=False)
        self.assertEqual(out["profile"], "parakeet")

    def test_does_not_overwrite_what_is_set(self):
        out = self.run_setup({"profile": "npu", "output_dir": "X"}, ram=4.0)
        self.assertEqual((out["profile"], out["output_dir"]), ("npu", "X"))

    def test_options_win(self):
        out = self.run_setup({"profile": "npu"}, profile="cpu", output_dir="Y")
        self.assertEqual((out["profile"], out["output_dir"]), ("cpu", "Y"))

    def test_first_install_takes_the_system_language(self):
        self.assertEqual(self.run_setup(None, syslang="en")["language"], "en")

    def test_existing_install_keeps_its_language(self):
        out = self.run_setup({"profile": "parakeet"}, syslang="en")
        self.assertNotIn("language", out)  # still the built-in default ("it"), as before this setup

    def test_language_option(self):
        self.assertIsNone(self.run_setup({"profile": "parakeet"}, language="auto")["language"])
        self.assertEqual(self.run_setup(None, syslang="en", language="it")["language"], "it")

    def test_ends_with_the_consent_reminder(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.run_setup({"profile": "parakeet"})
        self.assertTrue(out.getvalue().rstrip().endswith(setup_wizard.CONSENT_REMINDER.rstrip()))
        self.assertIn("consent", setup_wizard.CONSENT_REMINDER)


if __name__ == "__main__":
    unittest.main()
