"""Parakeet: engine chosen from the configured model, long audio cut at quiet points."""
import unittest
from unittest import mock

import numpy as np

from taccuino import engines
from taccuino.config import ASR_MODELS, ASR_PROFILES, is_parakeet
from taccuino.engines import split_quiet


class TestModel(unittest.TestCase):
    def test_recognises_parakeet(self):
        self.assertTrue(is_parakeet(ASR_MODELS["parakeet-q4"]))
        self.assertTrue(is_parakeet(ASR_PROFILES["parakeet"][0]))
        self.assertFalse(is_parakeet(ASR_MODELS["turbo-int8"]))

    def test_make_asr_picks_the_engine(self):
        with mock.patch.object(engines, "ParakeetASR") as pk, mock.patch.object(engines, "ASR") as ov:
            engines.make_asr(*ASR_PROFILES["parakeet"], language="it")
            engines.make_asr(*ASR_PROFILES["xe"], language="it")
        self.assertEqual(pk.call_count, 1)
        self.assertEqual(ov.call_count, 1)

    def test_missing_library_says_how_to_build_it(self):
        from taccuino import native
        from pathlib import Path
        with self.assertRaisesRegex(RuntimeError, "parakeet-build"):
            native.load(Path("/does/not/exist/libtaccuino-asr"))


class TestSplitQuiet(unittest.TestCase):
    def test_short_audio_stays_whole(self):
        x = np.ones(16000 * 10, dtype=np.float32)
        self.assertEqual(len(split_quiet(x, 30)), 1)

    def test_cuts_in_the_silence(self):
        sr = 16000
        x = np.random.default_rng(0).normal(0, 0.3, sr * 70).astype(np.float32)
        x[int(25.0 * sr):int(25.5 * sr)] = 0  # pause at 25 s, in the last third of the 30 s window
        parts = split_quiet(x, 30)
        self.assertEqual(sum(len(p) for p in parts), len(x))
        self.assertTrue(all(len(p) <= 30 * sr for p in parts))
        self.assertTrue(25.0 <= len(parts[0]) / sr <= 25.5)


class TestLanguagesAndVocabulary(unittest.TestCase):
    def test_languages_are_the_meetings_plus_english(self):
        self.assertEqual(engines.parakeet_languages("it"), "it,en")
        self.assertEqual(engines.parakeet_languages("en"), "en")
        self.assertEqual(engines.parakeet_languages(None), "")  # automatic detection: no restriction

    def test_hotwords_split_dedupe_and_drop_short_terms(self):
        text = "Salesorg, forecast,\nSalesorg,  UPN , ok, , C4C"
        self.assertEqual(engines.hotwords(text), ["Salesorg", "forecast", "UPN", "C4C"])
        self.assertEqual(engines.hotwords(""), [])

    def _asr(self, lib):
        asr = engines.ParakeetASR.__new__(engines.ParakeetASR)
        asr.lib, asr.h = lib, 1
        return asr

    def test_setting_the_vocabulary_sends_the_terms_to_the_decoder(self):
        lib = mock.Mock()
        asr = self._asr(lib)
        asr.vocabulary = "Salesorg, forecast"
        words, boost = lib.tq_set_hotwords.call_args.args[1:]
        self.assertEqual(words, b"Salesorg\nforecast")
        self.assertEqual(boost, engines.HOTWORD_BOOST)
        asr.vocabulary = ""  # no terms: boost 0 removes them
        self.assertEqual(lib.tq_set_hotwords.call_args.args[2], 0.0)
        self.assertEqual(asr.vocabulary, "")

    def test_old_library_without_hotwords_does_not_break(self):
        import types
        asr = self._asr(types.SimpleNamespace())  # a library built before hotwords existed
        asr.vocabulary = "Salesorg"
        self.assertEqual(asr.vocabulary, "Salesorg")


class TestNativeDecoder(unittest.TestCase):
    """With the real library and model (skipped where they are not installed)."""

    def setUp(self):
        from taccuino import native
        from taccuino.config import ASR_MODELS, model_path
        model = model_path(ASR_MODELS["parakeet-q4"]) / "model.bin"
        if not native.lib_path().exists() or not model.exists():
            self.skipTest("Parakeet library or model not installed")
        self.lib = native.load()
        if not hasattr(self.lib, "tq_set_languages"):
            self.skipTest("old Parakeet library: run `taccuino parakeet-build`")
        self.h = self.lib.tq_open(str(model).encode(), 2, 1)
        self.assertTrue(self.h)

    def tearDown(self):
        if getattr(self, "h", None):
            self.lib.tq_close(self.h)

    def test_language_restriction_excludes_tokens(self):
        self.assertGreater(self.lib.tq_set_languages(self.h, b"it,en"), 0)
        self.assertEqual(self.lib.tq_set_languages(self.h, b""), 0)
        self.assertEqual(self.lib.tq_set_languages(self.h, b"xx"), 0)  # unknown language: no restriction

    def test_hotwords_count_the_accepted_words(self):
        self.assertEqual(self.lib.tq_set_hotwords(self.h, b"Salesorg\nforecast", 1.5), 2)
        self.assertEqual(self.lib.tq_set_hotwords(self.h, b"Salesorg", 0.0), 0)
        self.assertEqual(self.lib.tq_set_hotwords(None, b"Salesorg", 1.5), -1)


if __name__ == "__main__":
    unittest.main()
