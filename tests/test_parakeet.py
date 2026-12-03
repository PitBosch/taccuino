"""Native engines (Parakeet and Whisper on whisper.cpp): engine chosen from the model, downloads, library version,
long audio cut at quiet points."""
import unittest
from unittest import mock

import numpy as np

from taccuino import engines
from taccuino.config import ASR_MODELS, ASR_PROFILES, is_native, is_parakeet, is_whisper_cpp
from taccuino.engines import split_quiet


class TestModel(unittest.TestCase):
    def test_recognises_parakeet(self):
        self.assertTrue(is_parakeet(ASR_MODELS["parakeet-q4"]))
        self.assertTrue(is_parakeet(ASR_PROFILES["parakeet"][0]))
        self.assertFalse(is_parakeet(ASR_MODELS["turbo-int8"]))

    def test_recognises_whisper_cpp(self):
        repo = ASR_PROFILES["whisper-cpu"][0]
        self.assertEqual(repo, ASR_MODELS["turbo-q8-cpu"])
        self.assertTrue(is_whisper_cpp(repo) and is_native(repo))
        self.assertFalse(is_parakeet(repo))
        self.assertFalse(is_native(ASR_MODELS["turbo-int8"]))

    def test_make_asr_picks_the_engine(self):
        with mock.patch.object(engines, "ParakeetASR") as pk, mock.patch.object(engines, "ASR") as ov, \
                mock.patch.object(engines, "WhisperCppASR") as wc:
            engines.make_asr(*ASR_PROFILES["parakeet"], language="it")
            engines.make_asr(*ASR_PROFILES["xe"], language="it")
            engines.make_asr(*ASR_PROFILES["whisper-cpu"], language="it")
        self.assertEqual((pk.call_count, ov.call_count, wc.call_count), (1, 1, 1))

    def test_ggml_download_urls(self):
        import tempfile
        from pathlib import Path
        from pathlib import Path
        urls = []

        def fake(url, dst):
            urls.append(url)
            Path(dst).write_bytes(b"x")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(engines, "model_path", lambda r: Path(d) / r), \
                mock.patch.object(engines.urllib.request, "urlretrieve", fake):
            engines.ensure_ggml(ASR_PROFILES["whisper-cpu"][0])
            engines.ensure_ggml(ASR_PROFILES["parakeet"][0])
        self.assertEqual(urls, [
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin",
            "https://huggingface.co/ggml-org/parakeet-GGUF/resolve/main/ggml-parakeet-tdt-0.6b-v3-q4_0.bin"])

    def test_missing_library_says_how_to_build_it(self):
        from taccuino import native
        from pathlib import Path
        with self.assertRaisesRegex(RuntimeError, "parakeet-build"):
            native.load(Path("/does/not/exist/libtaccuino-asr"))

    def test_outdated_library_asks_for_a_rebuild(self):
        from taccuino import native
        from pathlib import Path

        class Old:  # a library built before Whisper support: no tq_version
            pass
        with mock.patch.object(native.ctypes, "CDLL", return_value=Old()), \
                mock.patch.object(Path, "exists", return_value=True):
            self.assertRegex(native.lib_status(Path("lib")), "outdated.*parakeet-build")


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


class ReplaceLibraryTest(unittest.TestCase):
    """Windows: a DLL loaded by a running Taccuino process cannot be overwritten ("used by another process")."""

    def test_library_in_use_is_moved_aside(self):
        import tempfile
        from pathlib import Path
        from taccuino import native
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            new, out = d / "new.dll", d / "taccuino-asr.dll"
            new.write_bytes(b"v3")
            out.write_bytes(b"v2")
            real_copy = native.shutil.copy2
            calls = []

            def copy2(src, dst):
                calls.append(dst)
                if len(calls) == 1:
                    raise PermissionError(32, "The process cannot access the file")
                return real_copy(src, dst)

            with mock.patch.object(native.shutil, "copy2", copy2):
                native._replace(new, out)
            self.assertEqual(out.read_bytes(), b"v3")
            aside = list(d.glob("taccuino-asr.dll.old*"))
            self.assertEqual(len(aside), 1)
            self.assertEqual(aside[0].read_bytes(), b"v2")
            native._replace(new, out)  # next build cleans up the old copy
            self.assertEqual(list(d.glob("taccuino-asr.dll.old*")), [])
