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


if __name__ == "__main__":
    unittest.main()
