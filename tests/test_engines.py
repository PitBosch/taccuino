"""ASR: on a device error (DEVICE_LOST) reloads the same model on the same device and retries, at most twice."""
import time
import unittest
from pathlib import Path

import numpy as np

from taccuino.engines import ASR


class Res:
    def __init__(self, text):
        self.texts = [text]


class Pipe:
    def __init__(self, fails=0, text="hello everyone"):
        self.fails, self.text = fails, text

    def generate(self, audio, **kw):
        if self.fails:
            self.fails -= 1
            raise RuntimeError("ZE_RESULT_ERROR_DEVICE_LOST")
        return Res(self.text)


def make(reloaded_fails=0, vocabulary=""):
    a = object.__new__(ASR)
    a.whisper, a.language, a.vocabulary, a.device = True, "it", vocabulary, "GPU"
    a.path, a.cache, opened = "x", Path("."), []

    def cls(path, device, **kw):
        opened.append(device)
        return Pipe(reloaded_fails)

    a.cls, a.pipe = cls, Pipe(1)
    return a, opened


X = np.zeros(16000, dtype=np.float32)


class Retry(unittest.TestCase):
    def setUp(self):
        real = time.sleep
        time.sleep = lambda _: None
        self.addCleanup(lambda: setattr(time, "sleep", real))

    def test_reloads_the_gpu_and_retries(self):
        a, opened = make()
        self.assertEqual(a.transcribe(X), "hello everyone")
        self.assertEqual(opened, ["GPU"])

    def test_after_two_attempts_raises_and_keeps_the_device(self):
        a, opened = make(reloaded_fails=5)
        with self.assertRaises(RuntimeError):
            a.transcribe(X)
        self.assertEqual(opened, ["GPU", "GPU"])


class PromptEcho(unittest.TestCase):
    def test_drops_the_prompt_repeated_on_silence(self):
        a, _ = make(vocabulary="Quasar Cloud, Orion, Databricks")
        a.pipe = Pipe(0, "Quasar Cloud, Orion, Databricks")
        self.assertEqual(a._transcribe(X), "")

    def test_keeps_real_sentences(self):
        a, _ = make(vocabulary="Databricks, Orion")
        a.pipe = Pipe(0, "I read the Orion files yesterday")
        self.assertEqual(a._transcribe(X), "I read the Orion files yesterday")
        a.pipe = Pipe(0, "Databricks.")
        self.assertEqual(a._transcribe(X), "Databricks.")


if __name__ == "__main__":
    unittest.main()
