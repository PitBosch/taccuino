"""Jitter buffer of the Windows recorder, simulated with a fake clock (no audio devices needed)."""
import random
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from taccuino.platforms.windows import audio as wa

BLK = wa.BLOCK


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def simulate(seconds, mic_jitter, loop_jitter, loop_active=lambda t: True, seed=0):
    """Blocks arrive every BLOCK seconds plus random lateness; the writer ticks every 50 ms.
    Returns the written stereo samples."""
    rng = random.Random(seed)
    clock = FakeClock()
    rec = wa.Recorder("", "", Path("x.flac"))
    out = []
    with mock.patch.object(wa.time, "monotonic", clock):
        rec._t0 = 0.0
        events = []
        period = BLK / wa.CAPTURE_SR
        for idx, jit in ((0, mic_jitter), (1, loop_jitter)):
            k = 0
            while k * period < seconds:
                ready = (k + 1) * period  # a block is ready when it has been fully captured
                if idx == 0 or loop_active(ready):
                    events.append((ready + rng.uniform(0, jit), idx))
                k += 1
        events.sort()
        tick, e = 0.05, 0
        while tick < seconds:
            while e < len(events) and events[e][0] <= tick:
                clock.t = events[e][0]
                rec._push(events[e][1], np.full(BLK, 0.5, np.float32))
                e += 1
            clock.t = tick
            n = rec._due(tick)
            if n > 0:
                out.append(np.stack([rec._take(0, n), rec._take(1, n)], axis=1))
                rec._written += n
            tick += 0.05
    return np.concatenate(out), rec


class JitterBufferTest(unittest.TestCase):
    def test_late_blocks_leave_no_holes(self):
        # blocks up to 250 ms late (Teams + CPU load): the old writer padded them with zeros
        x, _ = simulate(60, mic_jitter=0.25, loop_jitter=0.25)
        self.assertGreater(len(x), 55 * wa.CAPTURE_SR)
        self.assertEqual(int((x == 0).sum()), 0)

    def test_idle_loopback_is_silence_and_mic_keeps_flowing(self):
        # loopback sends nothing between 10 s and 20 s (nothing playing)
        x, rec = simulate(30, 0.05, 0.05, loop_active=lambda t: not 10 <= t < 20)
        self.assertEqual(int((x[:, 0] == 0).sum()), 0)                     # mic: no holes
        silent = (x[:, 1] == 0).sum() / wa.CAPTURE_SR
        self.assertTrue(9 < silent < 11, silent)                           # ~10 s of silence on the call
        lag = 30 - rec._written / wa.CAPTURE_SR
        self.assertLess(lag, wa.LATENCY + 0.2)                              # still close to real time

    def test_stalled_channel_is_padded_after_max_wait(self):
        # loopback that stops "suddenly" with a big block still in flight must not freeze the writer
        x, rec = simulate(10, 0.0, 0.0, loop_active=lambda t: t < 3)
        self.assertGreater(rec._written / wa.CAPTURE_SR, 10 - wa.LATENCY - 0.2)


if __name__ == "__main__":
    unittest.main()
