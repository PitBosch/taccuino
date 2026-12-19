"""Call voices in the live transcript: online clustering, persistence, names from Haiku, backward compatibility,
degradation."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from taccuino import speakers
from taccuino.config import Settings
from taccuino.live import FRAME, SR, Cleaner, LiveTranscript, parse_names, parse_renames
from taccuino.pipeline import Line
from taccuino.speakers import CallSpeakers, Embedder, Voices

DIM = 256
RNG = np.random.default_rng(7)
BASES = [v / np.linalg.norm(v) for v in RNG.standard_normal((4, DIM))]


def sample(k: int, noise: float = 0.5) -> np.ndarray:
    """Synthetic embedding of "voice" k: fixed direction + noise (similarity to the centre ~0.8)."""
    return BASES[k] + noise * RNG.standard_normal(DIM) / np.sqrt(DIM)


class FakeEmbedder:
    """Instead of wespeaker: the "voice" is encoded in the amplitude of the Call channel (0.1 → voice 0, 0.2 → 1, …)."""

    def __init__(self):
        self.calls = []

    def __call__(self, samples, sr):
        self.calls.append(len(samples))
        k = int(round(float(np.abs(samples).mean()) * 10)) - 1
        return sample(k)


class TestVoices(unittest.TestCase):
    def test_three_voices_consistent_labels(self):
        v = Voices(None, threshold=0.5)
        seq = [0, 1, 0, 2, 1, 1, 0, 2, 2, 0, 1]
        labels = [v.assign(sample(k), 2.5) for k in seq]
        names = {k: labels[seq.index(k)] for k in set(seq)}
        self.assertEqual(sorted(names.values()), ["Call A", "Call B", "Call C"])
        self.assertEqual(labels, [names[k] for k in seq])

    def test_short_lines_create_no_voices(self):
        v = Voices(None, threshold=0.5)
        self.assertEqual(v.assign(sample(0), 0.7), "Call")  # no voice yet: stays "Call"
        self.assertEqual(v.sums, [])
        self.assertEqual(v.assign(sample(0), 2.0), "Call A")
        self.assertEqual(v.assign(sample(0), 0.7), "Call A")  # short but similar: goes to the existing voice
        self.assertEqual(v.assign(sample(1), 0.7), "Call")    # short and different: no new voice
        self.assertEqual(len(v.sums), 1)
        self.assertEqual(v.counts, [1])  # short lines do not move the centroid

    def test_voice_limit(self):
        v = Voices(None, threshold=0.5, max_voices=2)
        self.assertEqual(v.assign(sample(0), 2), "Call A")
        self.assertEqual(v.assign(sample(1), 2), "Call B")
        # a third voice resembling neither stays unlabelled instead of being forced into A or B
        self.assertEqual(v.assign(sample(2), 2), "Call")
        self.assertEqual(len(v.sums), 2)
        self.assertEqual(v.assign(sample(0), 2), "Call A")  # the known voices still work

    def test_borderline_lines_do_not_drag_a_voice_onto_another(self):
        # real case: Teams call with many people, different people all ended up as "Call A". Lines that only just
        # pass the threshold (another person, or two people in one line) moved A's centroid towards B until B's
        # own lines matched A. Now they get A's label but do not move the centroid, so B is born as its own voice.
        a = BASES[0]
        e2 = BASES[1] - (BASES[1] @ a) * a
        e2 /= np.linalg.norm(e2)
        b = 0.45 * a + np.sqrt(1 - 0.45 ** 2) * e2        # similarity with A: 0.45, below the threshold
        k = next(k for k in np.linspace(0, 50, 50001)       # mixes that match A at ~0.57 (threshold 0.55)
                 if float(a @ ((a + k * b) / np.linalg.norm(a + k * b))) < 0.57)
        mix = a + k * b
        v = Voices(None, threshold=0.55)
        self.assertEqual(v.assign(a, 3), "Call A")
        for _ in range(6):
            self.assertEqual(v.assign(mix, 3), "Call A")
        self.assertEqual(v.counts, [1])                     # borderline: centroid unchanged
        self.assertEqual(v.assign(b, 3), "Call B")          # B is a different voice
        log = []
        with mock.patch.object(speakers, "CONFIDENT_MARGIN", -1.0):  # old behaviour: every match moved it
            old = Voices(None, threshold=0.55)
            old.assign(a, 3)
            for _ in range(6):
                old.assign(mix, 3)
            log.append(old.assign(b, 3))
        self.assertEqual(log, ["Call A"])                   # ... and B was swallowed by A

    def test_decisions_logged_for_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / speakers.FILE
            v = Voices(p, threshold=0.5)
            v.assign(sample(0), 2)
            v.assign(sample(0), 2)
            rows = [json.loads(l) for l in (Path(d) / speakers.LOG_FILE).read_text().splitlines()]
        self.assertEqual([r["label"] for r in rows], ["Call A", "Call A"])
        self.assertIsNone(rows[0]["best"])
        self.assertGreater(rows[1]["best"], 0.5)
        self.assertEqual(set(rows[1]), {"label", "secs", "best", "second", "voices", "threshold"})  # no text, no audio

    def test_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / speakers.FILE
            v = Voices(p, threshold=0.5)
            self.assertEqual([v.assign(sample(k), 2) for k in (0, 1)], ["Call A", "Call B"])
            json.loads(p.read_text(encoding="utf-8"))  # valid json
            # another process (e.g. the restarted worker, or the console acting as driver) picks up the state
            w = Voices(p, threshold=0.5)
            self.assertEqual([w.assign(sample(k), 2) for k in (1, 0, 2)], ["Call B", "Call A", "Call C"])
            # the first process sees the new voice created by the second
            self.assertEqual(v.assign(sample(2), 2), "Call C")

    def test_corrupt_state_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / speakers.FILE
            p.write_text("{not json", encoding="utf-8")
            self.assertEqual(Voices(p, 0.5).assign(sample(0), 2), "Call A")


class TestCallSpeakers(unittest.TestCase):
    def test_speech_only_and_at_most_3_seconds(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeEmbedder()
            cs = CallSpeakers(Path(d), 0.5, embedder=fake)
            x = np.full(SR * 8, 0.1, dtype=np.float32)
            mask = np.ones(len(x) // FRAME, dtype=bool)
            mask[: len(mask) // 2] = False  # half silence: only the speech is used
            self.assertEqual(cs.label(x, mask, FRAME, SR), "Call A")
            self.assertEqual(fake.calls, [int(speakers.MAX_SECS * SR / FRAME) * FRAME])

    def test_too_little_speech(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeEmbedder()
            cs = CallSpeakers(Path(d), 0.5, embedder=fake)
            x = np.full(SR, 0.1, dtype=np.float32)
            mask = np.zeros(len(x) // FRAME, dtype=bool)
            mask[:5] = True  # 0,15 s
            self.assertEqual(cs.label(x, mask, FRAME, SR), "Call")
            self.assertEqual(fake.calls, [])


def stereo(regions, secs=10.0):
    """Fake stereo audio: (start, end, channel, amplitude)."""
    x = np.zeros((int(secs * SR), 2), dtype=np.float32)
    for a, b, c, amp in regions:
        x[int(a * SR): int(b * SR), c] = amp
    return x


class TestLiveIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mdir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def lt(self, **kw):
        lt = LiveTranscript(self.mdir, Settings(**kw))
        lt.log = lambda m: None
        return lt

    def test_call_lines_labelled(self):
        lt = self.lt()
        lt.voices = CallSpeakers(self.mdir, 0.5, embedder=FakeEmbedder())
        x = stereo([(0, 3, 1, 0.1), (3.5, 4.5, 0, 0.1), (5, 8, 1, 0.2)])
        new = [Line(0.0, 3.0, "Call", "one"), Line(3.5, 4.5, "Me", "two"), Line(5.0, 8.0, "Call", "three")]
        lt._write(new, 10.0, x, 0.0)
        self.assertEqual([l.speaker for l in lt.lines()], ["Call A", "Me", "Call B"])
        # second pass: the same voices come back with the same label (start ≠ 0)
        lt._write([Line(20.0, 23.0, "Call", "four")], 30.0, stereo([(0, 3, 1, 0.2)]), 20.0)
        self.assertEqual(lt.lines()[-1].speaker, "Call B")
        self.assertTrue((self.mdir / speakers.FILE).exists())

    def test_switch_off(self):
        lt = self.lt(live_speakers=False)
        lt._write([Line(0.0, 3.0, "Call", "one")], 10.0, stereo([(0, 3, 1, 0.1)]), 0.0)
        self.assertEqual(lt.lines()[0].speaker, "Call")
        self.assertIsNone(lt.voices)  # the model is not even loaded

    def test_without_sherpa_onnx(self):
        msgs = []
        lt = self.lt()
        lt.log = msgs.append
        with mock.patch.dict(sys.modules, {"sherpa_onnx": None}):  # import sherpa_onnx → ImportError
            for i in range(3):
                lt._write([Line(i * 10.0, i * 10 + 3.0, "Call", f"r{i}")], i * 10 + 10.0,
                          stereo([(0, 3, 1, 0.1)]), i * 10.0)
        self.assertEqual([l.speaker for l in lt.lines()], ["Call"] * 3)
        self.assertEqual(len(msgs), 1)  # logged only once

    def test_without_model(self):
        msgs = []
        emb = Embedder(log=msgs.append)
        with mock.patch("taccuino.engines.embedding_model", return_value=None):
            self.assertIsNone(emb(np.ones(SR * 2, dtype=np.float32), SR))
            self.assertIsNone(emb(np.ones(SR * 2, dtype=np.float32), SR))
        self.assertEqual(len(msgs), 1)

    def test_clean_lines_backward_compatible(self):
        # meetings recorded by older versions: the user is "Io"
        rows = [{"start": 0.0, "end": 2.0, "speaker": "Io", "text": "hello"},
                {"start": 2.0, "end": 4.0, "speaker": "Call", "text": "good morning everyone"}]
        (self.mdir / "live.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        lt = self.lt()
        self.assertEqual([(l.speaker, l.text) for l in lt.clean_lines()], [("Io", "hello"), ("Call", "good morning everyone")])
        (self.mdir / "live.names.json").write_text("[broken", encoding="utf-8")
        self.assertEqual(lt.names(), {})
        self.assertEqual(lt.clean_lines()[1].speaker, "Call")


HAIKU = """0|Good morning, I'm Alice.
1|Hi Alice, I can hear you well.
2|Perfect, let's start.
NAME|Call A|Alice
NAME|Call B|?
NAME|Call C|Carol
"""


class TestNames(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mdir = Path(self.tmp.name)
        rows = [{"start": 0.0, "end": 2.0, "speaker": "Call A", "text": "good morning i'm alice"},
                {"start": 2.0, "end": 4.0, "speaker": "Me", "text": "hi alice i can hear you well"},
                {"start": 4.0, "end": 6.0, "speaker": "Call B", "text": "perfect let's start"}]
        (self.mdir / "live.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        self.lt = LiveTranscript(self.mdir, Settings())

    def tearDown(self):
        self.tmp.cleanup()

    def test_parse_names(self):
        voices = {"Call A", "Call B"}
        self.assertEqual(parse_names(HAIKU, voices), {"Call A": "Alice"})  # "?" and unknown voice dropped
        self.assertEqual(parse_names("NAME|call b|**Bob**", voices), {"Call B": "Bob"})
        self.assertEqual(parse_names("NAME|Call A|unknown\nNAME|Call B|it is not clear who is speaking here", voices), {})
        # the Italian keyword and "no name" answers of older prompts still work
        self.assertEqual(parse_names("NOME|Call A|Alice", voices), {"Call A": "Alice"})
        self.assertEqual(parse_names("NOME|Call A|sconosciuto\nNOME|Call B|non è chiaro chi parli qui", voices), {})

    def test_cleaner_saves_names_with_a_single_call(self):
        with mock.patch("taccuino.llm.run_llm", return_value=HAIKU) as rc, \
                mock.patch("taccuino.live.vocab_prompt", return_value=""):
            Cleaner(self.lt).run()
        self.assertEqual(rc.call_count, 1)
        self.assertIn("NAME|Call X|Name", rc.call_args[0][1])
        self.assertEqual(json.loads((self.mdir / "live.names.json").read_text(encoding="utf-8")), {"Call A": "Alice"})
        self.assertEqual([(l.speaker, l.text) for l in self.lt.clean_lines()],
                         [("Alice", "Good morning, I'm Alice."), ("Me", "Hi Alice, I can hear you well."),
                          ("Call B", "Perfect, let's start.")])
        self.assertEqual(self.lt.who("Call B"), "Call B")

    def test_llm_never_renames_a_named_voice(self):
        # real case: Teams call, Call A held several people and its name flipped to whoever spoke last,
        # rewriting the name of all its earlier lines
        (self.mdir / "live.names.json").write_text(json.dumps({"Call A": "Alice"}), encoding="utf-8")
        out = "0|x\n1|y\n2|z\nNAME|Call A|Bob\nNAME|Call B|Carl\n"
        with mock.patch("taccuino.llm.run_llm", return_value=out) as rc, \
                mock.patch("taccuino.live.vocab_prompt", return_value=""):
            Cleaner(self.lt).run()
        self.assertEqual(self.lt.names(), {"Call A": "Alice", "Call B": "Carl"})
        prompt = rc.call_args[0][1]
        self.assertIn("never give a voice\nthe name it pronounces", prompt)
        self.assertIn("Call A = Alice", prompt)

    def test_apply_names_given_by_the_user(self):
        from taccuino.live import apply_names
        apply_names(self.lt, {"Call B": "Bob"})  # still recording: only live.names.json
        self.assertEqual(self.lt.who("Call B"), "Bob")
        # from a certain point onward: only the lines starting at 10 s or later
        rows = [{"start": 0.0, "end": 2.0, "speaker": "Call A", "text": "one"},
                {"start": 10.0, "end": 12.0, "speaker": "Call A", "text": "two"}]
        (self.mdir / "live.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        apply_names(self.lt, timed=[{"from": 10.0, "speaker": "Call A", "name": "Carl"}])
        self.assertEqual([l.speaker for l in self.lt.clean_lines()], ["Call A", "Carl"])
        self.assertEqual(self.lt.who("Call A", at=9.9), "Call A")
        # processed meeting: transcript.json and the note follow
        note = self.mdir / "note.md"
        note.write_text("# T\n\n*d · 1:00 · Call A*\n\nNotes.\n\n---\n\n## Transcript\n\n[00:00] **Call A:** one\n")
        (self.mdir / "meta.json").write_text(json.dumps({"output": str(note)}))
        (self.mdir / "transcript.json").write_text("[]")
        apply_names(self.lt, timed=[{"from": 0.0, "speaker": "Call A", "name": "Dave"}])  # last rule wins
        self.assertEqual([r["speaker"] for r in json.loads((self.mdir / "transcript.json").read_text())],
                         ["Dave", "Dave"])
        self.assertIn("*d · 1:00 · Dave*", note.read_text())
        self.assertIn("**Dave:** one", note.read_text())
        self.assertIn("\n---\n\n## Transcript", note.read_text())

    def test_parse_renames(self):
        voices = {"Call A", "Call B"}
        out = "Done.\nNAME|Call A|Carl|12:30\nNAME|Call B|Bob|1:02:30\nNAME|Call A|Dan\nNAME|Call C|Eve|01:00"
        self.assertEqual(parse_renames(out, voices),
                         [{"from": 750.0, "speaker": "Call A", "name": "Carl"},
                          {"from": 3750.0, "speaker": "Call B", "name": "Bob"}])
        self.assertEqual(parse_names(out, voices), {"Call A": "Dan"})  # timed rows are not global names

    def test_no_names_rule_without_voices(self):
        rows = [{"start": 0.0, "end": 2.0, "speaker": "Call", "text": "hello"}]
        (self.mdir / "live.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        with mock.patch("taccuino.llm.run_llm", return_value="0|Hello.\nNAME|Call A|Alice") as rc, \
                mock.patch("taccuino.live.vocab_prompt", return_value=""):
            Cleaner(self.lt).run()
        self.assertNotIn("NAME|", rc.call_args[0][1])
        self.assertFalse((self.mdir / "live.names.json").exists())
        self.assertEqual(self.lt.clean_lines()[0].speaker, "Call")

    def test_claude_not_available(self):
        with mock.patch("taccuino.llm.run_llm", side_effect=RuntimeError("offline")), \
                mock.patch("taccuino.live.vocab_prompt", return_value=""):
            Cleaner(self.lt).run()
        self.assertEqual([l.speaker for l in self.lt.clean_lines()], ["Call A", "Me", "Call B"])


if __name__ == "__main__":
    unittest.main()
