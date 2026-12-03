"""Build NeMo manifests from the arena meetings for fine-tuning (PRIVATE output: stays under $ARENA/magutt).

    python build_dataset.py --out $ARENA/magutt/dataset

* Sessions: test sessions (bench/audio/test.tsv) are excluded WHOLE. calib sessions (bench/audio/calib.tsv) form the
  validation set: the exact arena calib clips (122) with text from transcript.json ("silver"), plus their turbo refs.
  Every other session goes to train.
* Clips: one per transcript.json line, cut from the speaker's channel ("Io"/"Me" -> L = mic, others -> R), like the
  arena split. 16 kHz mono PCM16.
* Filters (label quality): duration 1.5-30 s; 0.7 <= words/s <= 6; no n-gram loop (> 4 repeats); when the raw live
  ASR line (live.jsonl, matched by timing) exists, raw-vs-corrected WER <= 0.5 (larger = Haiku rewrote it or the raw
  ASR failed: either way the alignment of text to audio is doubtful). Counts of dropped lines are printed.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textutil import max_repeat, norm_words, wer_counts  # noqa: E402

ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
SR = 16000


def channel(speaker: str) -> str:
    return "L" if speaker.strip().lower() in ("io", "me") else "R"


def sessions_of(tsv):
    with open(tsv, encoding="utf-8") as f:
        return {r["session"] for r in csv.DictReader(f, delimiter="\t")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ARENA, "data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-dur", type=float, default=1.5)
    ap.add_argument("--max-dur", type=float, default=30.0)
    ap.add_argument("--max-raw-wer", type=float, default=0.5)
    a = ap.parse_args()
    test = sessions_of(os.path.join(ARENA, "bench/audio/test.tsv"))
    calib = sessions_of(os.path.join(ARENA, "bench/audio/calib.tsv"))
    assert len(test) == 9 and len(calib) == 6 and not test & calib
    wav_dir = os.path.join(a.out, "wav")
    os.makedirs(wav_dir, exist_ok=True)
    drops, hours = Counter(), Counter()
    train = []
    for sess in sorted(os.listdir(a.data)):
        d = os.path.join(a.data, sess)
        if not os.path.isdir(d) or sess in test or sess in calib:
            continue
        lines = json.load(open(os.path.join(d, "transcript.json"), encoding="utf-8"))
        raw = {}
        for x in open(os.path.join(d, "live.jsonl"), encoding="utf-8"):
            r = json.loads(x)
            raw[(round(r["start"], 1), round(r["end"], 1), r["speaker"])] = r["text"]
        audio, sr = sf.read(os.path.join(d, "audio.flac"), dtype="float32", always_2d=True)
        assert sr == SR
        for i, ln in enumerate(lines):
            dur = ln["end"] - ln["start"]
            text = " ".join(ln["text"].split())
            words = norm_words(text)
            if not words:
                drops["empty"] += 1
                continue
            if not a.min_dur <= dur <= a.max_dur:
                drops["duration"] += 1
                continue
            if not 0.7 <= len(words) / dur <= 6:
                drops["rate"] += 1
                continue
            if max_repeat(words) > 4:
                drops["loop"] += 1
                continue
            rt = raw.get((round(ln["start"], 1), round(ln["end"], 1), ln["speaker"]))
            if rt is not None:
                e, n = wer_counts(words, norm_words(rt))
                if e / max(n, 1) > a.max_raw_wer:
                    drops["raw_vs_corrected"] += 1
                    continue
            else:
                drops["no_raw_match(kept)"] += 1
            ch = channel(ln["speaker"])
            x = audio[int(ln["start"] * SR):int(ln["end"] * SR), 0 if ch == "L" else 1]
            if np.sqrt(np.mean(x ** 2)) < 10 ** (-55 / 20):
                drops["silent"] += 1
                continue
            path = os.path.join(wav_dir, f"{sess}_{i:04d}_{ch}.wav")
            if not os.path.exists(path):
                sf.write(path, x, SR, subtype="PCM_16")
            train.append({"audio_filepath": path, "duration": round(len(x) / SR, 3), "text": text,
                          "session": sess, "channel": ch})
            hours[ch] += len(x) / SR / 3600
    with open(os.path.join(a.out, "train.json"), "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # validation = the arena calib clips, silver text from transcript.json
    val = []
    with open(os.path.join(ARENA, "bench/audio/calib.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            idx = int(r["id"].split("_")[2])
            lines = json.load(open(os.path.join(a.data, r["session"], "transcript.json"), encoding="utf-8"))
            ref = open(os.path.join(ARENA, "bench/refs/calib", r["id"] + ".txt"), encoding="utf-8").read().strip()
            val.append({"audio_filepath": os.path.join(ARENA, "bench/audio/calib", r["id"] + ".wav"),
                        "duration": float(r["dur"]), "text": " ".join(lines[idx]["text"].split()),
                        "turbo": ref, "id": r["id"], "session": r["session"], "channel": r["channel"]})
    with open(os.path.join(a.out, "val.json"), "w", encoding="utf-8") as f:
        for r in val:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"train: {len(train)} clips, {sum(hours.values()):.2f} h (L {hours['L']:.2f}, R {hours['R']:.2f}), "
          f"{len({r['session'] for r in train})} sessions; val: {len(val)} clips")
    print("dropped:", dict(drops))


if __name__ == "__main__":
    main()
