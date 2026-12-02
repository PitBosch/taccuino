"""Cut the calibration meetings into per-speaker mono clips and split them by session into calib/ and test/.

    python bench/make_split.py --data $ARENA/data --out $ARENA/bench

Segmentation: the transcript.json timings (live ASR chunks, median ~11 s, max ~25 s), cutting the channel of the
speaker: "Io"/"Me" -> left (microphone), anyone else -> right (system audio). Why not a VAD:
  * every clip then maps 1:1 to a transcript.json line, so the silver text can be compared segment by segment;
  * all chunks are < 30 s, i.e. one Whisper window: no long-form chunking logic enters the comparison;
  * it is the same slicing the live system used, so the clips look like what Taccuino transcribes.
Limits: boundaries come from the live chunker and can cut a word at the edges (same audio for every candidate,
so it is fair, but WER has a small floor); only regions where the live ASR emitted text are included.

Selection is deterministic (seeded), random within the session (so spread over the meeting) and balanced between channels when a
session has both. Sessions in calib and test are disjoint (see SPLIT.md).
"""
import argparse
import csv
import json
import os
import random

import numpy as np
import soundfile as sf

SR = 16000
ME = {"io", "me"}

# session -> target minutes. Chosen by hand for variety: every day, both channels, several remote speakers.
TEST = {
    "2026-11-26_143239": 3.4, "2026-11-27_124443": 3.3, "2026-11-27_160406": 3.3,
    "2026-11-30_153047": 3.4, "2026-12-01_113057": 3.3, "2026-12-01_153320": 3.3,
    "2026-12-02_120252": 3.4, "2026-12-02_143649": 3.3, "2026-12-02_163239": 3.3,
}
CALIB = {
    "2026-11-26_113254": 3.4, "2026-11-27_163230": 3.3, "2026-11-30_140232": 3.3,
    "2026-12-01_174705": 3.3, "2026-12-02_173427": 3.4, "2026-11-27_105943": 3.3,
}
MIN_DUR = 2.0


def channel(speaker: str) -> str:
    return "L" if speaker.strip().lower() in ME else "R"


def pick(lines, target_s, rng):
    """Random pick, alternating channels (when both exist) until target seconds."""
    lines = [dict(l, i=i) for i, l in enumerate(lines) if l["end"] - l["start"] >= MIN_DUR and l["text"].strip()]
    by_ch = {"L": [l for l in lines if channel(l["speaker"]) == "L"],
             "R": [l for l in lines if channel(l["speaker"]) == "R"]}
    for v in by_ch.values():
        rng.shuffle(v)
    chosen, total = [], 0.0
    order = ["L", "R"] if len(by_ch["L"]) <= len(by_ch["R"]) else ["R", "L"]
    k = 0
    while total < target_s and (by_ch["L"] or by_ch["R"]):
        ch = order[k % 2]
        k += 1
        if not by_ch[ch]:
            continue
        l = by_ch[ch].pop()
        if any(abs(l["start"] - c["start"]) < 1 for c in chosen):
            continue
        chosen.append(l)
        total += l["end"] - l["start"]
    return sorted(chosen, key=lambda l: l["start"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--doc-only", action="store_true", help="only rewrite SPLIT.md from the .tsv files")
    a = ap.parse_args()
    if a.doc_only:
        write_split_md(a.out)
        return
    rng = random.Random(a.seed)
    os.makedirs(os.path.join(a.out, "refs", "silver"), exist_ok=True)
    for split, sessions in (("calib", CALIB), ("test", TEST)):
        d = os.path.join(a.out, "audio", split)
        os.makedirs(d, exist_ok=True)
        rows = []
        for sess, minutes in sessions.items():
            lines = json.load(open(os.path.join(a.data, sess, "transcript.json"), encoding="utf-8"))
            audio, sr = sf.read(os.path.join(a.data, sess, "audio.flac"), dtype="float32", always_2d=True)
            assert sr == SR, (sess, sr)
            for l in pick(lines, minutes * 60, rng):
                ch = channel(l["speaker"])
                x = audio[int(l["start"] * SR):int(l["end"] * SR), 0 if ch == "L" else 1]
                name = f"{sess}_{l['i']:04d}_{ch}"
                sf.write(os.path.join(d, name + ".wav"), x, SR, subtype="PCM_16")
                rows.append({"id": name, "session": sess, "start": l["start"], "end": l["end"],
                             "dur": round(len(x) / SR, 2), "speaker": l["speaker"], "channel": ch,
                             "rms_dbfs": round(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9), 1)})
                if split == "test":
                    with open(os.path.join(a.out, "refs", "silver", name + ".txt"), "w", encoding="utf-8") as f:
                        f.write(l["text"].strip() + "\n")
        with open(os.path.join(a.out, "audio", f"{split}.tsv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(a.out, "audio", f"{split}.list"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(os.path.join(os.path.abspath(d), r["id"] + ".wav") + "\n")
        tot = sum(r["dur"] for r in rows)
        print(split, len(rows), "clips", round(tot / 60, 1), "min",
              {c: round(sum(r["dur"] for r in rows if r["channel"] == c) / 60, 1) for c in "LR"})
    write_split_md(a.out)


def write_split_md(out: str):
    """SPLIT.md lists session ids and speaker labels: it lives only in $ARENA/bench (private)."""
    md = ["# Split (PRIVATE: session ids and speaker labels; never commit)", "",
          "Made by `bench/make_split.py` (seed 20261202) from the 39 meetings in $ARENA/data. Clips = transcript.json",
          "lines (live ASR chunks, >= 2 s, all < 30 s) cut from the speaker's channel: \"Io\"/\"Me\" -> left (microphone),",
          "every other label -> right (system audio); 16 kHz mono PCM16, no padding. Inside a session clips are drawn at",
          "random, alternating channels. Sessions are disjoint between the sets. **test/ is never used for calibration.**",
          "",
          "Why transcript timings and not a VAD: 1:1 mapping to the silver text (segment-level comparison for TO_REVIEW),",
          "every clip fits one Whisper window (no long-form logic enters the comparison), and it is the slicing that",
          "Taccuino's live path really produces. Limits: chunk edges can cut a word (same audio for all candidates);",
          "only stretches where the live ASR produced text are sampled; the mic channel may hold some echo.", ""]
    for split in ("test", "calib"):
        rows = list(csv.DictReader(open(os.path.join(out, "audio", f"{split}.tsv"), encoding="utf-8"), delimiter="\t"))
        dur = lambda ch=None: sum(float(r["dur"]) for r in rows if ch in (None, r["channel"])) / 60  # noqa: E731
        md += [f"## {split}/ - {len(rows)} clips, {dur():.1f} min (L {dur('L'):.1f}, R {dur('R'):.1f})", "",
               "| session | clips | L min | R min | speaker labels |", "|---|---|---|---|---|"]
        sess = {}
        for r in rows:
            v = sess.setdefault(r["session"], [0, 0.0, 0.0, set()])
            v[0] += 1
            v[1 if r["channel"] == "L" else 2] += float(r["dur"]) / 60
            v[3].add(r["speaker"])
        md += [f"| {k} | {v[0]} | {v[1]:.1f} | {v[2]:.1f} | {', '.join(sorted(v[3]))} |" for k, v in sess.items()]
        md.append("")
    md.append("Files: audio/<set>/<session>_<line index>_<L|R>.wav; metadata audio/<set>.tsv; paths audio/<set>.list.")
    with open(os.path.join(out, "SPLIT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
