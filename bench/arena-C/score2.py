"""Score a hyps.jsonl (or a refs dir of .txt) on calib against turbo refs and against calib silver; counts
not-Italian outputs (bench/langid.is_italian). Aggregate numbers only.

    python score2.py HYPS(.jsonl | dir) SILVER_DIR [--loop-words 300]
"""
import argparse
import json
import os
import sys

import jiwer

ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
sys.path.insert(0, os.path.join(ARENA, "bench"))
from langid import is_italian  # noqa: E402
from normalize import normalize  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("hyps")
ap.add_argument("silver")
ap.add_argument("--loop-words", type=int, default=300)
a = ap.parse_args()
ids = [os.path.splitext(os.path.basename(l.strip()))[0] for l in open(os.path.join(ARENA, "bench/audio/calib.list"))
       if l.strip()]
if os.path.isdir(a.hyps):
    hyps = {i: open(os.path.join(a.hyps, i + ".txt"), encoding="utf-8").read() for i in ids}
else:
    hyps = {}
    for line in open(a.hyps, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            hyps[d["id"]] = d.get("text", "")
turbo_dir = os.path.join(ARENA, "bench/refs/calib")
res = {}
for name, d in (("turbo", turbo_dir), ("silver", a.silver)):
    R, H, Rn, Hn = [], [], [], []
    for i in ids:
        r = normalize(open(os.path.join(d, i + ".txt"), encoding="utf-8").read())
        if not r:
            continue
        h = normalize(hyps.get(i, ""))
        R.append(r); H.append(h)
        tl = len(normalize(open(os.path.join(turbo_dir, i + ".txt"), encoding="utf-8").read()).split())
        if tl <= a.loop_words:  # drop the 2 segments where turbo looped (same ids for both ref sets)
            Rn.append(r); Hn.append(h)
    res[name] = (jiwer.wer(R, H), jiwer.cer(R, H), jiwer.wer(Rn, Hn), jiwer.cer(Rn, Hn), len(R), len(Rn))
notit = sum(1 for i in ids if hyps.get(i, "").strip() and not is_italian(hyps[i]))
empty = sum(1 for i in ids if not hyps.get(i, "").strip())
# segments where turbo's (forced-it) output is not Italian = speech in another language (English) in the meeting
foreign = [i for i in ids if not is_italian(open(os.path.join(turbo_dir, i + ".txt"), encoding="utf-8").read())]
transl = sum(1 for i in foreign if hyps.get(i, "").strip() and is_italian(hyps[i]))
for name, d in (("turbo", turbo_dir), ("silver", a.silver)):
    R, H = [], []
    for i in ids:
        r = normalize(open(os.path.join(d, i + ".txt"), encoding="utf-8").read())
        tl = len(normalize(open(os.path.join(turbo_dir, i + ".txt"), encoding="utf-8").read()).split())
        if r and i not in foreign and tl <= a.loop_words:
            R.append(r); H.append(normalize(hyps.get(i, "")))
    print(f"vs {name}, Italian-speech segments only (no turbo loops, n={len(R)}): WER {jiwer.wer(R, H):.4f} "
          f"CER {jiwer.cer(R, H):.4f}")
print(f"foreign-language segments (turbo output not Italian): {len(foreign)}; of them output in Italian "
      f"(translated by the forced language): {transl}")
for k, (w, c, wn, cn, n, nn) in res.items():
    print(f"vs {k}: WER {w:.4f} CER {c:.4f} (n={n}) | without turbo-loop segs: WER {wn:.4f} CER {cn:.4f} (n={nn})")
print(f"not-Italian outputs: {notit}  empty outputs: {empty}  (of {len(ids)})")
