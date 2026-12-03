"""Aggregate statistics of the arena meetings (no text printed): durations, raw-vs-corrected agreement.

    python data_stats.py [DATA_DIR]
"""
import glob
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textutil import norm_words, wer_counts  # noqa: E402

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/.cache/taccuino-bench/arena/data")


def main():
    durs, cer_bins, n_match, n_lines = [], Counter(), 0, 0
    tot_e = tot_n = 0
    for d in sorted(glob.glob(os.path.join(DATA, "2026-*"))):
        lines = json.load(open(os.path.join(d, "transcript.json")))
        raw = [json.loads(x) for x in open(os.path.join(d, "live.jsonl"))]
        rk = {(round(r["start"], 1), round(r["end"], 1), r["speaker"]): r["text"] for r in raw}
        for ln in lines:
            n_lines += 1
            durs.append(ln["end"] - ln["start"])
            k = (round(ln["start"], 1), round(ln["end"], 1), ln["speaker"])
            if k in rk:
                n_match += 1
                ref, hyp = norm_words(ln["text"]), norm_words(rk[k])
                e, n = wer_counts(ref, hyp)
                tot_e += e
                tot_n += n
                w = e / max(n, 1)
                cer_bins["0" if w == 0 else "<10%" if w < .1 else "<30%" if w < .3 else ">=30%"] += 1
    durs.sort()
    print(f"lines {n_lines}, total {sum(durs)/3600:.2f} h, median {durs[len(durs)//2]:.1f}s, "
          f"<2s {sum(x < 2 for x in durs)}, >30s {sum(x > 30 for x in durs)}")
    print(f"raw matched by timing {n_match}; raw-vs-corrected WER {tot_e/max(tot_n,1):.3f}; per-line bins {dict(cer_bins)}")


if __name__ == "__main__":
    main()
