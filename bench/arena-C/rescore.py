"""WER/CER on calib with and without the reference segments where turbo itself looped (refs > LOOP words).

    python rescore.py RESULT_DIR [--loop-words 300]
Reads RESULT_DIR/per_segment.tsv (bench/run.py format); prints aggregate numbers only.
"""
import argparse
import csv
import os
import sys

import jiwer

csv.field_size_limit(sys.maxsize)
ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--loop-words", type=int, default=300)
a = ap.parse_args()
rows = [r for r in csv.DictReader(open(os.path.join(a.dir, "per_segment.tsv"), encoding="utf-8"), delimiter="\t")
        if r["ref_norm"]]
for label, sel in (("all", rows), ("no-loop-refs", [r for r in rows if len(r["ref_norm"].split()) <= a.loop_words])):
    R = [r["ref_norm"] for r in sel]
    H = [r["hyp_norm"] for r in sel]
    print(f"{label}: segs={len(sel)} WER={jiwer.wer(R, H):.4f} CER={jiwer.cer(R, H):.4f}")
