"""Aggregate-only view of a per_segment.tsv: WER, and WER without catastrophic segments (> N errors, i.e. loops or
truncations on either side). Prints no text.

    python robust_wer.py PER_SEGMENT.tsv [...] [--cut 50]
"""
import sys

cut = 50
args = sys.argv[1:]
if "--cut" in args:
    i = args.index("--cut")
    cut = int(args[i + 1])
    del args[i:i + 2]
for p in args:
    rows = [l.rstrip("\n").split("\t") for l in open(p, encoding="utf-8")][1:]
    rows = [r for r in rows if len(r) >= 5 and r[4] != ""]
    n = sum(len(r[1].split()) for r in rows)
    e = sum(int(r[4]) for r in rows)
    cat = [r for r in rows if int(r[4]) > cut]
    n2 = n - sum(len(r[1].split()) for r in cat)
    e2 = e - sum(int(r[4]) for r in cat)
    print(f"{p}: WER {100*e/n:.2f}% | catastrophic(>{cut} err) {len(cat)} "
          f"[{', '.join(r[0][-12:] + ':' + r[4] for r in cat)}] | WER excl {100*e2/n2:.2f}%")
