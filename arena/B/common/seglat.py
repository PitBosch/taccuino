"""Per-segment latency and per-phase memory from a run.py result dir (aggregate numbers only, no text).

    python seglat.py RESULTS_DIR

Reads every *.log (timestamped stderr) and its .samples.csv; prints, per run: encoder s/segment (PHASE encoder
-> PHASE decoder), decoder s/segment (PHASE decoder -> PHASE idle), segment latency (encoder -> idle, live mode),
and the peak total (RSS+GPU) per phase.
"""
import csv
import glob
import os
import re
import statistics as st
import sys


def main(d):
    for log in sorted(glob.glob(os.path.join(d, "*.log"))):
        marks = []
        for line in open(log, encoding="utf-8", errors="replace"):
            m = re.match(r"^\s*([\d.]+) PHASE (\w+)", line)
            if m:
                marks.append((float(m[1]), m[2]))
        enc, dec = [], []
        for (t0, a), (t1, b) in zip(marks, marks[1:]):
            if a == "encoder" and b in ("decoder", "idle"):
                enc.append(t1 - t0)
            if a == "decoder" and b == "idle":
                dec.append(t1 - t0)
        seg = []
        last_enc = None
        for t, m in marks:
            if m == "encoder":
                last_enc = t
            elif m == "idle" and last_enc is not None:
                seg.append(t - last_enc)
                last_enc = None
        peaks = {}
        sp = log + ".samples.csv"
        if os.path.exists(sp):
            for r in csv.DictReader(open(sp)):
                tot = float(r["rss_mb"]) + float(r["gpu_mb"])
                k = r["phase"]
                if tot > peaks.get(k, (0, 0, 0))[0]:
                    peaks[k] = (tot, float(r["rss_mb"]), float(r["gpu_mb"]))
        f = lambda v: f"{st.median(v):.2f}/{max(v):.2f}" if v else "-"  # noqa: E731
        print(os.path.basename(log), f"n_enc={len(enc)} enc_s(med/max)={f(enc)} dec_s={f(dec)} seg_s={f(seg)}")
        for k, (t, r, g) in sorted(peaks.items()):
            print(f"   {k:8s} peak total {t:6.0f}  rss {r:6.0f}  gpu {g:6.0f}")


if __name__ == "__main__":
    main(sys.argv[1])
