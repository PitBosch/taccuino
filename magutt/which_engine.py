"""Per session: is the raw live ASR (live.jsonl) closer to turbo (arena refs) or to Parakeet (a hyps.jsonl)?
Also WER of turbo refs vs silver per session. Aggregates only.

    python which_engine.py PARAKEET_RESULT_DIR --set calib
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
sys.path.insert(0, os.path.join(ARENA, "bench"))
from normalize import normalize  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textutil import edit_distance  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--set", default="calib")
    a = ap.parse_args()
    hyps = {json.loads(x)["id"]: json.loads(x)["text"] for x in open(os.path.join(a.result, "hyps.jsonl"))}
    acc = defaultdict(lambda: [0, 0, 0, 0, 0, 0])  # raw-vs-turbo e, raw-vs-parakeet e, raw n, turbo-vs-silver e, silver n, matched
    refdir = os.path.join(ARENA, "bench/refs", "calib" if a.set == "calib" else "")
    for m in csv.DictReader(open(os.path.join(ARENA, "bench/audio", a.set + ".tsv")), delimiter="\t"):
        sess, idx = m["session"], int(m["id"].split("_")[2])
        lines = json.load(open(os.path.join(ARENA, "data", sess, "transcript.json")))
        ln = lines[idx]
        raw = None
        for x in open(os.path.join(ARENA, "data", sess, "live.jsonl")):
            r = json.loads(x)
            if abs(r["start"] - ln["start"]) < 0.05 and abs(r["end"] - ln["end"]) < 0.05 and r["speaker"] == ln["speaker"]:
                raw = r["text"]
                break
        turbo = normalize(open(os.path.join(refdir, m["id"] + ".txt")).read()).split()
        sil = normalize(ln["text"]).split()
        s = acc[sess]
        s[3] += edit_distance(sil, turbo)
        s[4] += len(sil)
        if raw is None:
            continue
        rw = normalize(raw).split()
        s[0] += edit_distance(rw, turbo)
        s[1] += edit_distance(rw, normalize(hyps.get(m["id"], "")).split())
        s[2] += len(rw)
        s[5] += 1
    print("session            raw~turbo raw~parakeet  turbo-vs-silver  matched")
    for sess, s in sorted(acc.items()):
        print(f"{sess}   {s[0] / max(s[2], 1):.3f}     {s[1] / max(s[2], 1):.3f}       {s[3] / max(s[4], 1):.3f}       {s[5]}")


if __name__ == "__main__":
    main()
