"""Aggregate error analysis of an arena result dir (no text printed): worst segments, deletions, empty hyps,
WER vs silver computed from transcript.json, wrong-language heuristic.

    python analyze_run.py RESULT_DIR [--set calib|test] [--top 15]
"""
import argparse
import csv
import json
import os
import sys

ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
sys.path.insert(0, os.path.join(ARENA, "bench"))
from normalize import normalize  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textutil import edit_distance  # noqa: E402

IT_STOP = set("di e il la che non per un una è sono in a da con del della le lo gli si ma come anche questo quello "
              "però perché allora quindi cioè poi già ci mi ti vi ne".split())
EN_STOP = set("the and of to is that it in for this we you be on with are have not but so as at do can will "
              "what there they".split())


def lang(words):
    it = sum(w in IT_STOP for w in words)
    en = sum(w in EN_STOP for w in words)
    if it + en < 2:
        return "?"
    return "it" if it >= en else "en"


def silver_text(seg_id, data=os.path.join(ARENA, "data")):
    sess = "_".join(seg_id.split("_")[:2])
    idx = int(seg_id.split("_")[2])
    lines = json.load(open(os.path.join(data, sess, "transcript.json"), encoding="utf-8"))
    return lines[idx]["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--set", default="calib")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    meta = {r["id"]: r for r in csv.DictReader(open(os.path.join(ARENA, "bench/audio", a.set + ".tsv")), delimiter="\t")}
    hyps = {}
    for x in open(os.path.join(a.result, "hyps.jsonl"), encoding="utf-8"):
        r = json.loads(x)
        hyps[r["id"]] = r["text"]
    E = N = Es = Ns = 0
    rows = []
    lang_mismatch = 0
    for sid, m in meta.items():
        ref = normalize(open(os.path.join(ARENA, "bench/refs", a.set if a.set != "test" else "", sid + ".txt").replace("//", "/"),
                             encoding="utf-8").read()).split() if os.path.exists(
            os.path.join(ARENA, "bench/refs", a.set if a.set != "test" else "", sid + ".txt").replace("//", "/")) else []
        sil = normalize(silver_text(sid)).split()
        hyp = normalize(hyps.get(sid, "")).split()
        e = edit_distance(ref, hyp)
        es = edit_distance(sil, hyp)
        E += e
        N += len(ref)
        Es += es
        Ns += len(sil)
        lr, lh = lang(sil), lang(hyp)
        if lr != "?" and lh != "?" and lr != lh:
            lang_mismatch += 1
        rows.append((sid, m, len(ref), len(sil), len(hyp), e, es, lr, lh))
    print(f"segments {len(rows)}  WER vs turbo {E / max(N, 1):.4f}  WER vs silver {Es / max(Ns, 1):.4f}  "
          f"empty hyps {sum(r[4] == 0 for r in rows)}  language mismatches (silver vs hyp) {lang_mismatch}  "
          f"silver langs it/en/? {sum(r[7] == 'it' for r in rows)}/{sum(r[7] == 'en' for r in rows)}/{sum(r[7] == '?' for r in rows)}")
    big = [r for r in rows if r[6] > 100]
    print(f"catastrophic vs silver (>100 err): {len(big)}; WER vs silver excl. them "
          f"{(Es - sum(r[6] for r in big)) / max(Ns - sum(r[3] for r in big), 1):.4f}")
    short = [r for r in rows if r[4] < 0.5 * r[3]]
    print(f"hyp shorter than half the silver: {len(short)} segments, channels "
          f"L {sum(r[1]['channel'] == 'L' for r in short)} R {sum(r[1]['channel'] == 'R' for r in short)}")
    rows.sort(key=lambda r: -r[6])
    print("worst vs silver: id-tail dur ch rms | ref silver hyp words | err_turbo err_silver | lang silver/hyp")
    for r in rows[:a.top]:
        sid, m = r[0], r[1]
        print(f"  {sid[-8:]} {m['dur']:>5} {m['channel']} {m['rms_dbfs']:>6} | {r[2]:>4} {r[3]:>4} {r[4]:>4} | "
              f"{r[5]:>4} {r[6]:>4} | {r[7]}/{r[8]}")


if __name__ == "__main__":
    main()
