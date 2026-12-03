"""WER/CER of a results dir with and without the calib references that are turbo repetition loops
(refs longer than --max-words words). Aggregate numbers only.

    python rescore.py RESULTS_DIR [--set calib] [--max-words 300]
"""
import argparse
import json
import os
import sys

ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
sys.path.insert(0, os.path.join(ARENA, "bench"))
from normalize import normalize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--set", default="calib")
    ap.add_argument("--max-words", type=int, default=300)
    a = ap.parse_args()
    import jiwer
    refdir = os.path.join(ARENA, "bench", "refs", a.set)
    for d in a.dirs:
        hyps = {}
        for line in open(os.path.join(d, "hyps.jsonl"), encoding="utf-8"):
            if line.strip():
                j = json.loads(line)
                hyps[j["id"]] = j.get("text", "")
        out = {}
        for tag, keep in (("all", lambda r: True), ("noloop", lambda r: len(r.split()) <= a.max_words)):
            R, H = [], []
            for i, h in hyps.items():
                p = os.path.join(refdir, i + ".txt")
                r = normalize(open(p, encoding="utf-8").read()) if os.path.exists(p) else ""
                if r and keep(r):
                    R.append(r)
                    H.append(normalize(h))
            o = jiwer.process_words(R, H)
            out[tag] = f"WER {o.wer * 100:.2f}% CER {jiwer.cer(R, H) * 100:.2f}% n={len(R)}"
        print(d.rstrip("/").split("/")[-2], "|", out["all"], "|", "without loop refs:", out["noloop"])


if __name__ == "__main__":
    main()
