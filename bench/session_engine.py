"""Which engine produced each test session's original live transcript (turbo or Parakeet), from the data itself.

    python bench/session_engine.py [--parakeet-label E-parakeet-v3-q4]

For every test clip, the raw live ASR text (data/<session>/live.jsonl, the line with the clip's start time, before
Haiku's correction) is compared with (a) our turbo xe output on the same clip (refs/turbo/hyps.jsonl; the live
chunk IS the clip, so a turbo-produced live line should match almost exactly) and (b), if available, the official
output of a Parakeet candidate. Per session: median pairwise WER raw-vs-turbo and raw-vs-parakeet; the engine is
the clearly closer one (smaller median at most 0.75x the other; else "unknown"). Raw live text is never identical
to our output even for turbo (hypothesis: the live path used a vocabulary prompt), hence the relative rule. Writes
bench/refs/session_engine.json (PRIVATE dir; only session ids and numbers). Aggregate numbers only on stdout.
"""
import argparse
import csv
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from normalize import normalize  # noqa: E402

ARENA = os.environ.get("ARENA", os.path.expanduser("~/.cache/taccuino-bench/arena"))
BENCH = os.path.join(ARENA, "bench")


def load_hyps(path):
    return {json.loads(l)["id"]: json.loads(l)["text"] for l in open(path, encoding="utf-8") if l.strip()}


def main():
    import jiwer
    ap = argparse.ArgumentParser()
    ap.add_argument("--parakeet-label", default="E-parakeet-v3-q4")
    a = ap.parse_args()
    turbo = load_hyps(os.path.join(BENCH, "refs", "turbo", "hyps.jsonl"))
    pk = None
    lp = os.path.join(ARENA, "results", a.parakeet_label, "latest.json")
    if os.path.exists(lp):
        r = json.load(open(lp))
        pk = load_hyps(os.path.join(ARENA, "results", a.parakeet_label, r["stamp"], "hyps.jsonl"))
    rows = list(csv.DictReader(open(os.path.join(BENCH, "audio", "test.tsv")), delimiter="\t"))
    live = {}
    per = {}
    for r in rows:
        s = r["session"]
        if s not in live:
            live[s] = [json.loads(l) for l in open(os.path.join(ARENA, "data", s, "live.jsonl"), encoding="utf-8")
                       if l.strip()]
        cand = [l for l in live[s] if abs(l["start"] - float(r["start"])) < 0.05]
        if not cand:
            continue
        raw = normalize(cand[0]["text"])
        if not raw:
            continue
        d = per.setdefault(s, {"turbo": [], "parakeet": []})
        d["turbo"].append(jiwer.wer(raw, normalize(turbo.get(r["id"], "")) or "x"))
        if pk is not None:
            d["parakeet"].append(jiwer.wer(raw, normalize(pk.get(r["id"], "")) or "x"))
    out = {}
    for s, d in sorted(per.items()):
        mt = st.median(d["turbo"])
        mp = st.median(d["parakeet"]) if d["parakeet"] else None
        if mp is None:
            eng = "turbo" if mt < 0.15 else "unknown"
        elif min(mt, mp) / max(mt, mp, 1e-9) < 0.75:   # clearly closer to one of the two
            eng = "turbo" if mt < mp else "parakeet"
        else:
            eng = "unknown"
        out[s] = {"engine": eng, "n": len(d["turbo"]), "raw_vs_turbo_median": round(mt, 3),
                  "raw_vs_parakeet_median": round(mp, 3) if mp is not None else None}
        print(s, out[s])
    json.dump(out, open(os.path.join(BENCH, "refs", "session_engine.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
