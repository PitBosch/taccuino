"""Provisional references for the test set and the list of segments worth correcting by hand.

    flock $ARENA/heavy.lock python bench/make_refs.py transcribe [--set test|calib]
    python bench/make_refs.py review

The benchmark is whisper-large-v3-turbo as Taccuino runs it (profile xe: OpenVINO/whisper-large-v3-turbo-int8-ov,
GPU, greedy, language it): the user's decision. So the provisional reference IS the turbo output, and WER
measures how far a candidate is from turbo; hand corrections (CORRECTED.txt) make it closer to the truth.

transcribe: the installed turbo int8 model (GPU, greedy, language it) on <set>.list
            -> refs/turbo/hyps.jsonl, and refs/<id>.txt (the provisional reference) for every id that
            does not have a hand correction yet (ids listed in refs/CORRECTED.txt are never overwritten).
            With --set calib: refs/calib/<id>.txt (turbo output, unreviewed), for orientation on calib/.
review:     compares turbo with refs/silver/<id>.txt (transcript.json = live ASR corrected by Haiku) and writes
            refs/TO_REVIEW.md: segments with empty output, likely hallucinations, or large disagreement.
Everything it writes stays in $ARENA (private): never commit it.
"""
import argparse
import collections
import csv
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from normalize import normalize  # noqa: E402

ARENA = os.environ.get("ARENA", os.path.expanduser("~/.cache/taccuino-bench/arena"))
BENCH = os.path.join(ARENA, "bench")
REFS = os.path.join(BENCH, "refs")
DISAGREE = 0.30          # pairwise WER (turbo vs silver) above which a segment is listed
HALLU_PHRASES = ("sottotitoli", "amara.org", "grazie per la visione", "iscriviti", "grazie a tutti per la visione",
                 "qtss", "a cura di")


def corrected() -> set:
    p = os.path.join(REFS, "CORRECTED.txt")
    return {l.strip() for l in open(p)} if os.path.exists(p) else set()


def transcribe(a):
    refs = REFS if a.set == "test" else os.path.join(REFS, a.set)
    os.makedirs(os.path.join(refs, "turbo"), exist_ok=True)
    out = os.path.join(refs, "turbo", "hyps.jsonl")
    subprocess.run([sys.executable, os.path.join(HERE, "whisper_ov_infer.py"), "--audio-list",
                    os.path.join(BENCH, "audio", f"{a.set}.list"), "--out", out, "--model", a.model,
                    "--device", a.device, "--beams", str(a.beams), "--cache", os.path.join(ARENA, "models", "ov_cache_refs")],
                   check=True)
    keep = corrected()
    n = 0
    for line in open(out, encoding="utf-8"):
        d = json.loads(line)
        if d["id"] in keep:
            continue
        with open(os.path.join(refs, d["id"] + ".txt"), "w", encoding="utf-8") as f:
            f.write(d["text"].strip() + "\n")
        n += 1
    print(f"{n} provisional references written, {len(keep)} hand-corrected kept")


def hallu_reasons(text: str, dur: float) -> list[str]:
    r = []
    t = normalize(text)
    w = t.split()
    if any(p in text.lower() for p in HALLU_PHRASES):
        r.append("typical hallucination phrase")
    if w:
        run = best = 1
        for x, y in zip(w, w[1:]):
            run = run + 1 if x == y else 1
            best = max(best, run)
        if best >= 4:
            r.append(f"word repeated {best}x")
        tri = collections.Counter(zip(w, w[1:], w[2:]))
        if tri and tri.most_common(1)[0][1] >= 3:
            r.append(f"trigram repeated {tri.most_common(1)[0][1]}x")
        wps = len(w) / max(dur, 0.1)
        if wps > 5:
            r.append(f"{wps:.1f} words/s (too many)")
    return r


def severe_loop(text: str, dur: float) -> bool:
    """A real repetition loop (not an emphatic "no no no"): >= 8 identical words in a row or > 6 words/s."""
    w = normalize(text).split()
    run = best = 1
    for x, y in zip(w, w[1:]):
        run = run + 1 if x == y else 1
        best = max(best, run)
    return bool(w) and (best >= 8 or len(w) / max(dur, 0.1) > 6)


def review(a):
    import jiwer
    meta = {r["id"]: r for r in csv.DictReader(open(os.path.join(BENCH, "audio", "test.tsv")), delimiter="\t")}
    hyps = {}
    for line in open(os.path.join(REFS, "turbo", "hyps.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        hyps[d["id"]] = d["text"].strip()
    rows, stats, substituted = [], collections.Counter(), []
    for i, m in meta.items():
        silver = open(os.path.join(REFS, "silver", i + ".txt"), encoding="utf-8").read().strip()
        lv3 = hyps.get(i, "")
        ns, nl = normalize(silver), normalize(lv3)
        reasons = []
        if not nl:
            reasons.append("turbo empty")
        if not ns:
            reasons.append("transcript.json empty")
        reasons += ["turbo: " + x for x in hallu_reasons(lv3, float(m["dur"]))]
        reasons += ["transcript.json: " + x for x in hallu_reasons(silver, float(m["dur"]))]
        if severe_loop(lv3, float(m["dur"])) and ns and not severe_loop(silver, float(m["dur"])) \
                and i not in corrected():
            # a turbo repetition loop must not become the reference (a candidate without the loop would pay
            # hundreds of "errors"): provisionally use the transcript.json text for this segment
            with open(os.path.join(REFS, i + ".txt"), "w", encoding="utf-8") as f:
                f.write(silver + "\n")
            substituted.append(i)
            reasons.append("REFERENCE = transcript.json text (turbo repetition loop)")
        wer = jiwer.wer(ns, nl) if ns and nl else 1.0
        if wer > DISAGREE:
            reasons.append(f"disagreement WER {wer:.2f}")
        stats["all"] += 1
        if reasons:
            stats["listed"] += 1
            rows.append((wer, i, m, reasons, lv3, silver))
    rows.sort(key=lambda x: -x[0])
    with open(os.path.join(REFS, "SUBSTITUTED.txt"), "w") as f:
        f.write("".join(x + "\n" for x in substituted))
    keep = corrected()
    with open(os.path.join(REFS, "TO_REVIEW.md"), "w", encoding="utf-8") as f:
        f.write(f"""# Test references to review by hand (PRIVATE: never commit or share)

{stats['listed']} of {stats['all']} test segments are listed, worst disagreement first.
Provisional reference = whisper-large-v3-turbo int8 as Taccuino runs it (profile xe: GPU, greedy, language it),
file `refs/<id>.txt`. The other column is transcript.json (the live transcript, corrected by Haiku): it starts
from the same kind of model, so agreement does not prove correctness; disagreement points at segments to check.

Listed when: either text is empty; a hallucination pattern (repeated word/trigram, typical subtitle phrases,
> 5 words/s); or pairwise WER (after bench/normalize.py) > {DISAGREE:.2f}.

Segments where turbo fell into a repetition loop (>= 8 identical words in a row or > 6 words/s) got the
transcript.json text as provisional reference instead (listed in `refs/SUBSTITUTED.txt`, marked below).

How to correct: listen to `audio/test/<id>.wav`, write the exact words in `refs/<id>.txt` (verbatim, no
paraphrase; fillers may be omitted, they are normalized away), then add `<id>` on its own line to
`refs/CORRECTED.txt` so the file is never regenerated. Already corrected: {len(keep)}.

""")
        for wer, i, m, reasons, lv3, silver in rows:
            f.write(f"## {i}{'  (corrected)' if i in keep else ''}\n\n"
                    f"{m['dur']} s, channel {m['channel']} ({'microphone' if m['channel'] == 'L' else 'system audio'}), "
                    f"{m['rms_dbfs']} dBFS — {'; '.join(reasons)}\n\n"
                    f"| turbo int8 (provisional ref) | transcript.json (silver) |\n|---|---|\n"
                    f"| {lv3.replace('|', '/') or '*(empty)*'} | {silver.replace('|', '/') or '*(empty)*'} |\n\n")
    print(f"TO_REVIEW.md: {stats['listed']} / {stats['all']} segments; reference substituted: {substituted}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("transcribe")
    t.add_argument("--model", default=os.path.expanduser("~/.local/share/taccuino/models/whisper-large-v3-turbo-int8-ov"))
    t.add_argument("--beams", type=int, default=1)
    t.add_argument("--device", default="GPU")
    t.add_argument("--set", default="test", help="test (refs/<id>.txt) or calib (refs/calib/<id>.txt, orientation only)")
    sub.add_parser("review")
    a = ap.parse_args()
    transcribe(a) if a.cmd == "transcribe" else review(a)


if __name__ == "__main__":
    main()
