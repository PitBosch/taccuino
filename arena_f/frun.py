"""Challenger F orientation runner (not official): bench/run.py's run_once()/score() under a BLOCKING flock
(start it as `flock $ARENA/heavy.lock python frun.py ...`; it never takes the lock itself).

    flock $ARENA/heavy.lock $ARENA/.venv/bin/python frun.py CANDIDATE_DIR VARIANT[,VARIANT] [--limit N] [--skip K]

VARIANT "main" = top-level cmd. Scores vs bench/refs/calib (turbo) and vs results/F-local/silver_calib (made by
make_calib_silver.py). Results (PRIVATE): results/F-local/<variant>/<stamp>/. Prints aggregate numbers only.
"""
import argparse
import datetime as dt
import json
import os
import re
import statistics as st
import sys

ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
sys.path.insert(0, os.path.join(ARENA, "bench"))
import run as R  # noqa: E402


def seglat(log):
    marks = []
    for line in open(log, encoding="utf-8", errors="replace"):
        m = re.match(r"^\s*([\d.]+) PHASE (\w+)", line)
        if m:
            marks.append((float(m[1]), m[2]))
    seg, last = [], None
    for t, m in marks:
        if m == "encoder":
            last = t
        elif m == "idle" and last is not None:
            seg.append(t - last)
            last = None
    return seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("variants")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0)
    a = ap.parse_args()
    ok, stt = R.daemon_state()
    if not ok:
        sys.exit(f"daemon busy: {stt}")
    cdir = os.path.abspath(a.cand)
    cfg = json.load(open(os.path.join(cdir, "candidate.json")))
    files = [l.strip() for l in open(os.path.join(R.BENCH, "audio", "calib.list")) if l.strip()]
    files = files[a.skip:a.skip + a.limit] if a.limit else files[a.skip:]
    ids = [os.path.splitext(os.path.basename(f))[0] for f in files]
    dur = sum(R.sf.info(f).duration for f in files)
    for v in a.variants.split(","):
        vc = dict(cfg)
        if v != "main":
            vc.update(cfg["variants"][v])
        python = os.path.expanduser(vc.get("python", os.path.join(ARENA, ".venv/bin/python")))
        out = os.path.join(ARENA, "results", "F-local", v, dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
        os.makedirs(out)
        lst = os.path.join(out, "list.txt")
        open(lst, "w").write("\n".join(files) + "\n")
        hyp = os.path.join(out, "hyps.jsonl")
        res = R.run_once(python, vc["cmd"], cdir, lst, hyp, os.path.join(out, "warm.log"))
        res["audio_s"] = round(dur, 1)
        res["rtf"] = round(res["transcribe_s"] / dur, 3) if res.get("transcribe_s") else None
        res["score"] = R.score(hyp, ids, os.path.join(R.BENCH, "refs", "calib"), out)
        sd = os.path.join(out, "silver")
        os.makedirs(sd)
        res["score_vs_silver"] = R.score(hyp, ids, os.path.join(ARENA, "results", "F-local", "silver_calib"), sd)
        seg = seglat(os.path.join(out, "warm.log"))
        res["seg_median"] = round(st.median(seg), 3) if seg else None
        res["seg_p95"] = round(sorted(seg)[int(0.95 * (len(seg) - 1))], 3) if seg else None
        json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
        sc, sv = res["score"], res["score_vs_silver"]
        print(f"=== {v} n={len(files)} rc={res['returncode']} peak total {res['peak_total_mb']} rss {res['peak_rss_mb']}"
              f" | load {res['load_peak_total_mb']} enc {res['encoder_peak_total_mb']} dec {res['decoder_peak_total_mb']}"
              f" | load_s {res['load_s']} rtf {res['rtf']} seg med/p95 {res['seg_median']}/{res['seg_p95']}"
              f" | WER {sc['wer']} excl {sc['wer_excl_catastrophic']} ({sc['catastrophic_segments']}) CER {sc['cer']}"
              f" | silver WER {sv['wer']} excl {sv['wer_excl_catastrophic']} | empty {sc['empty_hyps']}"
              f" | {out}", flush=True)
        os.system(f"grep -hE 'F-STATS|Traceback|Error' {out}/warm.log | head -5")


if __name__ == "__main__":
    main()
