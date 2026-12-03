"""Latency of ONE segment processed alone: launch -> text, for any candidate (aggregate numbers only, no text).

    python bench/single_latency.py CANDIDATE_DIR [--variant V] [--n 5] [--repeat 1]

Picks --n test clips spread over the duration range, runs the candidate's command once per clip with a one-line
audio list (a fresh process each time, warm page cache), and reports per clip: wall time launch -> exit,
launch -> first output line, and the gaps between phases ("start-up" = previous PHASE idle, or launch, ->
first PHASE encoder/decoder of the next worker: process exit + start + imports + compile + warm-up).
Takes heavy.lock and checks that the Taccuino daemon is idle, like run.py. Writes
$ARENA/results/<label>/single_latency-<stamp>.json.
"""
import argparse
import csv
import datetime as dt
import json
import os
import re
import statistics as st
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run  # noqa: E402


def one(python, cmd, cdir, wav, outdir, k):
    lst = os.path.join(outdir, f"single{k}.list")
    out = os.path.join(outdir, f"single{k}.jsonl")
    open(lst, "w").write(wav + "\n")
    t0 = time.monotonic()
    p = subprocess.Popen([python, *cmd, "--audio-list", lst, "--out", out], cwd=cdir, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    marks = []
    for line in p.stdout:
        m = re.match(r"^PHASE (\w+)", line.strip())
        if m:
            marks.append((time.monotonic() - t0, m[1]))
    rc = p.wait()
    wall = time.monotonic() - t0
    startups, compute, last_end, inside = [], [], 0.0, False
    for t, m in marks:
        if m in ("encoder", "decoder") and not inside:
            startups.append(round(t - last_end, 3))   # previous worker exit + this worker's start-up
            compute.append([t, None])
            inside = True
        elif m == "idle" and inside:
            compute[-1][1] = t
            last_end, inside = t, False
    ok = rc == 0 and os.path.exists(out) and sum(1 for _ in open(out)) == 1
    return {"rc": rc, "ok": ok, "wall_s": round(wall, 3), "n_phases": len(startups),
            "startup_gaps_s": startups,
            "compute_s": [round(b - a, 3) for a, b in compute if b is not None]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--variant")
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    cdir = os.path.abspath(a.candidate)
    cfg = json.load(open(os.path.join(cdir, "candidate.json")))
    if a.variant:
        cfg = {**cfg, **cfg["variants"][a.variant]}
    label = cfg["name"] + (f"-{a.variant}" if a.variant else "")
    python = os.path.expanduser(cfg.get("python", os.path.join(run.ARENA, ".venv", "bin", "python")))
    rows = sorted(csv.DictReader(open(os.path.join(run.BENCH, "audio", "test.tsv")), delimiter="\t"),
                  key=lambda r: float(r["dur"]))
    pick = [rows[round(i * (len(rows) - 1) / max(a.n - 1, 1))] for i in range(a.n)]
    lock = run.take_lock(True, 4 * 3600)
    run.wait_idle(True)
    outdir = os.path.join(run.ARENA, "results", label, "single-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(outdir, exist_ok=True)
    res = []
    for k, r in enumerate(pick):
        wav = os.path.join(run.BENCH, "audio", "test", r["id"] + ".wav")
        d = one(python, cfg.get("cmd", ["infer.py"]), cdir, wav, outdir, k)
        d["dur_s"] = float(r["dur"])
        res.append(d)
        print(label, d, flush=True)
    walls = [d["wall_s"] for d in res if d["ok"]]
    gaps = [g for d in res if d["ok"] for g in d["startup_gaps_s"]]
    summary = {"label": label, "n": len(res), "ok": len(walls),
               "wall_median_s": round(st.median(walls), 2) if walls else None,
               "wall_max_s": round(max(walls), 2) if walls else None,
               "startup_gap_median_s": round(st.median(gaps), 2) if gaps else None,
               "durations_s": [d["dur_s"] for d in res], "runs": res}
    json.dump(summary, open(os.path.join(outdir, "single_latency.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}))
    lock.close()


if __name__ == "__main__":
    main()
