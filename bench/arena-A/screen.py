"""Quick screening of a model on calib/: run infer.py (CPU, page dropping) once over calib.list, score vs refs/calib.

    flock $ARENA/heavy.lock $ARENA/.venv/bin/python screen.py NAME MODEL_DIR [extra infer args]

Prints only aggregates (WER/CER, error counts of the worst segments by id, max RSS, wall time); transcripts stay
in $ARENA/results/A-screen/NAME/ (private).
"""
import json
import os
import subprocess
import sys
import time

ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
sys.path.insert(0, os.path.join(ARENA, "bench"))
from run import score  # noqa: E402

name, model = sys.argv[1:3]
extra = sys.argv[3:]
out = os.path.join(ARENA, "results", "A-screen", name)
os.makedirs(out, exist_ok=True)
lst = os.path.join(ARENA, "bench/audio/calib.list")
cmd = ["/usr/bin/time", "-f", "MAXRSS %M", os.path.join(ARENA, ".venv/bin/python"),
       os.path.join(os.path.dirname(os.path.abspath(__file__)), "infer.py"),
       "--audio-list", lst, "--out", os.path.join(out, "hyps.jsonl"), "--model", model,
       "--device", "CPU", "--mmap", "1", "--drop-period", "0.02", "--warmup", "--arenas", "1", "--trim"] + extra
t = time.time()
p = subprocess.run(cmd, capture_output=True, text=True)
wall = time.time() - t
open(os.path.join(out, "stderr.log"), "w").write(p.stderr)
maxrss = [l for l in p.stderr.splitlines() if l.startswith("MAXRSS")]
ready = [l for l in p.stderr.splitlines() if l.startswith("MEM ready")]
ids = [os.path.splitext(os.path.basename(l.strip()))[0] for l in open(lst) if l.strip()]
s = score(os.path.join(out, "hyps.jsonl"), ids, os.path.join(ARENA, "bench/refs/calib"), out)
rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(out, "per_segment.tsv"), encoding="utf-8")][1:]
worst = sorted(((int(r[4]), r[0]) for r in rows if r[4]), reverse=True)[:5]
audio = sum(os.path.getsize(l.strip()) - 44 for l in open(lst) if l.strip()) / 32000
res = {"name": name, "rc": p.returncode, "wer": s["wer"], "cer": s["cer"], "sub": s["sub"], "del": s["del"],
       "ins": s["ins"], "maxrss_mb": int(maxrss[-1].split()[1]) // 1024 if maxrss else None,
       "wall_s": round(wall, 1), "rtf_incl_load": round(wall / audio, 3), "worst": worst, "extra": extra}
print(json.dumps(res))
with open(os.path.join(ARENA, "results", "A-screen", "screen.jsonl"), "a") as f:
    f.write(json.dumps(res) + "\n")
