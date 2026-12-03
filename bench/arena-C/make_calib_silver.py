"""Write calib silver references (transcript.json text of the same segment, as make_split.py does for test/).

    python make_calib_silver.py OUT_DIR      (OUT_DIR must be inside $ARENA: PRIVATE text)
Clip id = <session>_<transcript.json index:04d>_<channel>.
"""
import json
import os
import sys

ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
out = os.path.abspath(sys.argv[1])
assert out.startswith(ARENA), "silver text must stay inside $ARENA"
os.makedirs(out, exist_ok=True)
cache = {}
n = 0
for line in open(os.path.join(ARENA, "bench/audio/calib.list")):
    cid = os.path.splitext(os.path.basename(line.strip()))[0]
    if not cid:
        continue
    sess, idx, _ch = cid.rsplit("_", 2)
    if sess not in cache:
        cache[sess] = json.load(open(os.path.join(ARENA, "data", sess, "transcript.json"), encoding="utf-8"))
    with open(os.path.join(out, cid + ".txt"), "w", encoding="utf-8") as f:
        f.write(cache[sess][int(idx)]["text"].strip() + "\n")
    n += 1
print(n, "silver refs written")
