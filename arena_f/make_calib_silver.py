"""Write calib silver refs (transcript.json text of each calib clip) into a PRIVATE dir inside the arena.
Same mapping as bench/make_split.py (clip id = <session>_<line i:04d>_<channel>). Prints counts only."""
import csv, json, os, sys
ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
out = os.path.join(ARENA, "results", "F-local", "silver_calib")
os.makedirs(out, exist_ok=True)
rows = list(csv.DictReader(open(os.path.join(ARENA, "bench/audio/calib.tsv")), delimiter="\t"))
cache, n = {}, 0
for r in rows:
    s = r["session"]
    if s not in cache:
        cache[s] = dict(enumerate(json.load(open(os.path.join(ARENA, "data", s, "transcript.json"), encoding="utf-8"))))
    i = int(r["id"].split("_")[-2])
    l = cache[s].get(i)
    if l is None:
        continue
    open(os.path.join(out, r["id"] + ".txt"), "w", encoding="utf-8").write(l["text"].strip() + "\n")
    n += 1
print(f"wrote {n}/{len(rows)} calib silver refs")
