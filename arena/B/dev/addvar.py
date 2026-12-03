"""Dev helper: add variants to B-dev/candidate.json."""
import json
import sys

p = sys.argv[1]
c = json.load(open(p))
MD = "~/.cache/taccuino-bench/arena/models/"
M8 = "~/.local/share/taccuino/models/whisper-large-v3-turbo-int8-ov"
cpu = ["--enc-device", "CPU", "--dec-device", "CPU", "--drop", "0.02", "--arenas", "1", "--warmup", "--cache", "none"]
S8 = MD + "B-int8-split8"
V = {
    "s8py-cpu": (["--mode", "phased", "--enc-parts", "8", "--model", S8], [S8]),
    "livepy-cpu": (["--mode", "live", "--model", M8], [M8]),
}
for k, (v, mp) in V.items():
    c["variants"][k] = {"cmd": ["infer.py"] + v + cpu, "model_paths": mp, "cache_paths": []}
json.dump(c, open(p, "w"), indent=1)
