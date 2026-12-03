"""Dev helper: add CPU variants to B-dev/candidate.json."""
import json
import sys

p = sys.argv[1]
c = json.load(open(p))
base = ["infer.py", "--mode", "twophase", "--enc-device", "CPU", "--dec-device", "CPU", "--drop", "0.02",
        "--arenas", "1", "--warmup", "--cache", "none"]
for name, model in [("e4d8", "~/.cache/taccuino-bench/arena/models/A-e4-d8")]:
    c["variants"][f"{name}-tp-cpu"] = {"cmd": base + ["--model", model], "model_paths": [model], "cache_paths": []}
    live = ["live" if x == "twophase" else x for x in base]
    c["variants"][f"{name}-live-cpu"] = {"cmd": live + ["--model", model], "model_paths": [model], "cache_paths": []}
json.dump(c, open(p, "w"), indent=1)
