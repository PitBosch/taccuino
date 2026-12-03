"""Write $ARENA/candidates/<name>/ for a challenger-A model: candidate.json + copies of infer.py/export.py.

    python make_candidate.py NAME MODEL_DIR "notes" [extra infer args ...]

Default runtime: CPU, ENABLE_MMAP on, no CACHE_DIR, mmapped weight pages dropped every 20 ms (--drop-period),
warm-up inference before PHASE ready, mallopt arenas 1 + malloc_trim. Variant "gpu": same model on GPU.
"""
import json
import os
import shutil
import sys

ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
HERE = os.path.dirname(os.path.abspath(__file__))

name, model, notes = sys.argv[1:4]
extra = sys.argv[4:]
d = os.path.join(ARENA, "candidates", name)
os.makedirs(d, exist_ok=True)
for f in ("infer.py", "export.py"):
    shutil.copy(os.path.join(HERE, f), d)
model = os.path.abspath(os.path.expanduser(model))
cpu = ["infer.py", "--model", model, "--device", "CPU", "--mmap", "1", "--drop-period", "0.02",
       "--warmup", "--arenas", "1", "--trim"] + extra
cand = {
    "name": name, "author": "A", "notes": notes,
    "cmd": cpu,
    "model_paths": [model],
    "cache_paths": [],
    "variants": {
        "nodrop": {"cmd": ["infer.py", "--model", model, "--device", "CPU"] + extra,
                   "notes": "same model, plain WhisperPipeline on CPU (no page dropping, no warm-up)"},
        "gpu": {"cmd": ["infer.py", "--model", model, "--device", "GPU", "--cache", "ov_cache/GPU"],
                "model_paths": [model, "ov_cache"], "cache_paths": ["ov_cache/GPU"],
                "notes": "same model on the iGPU (reference)"},
    },
}
json.dump(cand, open(os.path.join(d, "candidate.json"), "w"), indent=1)
print(d)
