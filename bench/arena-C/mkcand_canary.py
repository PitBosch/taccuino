"""Create/refresh candidates/E-canary-1b-v2-<quant>/ (candidate.json + copies of the scripts and the binding).

    python mkcand_canary.py Q4_K_M|Q8_0
"""
import json
import os
import shutil
import sys

A = os.path.expanduser("~/.cache/taccuino-bench/arena")
S = os.path.dirname(os.path.abspath(__file__))
E = A + "/candidates/E-work"
quant = sys.argv[1] if len(sys.argv) > 1 else "Q4_K_M"
snap = os.path.expanduser("~/.cache/huggingface/hub/models--handy-computer--canary-1b-v2-gguf/snapshots/"
                          "692af661b140183b60e44f55ad03c59e1e77d078")
M = f"{snap}/canary-1b-v2-{quant}.gguf"
d = f"{A}/candidates/E-canary-1b-v2-{quant.lower().replace('_', '')}"
os.makedirs(d, exist_ok=True)
shutil.copy(f"{S}/infer_canary.py", f"{d}/infer.py")
for f in ["build_transcribe.sh", "score2.py", "make_calib_silver.py", "crun.py"]:
    shutil.copy(f"{S}/{f}", d)
for f in ["README_canary.md", "log_canary.md"]:
    if os.path.exists(f"{S}/{f}"):
        shutil.copy(f"{S}/{f}", f"{d}/{f.replace('_canary', '')}")
if not os.path.isdir(f"{d}/binding/transcribe_cpp"):
    shutil.copytree(f"{E}/transcribe.cpp/bindings/python/src/transcribe_cpp", f"{d}/binding/transcribe_cpp")
LIB = f"{E}/build/src/libtranscribe.so"
base = ["infer.py", "--model", M, "--lib", LIB, "--binding", "binding", "--threads", "4", "--warmup", "--trim"]
cfg = {"name": os.path.basename(d), "author": "C", "mode": "live",
       "notes": f"EXHIBITION: nvidia/canary-1b-v2 {quant} GGUF via transcribe.cpp 9284cbb, CPU 4 threads, "
                "language forced it, task transcribe, weights mmapped",
       "cmd": base, "model_paths": [M, f"{E}/build"], "cache_paths": [],
       "variants": {
           "drop": {"cmd": base + ["--drop-period", "0.02"],
                    "notes": "same + madvise(DONTNEED) of the mmapped GGUF every 20 ms (no-patch weight 'streaming')"},
           "nommap": {"cmd": base + ["--no-mmap"], "notes": "weights copied into anonymous memory"},
       }}
json.dump(cfg, open(f"{d}/candidate.json", "w"), indent=1)
print(d)
