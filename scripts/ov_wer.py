"""WER of an OpenVINO Whisper model directory on the Italian FLEURS set (refs.tsv + wav/), with the stock
WhisperPipeline on the GPU (same properties as engines.ASR, no prompt). Writes the hypotheses next to the output.

    python scripts/ov_wer.py MODEL_DIR FLEURS_DIR OUT_PREFIX [N]
"""
import json
import os
import re
import sys
import time
import unicodedata

import numpy as np
import soundfile as sf


def norm(s: str) -> list[str]:
    s = unicodedata.normalize("NFC", s.lower()).replace("’", "'")
    return re.sub(r"[^\w'\s]", " ", s).replace("'", "' ").split()


def edits(a: list, b: list) -> int:
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]


def wer(refs: list[str], hyps: list[str]) -> float:
    e = sum(edits(norm(r), norm(h)) for r, h in zip(refs, hyps))
    return 100.0 * e / sum(len(norm(r)) for r in refs)


def main():
    import openvino_genai as g
    model, d, out = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
    rows = [line.rstrip("\n").split("\t") for line in open(f"{d}/refs.tsv", encoding="utf-8")][:n]
    pipe = g.WhisperPipeline(model, "GPU", CACHE_DIR=out + "_ovcache", GPU_QUEUE_THROTTLE="LOW",
                             GPU_HOST_TASK_PRIORITY="LOW")
    hyps, ts = [], []
    for f, _ in rows:
        x = sf.read(f"{d}/wav/{f}", dtype="float32")[0]
        t = time.time()
        hyps.append(pipe.generate(x.tolist(), language="<|it|>", task="transcribe").texts[0].strip())
        ts.append(time.time() - t)
    open(out + "_hyps.txt", "w", encoding="utf-8").write("\n".join(hyps) + "\n")
    res = {"model": model, "n": len(rows), "wer": round(wer([r for _, r in rows], hyps), 2),
           "mean_s": round(float(np.mean(ts[1:])), 2)}
    print(json.dumps(res))


if __name__ == "__main__":
    main()
