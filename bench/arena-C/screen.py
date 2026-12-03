"""Quality screening on calib/ only: WhisperPipeline (greedy, <|it|>) on several model dirs, WER/CER vs refs/calib.

    flock $ARENA/heavy.lock python screen.py --device GPU --out DIR model_dir [model_dir ...]

Writes DIR/<model name>.jsonl (transcripts: PRIVATE, keep inside $ARENA) and prints aggregate numbers only.
No memory measurement (use bench/run.py for that).
"""
import argparse
import json
import os
import sys
import time

import soundfile as sf

ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
sys.path.insert(0, os.path.join(ARENA, "bench"))
from run import score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prop", action="append", default=[], help="extra plugin property KEY=VALUE")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import openvino_genai as g
    os.makedirs(a.out, exist_ok=True)
    files = [l.strip() for l in open(os.path.join(ARENA, "bench/audio/calib.list")) if l.strip()]
    if a.limit:
        files = files[:a.limit]
    ids = [os.path.splitext(os.path.basename(f))[0] for f in files]
    audio = [sf.read(f, dtype="float32")[0] for f in files]
    dur = sum(len(x) for x in audio) / 16000
    for m in a.models:
        name = os.path.basename(os.path.normpath(m)) + a.tag
        props = {"GPU_QUEUE_THROTTLE": "LOW", "GPU_HOST_TASK_PRIORITY": "LOW"} if a.device == "GPU" else {}
        for kv in a.prop:
            k, v = kv.split("=", 1)
            props[k] = int(v) if v.lstrip("-").isdigit() else v
        pipe = g.WhisperPipeline(m, a.device, **props)
        cfg = pipe.get_generation_config()
        cfg.task, cfg.language, cfg.num_beams = "transcribe", "<|it|>", 1
        hyp = os.path.join(a.out, f"{name}_{a.device}.jsonl")
        t0 = time.time()
        with open(hyp, "w", encoding="utf-8") as f:
            for i, x in zip(ids, audio):
                r = pipe.generate(x.tolist(), cfg)
                f.write(json.dumps({"id": i, "text": r.texts[0].strip()}, ensure_ascii=False) + "\n")
        rtf = (time.time() - t0) / dur
        del pipe
        s = score(hyp, ids, os.path.join(ARENA, "bench/refs/calib"), a.out)
        os.replace(os.path.join(a.out, "per_segment.tsv"), os.path.join(a.out, f"{name}_{a.device}.tsv"))
        print(f"SCREEN {name} {a.device} WER={s['wer']:.4f} CER={s['cer']:.4f} RTF={rtf:.3f} "
              f"segs={s['segments']} empty_hyps={s['empty_hyps']}", flush=True)


if __name__ == "__main__":
    main()
