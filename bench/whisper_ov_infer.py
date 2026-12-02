"""Reference inference script (bench interface) for openvino_genai.WhisperPipeline.

    python whisper_ov_infer.py --audio-list LIST --out OUT.jsonl --model DIR [--device GPU|CPU] [--beams 1]
                               [--cache DIR|none]

Same settings as Taccuino's engines.ASR: task transcribe, language <|it|>, CACHE_DIR, on GPU
GPU_QUEUE_THROTTLE=LOW and GPU_HOST_TASK_PRIORITY=LOW, greedy (num_beams 1) unless --beams is given.
Phase markers on stderr: PHASE ready, then per file PHASE encoder (before generate) and PHASE decoder (first
streamed token, i.e. after the encoder and the first decoder step; with --beams > 1 no streamer is used, so there
is no decoder marker), PHASE idle.
"""
import argparse
import json
import os
import sys

import soundfile as sf


def mark(s):
    print(s, file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--cache", default=None,
                    help="CACHE_DIR (default: <model>/../ov_cache/<name>_<device>); 'none' = no cache")
    a = ap.parse_args()

    import openvino_genai as g
    model = os.path.abspath(os.path.expanduser(a.model))
    props = {}
    if a.cache != "none":
        cache = a.cache or os.path.join(os.path.dirname(model), "ov_cache",
                                        f"{os.path.basename(os.path.normpath(model))}_{a.device}")
        os.makedirs(cache, exist_ok=True)
        props["CACHE_DIR"] = cache
    if a.device.startswith("GPU"):
        props.update(GPU_QUEUE_THROTTLE="LOW", GPU_HOST_TASK_PRIORITY="LOW")
    pipe = g.WhisperPipeline(model, a.device, **props)
    cfg = pipe.get_generation_config()
    cfg.task = "transcribe"
    cfg.language = "<|it|>"
    cfg.num_beams = a.beams
    cfg.num_return_sequences = 1
    mark("PHASE ready")

    files = [l.strip() for l in open(a.audio_list) if l.strip()]
    with open(a.out, "w", encoding="utf-8") as out:
        for f in files:
            x, sr = sf.read(f, dtype="float32")
            assert sr == 16000, f
            first = [True]

            def streamer(_sub):
                if first[0]:
                    first[0] = False
                    mark("PHASE decoder")
                return g.StreamingStatus.RUNNING

            mark("PHASE encoder")
            if a.beams > 1:
                res = pipe.generate(x.tolist(), cfg)
            else:
                res = pipe.generate(x.tolist(), cfg, streamer=streamer)
            text = res.texts[0].strip() if res.texts else ""
            mark("PHASE idle")
            out.write(json.dumps({"id": os.path.splitext(os.path.basename(f))[0], "text": text},
                                 ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
