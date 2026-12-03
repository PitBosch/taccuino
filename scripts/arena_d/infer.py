"""Challenger D inference (bench interface): streamed encoder + resident stateful decoder, greedy, language it.

    python infer.py --encoder-dir DIR --model DIR [--device GPU|CPU] [--dec-device D] [--post-scale]
                    [--cache DIR] --audio-list LIST --out OUT.jsonl
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dstream  # noqa: E402


def mark(s):
    print(s, file=sys.stderr, flush=True)


def gpumem(core):
    try:
        st = core.get_property("GPU", "GPU_MEMORY_STATISTICS")
        mark(f"GPUMEM {sum(st.values()) / 2**20:.0f}")
    except Exception:  # noqa: BLE001
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, help="decoder, tokenizer files, generation_config.json")
    ap.add_argument("--encoder-dir", required=True)
    ap.add_argument("--mel", required=True, help="mel_filters.npy from export.py")
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--dec-device", default=None)
    ap.add_argument("--post-scale", action="store_true")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--no-guard", action="store_true", help="no repetition guard / length cap")
    ap.add_argument("--no-drop", action="store_true", help="keep the mmap-ed .bin pages in RSS")
    ap.add_argument("--threads", type=int, default=0, help="CPU: INFERENCE_NUM_THREADS (0 = default)")
    a = ap.parse_args()
    ex = lambda p: os.path.abspath(os.path.expanduser(p))  # noqa: E731
    import openvino as ov
    core = ov.Core()
    cache = None
    if a.cache:
        cache = ex(a.cache)
        os.makedirs(cache, exist_ok=True)
    extra = {"INFERENCE_NUM_THREADS": a.threads} if (a.threads and a.device == "CPU") else {}
    enc = dstream.StreamedEncoder(core, ex(a.encoder_dir), a.device, cache, post_scale=a.post_scale,
                                  extra_cfg=extra)
    dec = dstream.GreedyDecoder(core, ex(a.model), a.dec_device or a.device, cache, drop_pages=not a.no_drop)
    if not a.no_drop:
        dstream.drop_mapped_pages("openvino_encoder_model.bin")
    dstream.malloc_trim()
    detok = dstream.Detokenizer(ex(a.model))
    filters = np.load(ex(a.mel))
    mark("PHASE ready")
    files = [l.strip() for l in open(a.audio_list) if l.strip()]
    with open(a.out, "w", encoding="utf-8") as out:
        for f in files:
            x, sr = sf.read(f, dtype="float32")
            assert sr == 16000, f
            mark("PHASE encoder")
            h = enc(dstream.log_mel(x, filters))
            ids = dec(h, on_first=lambda: mark("PHASE decoder"), audio_s=None if a.no_guard else len(x) / 16000)
            text = detok(ids).strip()
            mark("PHASE idle")
            if a.device.startswith("GPU"):
                gpumem(core)
            out.write(json.dumps({"id": os.path.splitext(os.path.basename(f))[0], "text": text},
                                 ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
