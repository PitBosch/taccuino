"""Arena inference script for a Parakeet ggml model on Taccuino's patched whisper.cpp (libtaccuino-asr.so).

    python parakeet_ggml_infer.py --model MODEL.bin [--lib libtaccuino-asr.so] [--threads 4] --audio-list L --out O

Same call path as taccuino.engines.ParakeetASR (tq_open(path, threads, stream=1), tq_transcribe); the arena clips
are <= 25 s, so no splitting. Parakeet has no language forcing (it auto-detects).
"""
import argparse
import ctypes
import json
import os
import sys

import numpy as np
import soundfile as sf

DEFAULT_LIB = os.path.expanduser("~/.local/share/taccuino/native/libtaccuino-asr.so")


def mark(s):
    print(s, file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lib", default=DEFAULT_LIB)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--stream", type=int, default=1)
    ap.add_argument("--audio-list", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lib = ctypes.CDLL(os.path.expanduser(a.lib))
    lib.tq_open.restype = ctypes.c_void_p
    lib.tq_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.tq_transcribe.restype = ctypes.c_char_p
    lib.tq_transcribe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.tq_close.argtypes = [ctypes.c_void_p]
    h = lib.tq_open(os.path.expanduser(a.model).encode(), a.threads, a.stream)
    if not h:
        sys.exit(f"cannot load {a.model}")
    mark("PHASE ready")
    with open(a.audio_list) as f:
        paths = [line.strip() for line in f if line.strip()]
    with open(a.out, "w", encoding="utf-8") as out:
        for p in paths:
            x, sr = sf.read(p, dtype="float32")
            assert sr == 16000
            if x.ndim > 1:
                x = x.mean(axis=1)
            x = np.ascontiguousarray(x)
            mark("PHASE encoder")
            r = lib.tq_transcribe(h, x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(x.size))
            text = (r or b"").decode("utf-8", "replace").strip()
            out.write(json.dumps({"id": os.path.splitext(os.path.basename(p))[0], "text": text},
                                 ensure_ascii=False) + "\n")
            out.flush()
            mark("PHASE idle")
    lib.tq_close(h)


if __name__ == "__main__":
    main()
