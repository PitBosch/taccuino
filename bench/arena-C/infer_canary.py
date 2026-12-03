"""Exhibition candidate: NVIDIA Canary-1B-v2 (GGUF) through transcribe.cpp, CPU, language forced to Italian,
task transcribe (never translate). Bench interface of CHALLENGERS.md.

    python infer_canary.py --audio-list LIST --out OUT.jsonl --model X.gguf --lib libtranscribe.so
                           --binding DIR [--threads 4] [--no-mmap] [--drop-period 0.02] [--warmup] [--trim]

--binding: directory containing transcribe.cpp's pure-Python ctypes package `transcribe_cpp`
(bindings/python/src of the pinned transcribe.cpp commit). --drop-period: a thread madvise(MADV_DONTNEED)s the
read-only file mappings of the model every N s (challenger A's FileDropper idea): with mmapped weights that are
read in place, only the pages touched in the last period stay in RSS (they re-fault from the page cache).
Phase markers: transcribe.cpp runs encoder + decoder in one call, so PHASE encoder precedes the call and
PHASE decoder follows it immediately (no separate decoder timing). PER-SEGMENT latency is printed as `SEGLAT <s>`.
"""
import argparse
import ctypes
import json
import os
import sys
import threading
import time

import numpy as np
import soundfile as sf


def mark(s):
    print(s, file=sys.stderr, flush=True)


class FileDropper:
    def __init__(self, paths, period):
        self.paths = [os.path.realpath(p) for p in paths]
        self.period = period
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        threading.Thread(target=self.run, daemon=True).start()

    def drop(self):
        for line in open("/proc/self/maps"):
            parts = line.split(None, 5)
            if len(parts) < 6 or not parts[1].startswith("r-"):
                continue
            if parts[5].strip() not in self.paths:
                continue
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            self.libc.madvise(lo, hi - lo, 4)  # MADV_DONTNEED: page cache keeps the data, RSS drops

    def run(self):
        while True:
            time.sleep(self.period)
            try:
                self.drop()
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--binding", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-mmap", action="store_true")
    ap.add_argument("--drop-period", type=float, default=0.0)
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--trim", action="store_true")
    a = ap.parse_args()
    ex = lambda p: os.path.abspath(os.path.expanduser(p))  # noqa: E731
    model_path = ex(a.model)
    os.environ["TRANSCRIBE_LIBRARY"] = ex(a.lib)
    sys.path.insert(0, ex(a.binding))
    import transcribe_cpp as tc  # noqa: E402

    libc = ctypes.CDLL(None)
    if a.drop_period > 0:
        FileDropper([model_path], a.drop_period)
    model = tc.Model(model_path, no_mmap=a.no_mmap)
    sess = model.session(n_threads=a.threads)
    if a.warmup:
        sess.run(np.zeros(16000, dtype=np.float32), task="transcribe", language="it")
    if a.trim:
        libc.malloc_trim(0)
    mark("PHASE ready")
    files = [l.strip() for l in open(a.audio_list) if l.strip()]
    with open(a.out, "w", encoding="utf-8") as out:
        for f in files:
            x, sr = sf.read(f, dtype="float32")
            assert sr == 16000, f
            if x.ndim > 1:
                x = x.mean(axis=1)
            mark("PHASE encoder")
            t0 = time.time()
            try:
                text = sess.run(np.ascontiguousarray(x, dtype=np.float32), task="transcribe", language="it").text
            except tc.errors.OutputTruncated as e:  # repetition guard / length cap: keep the partial transcript
                mark(f"TRUNCATED {type(e).__name__}")
                pr = getattr(e, "partial_result", None)
                text = pr.text if pr is not None else ""
            mark("PHASE decoder")
            mark(f"SEGLAT {time.time() - t0:.3f} {len(x) / 16000:.2f}")
            mark("PHASE idle")
            if a.trim:
                libc.malloc_trim(0)
            out.write(json.dumps({"id": os.path.splitext(os.path.basename(f))[0], "text": text.strip()},
                                 ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
