"""Challenger A inference script (arena bench interface): openvino_genai.WhisperPipeline with low-memory knobs.

    python infer.py --audio-list LIST --out OUT.jsonl --model DIR [--device CPU|GPU] [--cache DIR|none]
                    [--mmap 0|1] [--threads N] [--kv u8|f16|f32] [--memstat]

Task transcribe, language forced <|it|>, greedy. Phase markers on stderr as in bench/whisper_ov_infer.py.
--memstat prints `MEM ...` lines (VmRSS/RssAnon/RssFile + DRM resident MiB) at start, ready and after each file.
Never takes the arena lock (run.py does).
"""
import argparse
import glob
import json
import os
import sys

import soundfile as sf


def mark(s):
    print(s, file=sys.stderr, flush=True)


def mem():
    st = {}
    for line in open("/proc/self/status"):
        if line.startswith(("VmRSS", "RssAnon", "RssFile", "VmHWM")):
            st[line.split(":")[0]] = int(line.split()[1]) // 1024
    gpu = 0.0
    for fd in glob.glob("/proc/self/fdinfo/*"):
        try:
            txt = open(fd).read()
        except OSError:
            continue
        if "drm-driver" not in txt:
            continue
        for line in txt.splitlines():
            if line.startswith("drm-resident-system0"):
                v = line.split(":", 1)[1].split()
                unit = {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024}.get(v[1] if len(v) > 1 else "", 1 / 2**20)
                gpu = max(gpu, int(v[0]) * unit)
    st["gpu"] = round(gpu)
    return " ".join(f"{k}={v}" for k, v in st.items())


def smaps_summary():
    """RSS (MiB) by kind of mapping: heap, anonymous (with the sizes of the big ones), libraries, model files."""
    kinds, big, cur = {}, [], None
    for line in open("/proc/self/smaps"):
        f = line.split()
        if f and "-" in f[0] and not f[0].endswith(":"):
            path = f[5] if len(f) > 5 else ""
            cur = ("heap" if path == "[heap]" else "anon" if not path else
                   "lib" if ".so" in path else "model" if path.endswith((".bin", ".blob")) else "other")
        elif f and f[0] == "Rss:":
            kb = int(f[1])
            kinds[cur] = kinds.get(cur, 0) + kb
            if cur == "anon" and kb > 8192:
                big.append(kb // 1024)
    return " ".join(f"{k}={v // 1024}" for k, v in sorted(kinds.items())) + f" anon_big={sorted(big, reverse=True)}"


class FileDropper:
    """Background thread: madvise(MADV_DONTNEED) on the read-only file mappings of the model (.bin/.blob).

    OpenVINO mmaps the weights (ENABLE_MMAP) and the CPU plugin repacks the FullyConnected weights into its own
    anonymous buffers at the first inference; the original file pages stay mapped and count in RSS (a second copy
    of the weights). Dropping them from our page tables keeps the page cache (not RSS) and any later access simply
    re-faults the page from the cache. Only read-only mappings are touched, so no data can be lost.
    """

    def __init__(self, roots, period):
        import ctypes
        import threading
        self.roots = [os.path.realpath(r) for r in roots]
        self.period = period
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.stop = threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def drop(self):
        for line in open("/proc/self/maps"):
            parts = line.split(None, 5)
            if len(parts) < 6 or not parts[1].startswith("r-"):  # read-only (private or shared)
                continue
            path = parts[5].strip()
            if not path.endswith((".bin", ".blob")) or not any(path.startswith(r) for r in self.roots):
                continue
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            self.libc.madvise(lo, hi - lo, 4)  # MADV_DONTNEED

    def run(self):
        while not self.stop.wait(self.period):
            try:
                self.drop()
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="CPU")
    ap.add_argument("--cache", default="none", help="CACHE_DIR (relative to cwd) or 'none'")
    ap.add_argument("--mmap", type=int, default=None, help="ENABLE_MMAP 0/1 (default: OpenVINO default)")
    ap.add_argument("--threads", type=int, default=0, help="INFERENCE_NUM_THREADS (CPU), 0 = default")
    ap.add_argument("--kv", default=None, help="KV_CACHE_PRECISION (u8/f16/f32)")
    ap.add_argument("--memstat", action="store_true")
    ap.add_argument("--prop", action="append", default=[], help="extra OpenVINO property KEY=VALUE (repeatable)")
    ap.add_argument("--drop-period", type=float, default=0.0,
                    help="seconds between madvise(DONTNEED) of the mmapped model files (0 = off)")
    ap.add_argument("--warmup", action="store_true", help="one inference on 1 s of silence before PHASE ready")
    ap.add_argument("--arenas", type=int, default=0, help="glibc mallopt(M_ARENA_MAX) (0 = default)")
    ap.add_argument("--trim", action="store_true", help="malloc_trim(0) after loading and after each file")
    a = ap.parse_args()

    import ctypes
    libc = ctypes.CDLL(None)
    if a.arenas:
        libc.mallopt(-8, a.arenas)  # M_ARENA_MAX, before OpenVINO starts its threads

    import openvino_genai as g
    model = os.path.abspath(os.path.expanduser(a.model))
    props = {}
    if a.cache != "none":
        os.makedirs(a.cache, exist_ok=True)
        props["CACHE_DIR"] = os.path.abspath(a.cache)
    if a.mmap is not None:
        props["ENABLE_MMAP"] = bool(a.mmap)
    if a.device.startswith("GPU"):
        props.update(GPU_QUEUE_THROTTLE="LOW", GPU_HOST_TASK_PRIORITY="LOW")
    else:
        props.update(PERFORMANCE_HINT="LATENCY", NUM_STREAMS=1)
        if a.threads:
            props["INFERENCE_NUM_THREADS"] = a.threads
    if a.kv:
        props["KV_CACHE_PRECISION"] = a.kv
    for kv in a.prop:
        k, v = kv.split("=", 1)
        props[k] = int(v) if v.lstrip("-").isdigit() else v
    if a.memstat:
        mark("MEM start " + mem())
    if a.drop_period > 0:
        FileDropper([model] + ([props["CACHE_DIR"]] if "CACHE_DIR" in props else []), a.drop_period)
    pipe = g.WhisperPipeline(model, a.device, **props)
    cfg = pipe.get_generation_config()
    cfg.task = "transcribe"
    cfg.language = "<|it|>"
    cfg.num_beams = 1
    cfg.num_return_sequences = 1
    if a.warmup:
        pipe.generate([0.0] * 16000, cfg)
    if a.trim:
        libc.malloc_trim(0)
    if a.memstat:
        mark("MEM ready " + mem())
    mark("PHASE ready")

    files = [line.strip() for line in open(a.audio_list) if line.strip()]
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
            res = pipe.generate(x.tolist(), cfg, streamer=streamer)
            text = res.texts[0].strip() if res.texts else ""
            mark("PHASE idle")
            if a.trim:
                libc.malloc_trim(0)
            if a.memstat:
                mark("MEM file " + mem())
            out.write(json.dumps({"id": os.path.splitext(os.path.basename(f))[0], "text": text},
                                 ensure_ascii=False) + "\n")
            out.flush()
    if a.memstat:
        mark("MEM smaps " + smaps_summary())


if __name__ == "__main__":
    main()
