"""Where the RAM of the `xe` profile goes (Whisper turbo int8, OpenVINO, Intel iGPU).

Issue #2, step 1. One variant per process (run it once per variant, one at a time: GPU memory):

    python scripts/ov_memory_probe.py pipe   [--no-cache | --cache DIR] [--weightless] [--no-mmap] [--model DIR]
    python scripts/ov_memory_probe.py encoder [--no-cache | --cache DIR] [--weightless] [--no-mmap] [--model DIR]

`pipe` loads openvino_genai.WhisperPipeline like engines.ASR and transcribes a few clips; `encoder` compiles only
openvino_encoder_model with ov.Core on the GPU and records the RSS before/after read_model, compile_model and after
deleting the ov.Model. Prints one JSON line per checkpoint (MB):

    VmRSS / VmHWM / RssAnon / RssFile  from /proc/self/status (VmHWM = peak RSS)
    gpu_sys    drm-resident-system0 from /proc/self/fdinfo (GPU buffers: on an iGPU they live in system RAM and are
               NOT counted in VmRSS)
    total      VmRSS + gpu_sys
    usm_*      GPU_MEMORY_STATISTICS of the ov.Core (encoder mode only: WhisperPipeline has its own Core)
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

MODEL = os.path.expanduser("~/.local/share/taccuino/models/whisper-large-v3-turbo-int8-ov")


def mem(core=None) -> dict:
    st = {}
    for line in open("/proc/self/status"):
        k = line.split(":")[0]
        if k in ("VmRSS", "VmHWM", "RssAnon", "RssFile"):
            st[k] = int(line.split()[1]) // 1024
    gpu = 0.0
    for fd in glob.glob("/proc/self/fdinfo/*"):
        try:
            txt = open(fd).read()
        except OSError:
            continue
        for line in txt.splitlines():
            if line.startswith("drm-resident-system0:"):
                v = line.split(":", 1)[1].split()
                gpu += int(v[0]) * {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024}.get(v[1] if len(v) > 1 else "", 1 / 2**20)
    st["gpu_sys"] = round(gpu)
    st["total"] = st["VmRSS"] + st["gpu_sys"]
    if core is not None:
        try:
            for k, v in core.get_property("GPU", "GPU_MEMORY_STATISTICS").items():
                st["usm_" + k] = round(v / 2**20)
        except Exception as e:  # noqa: BLE001
            st["usm_err"] = str(e)[:80]
    return st


def log(stage: str, core=None, **extra):
    print(json.dumps({"stage": stage, **mem(core), **extra}), flush=True)


def clips(n: int = 6):
    import soundfile as sf
    d = os.path.expanduser("~/.cache/taccuino-bench/clips_live")
    files = sorted(glob.glob(f"{d}/*.wav"))[:n]
    return [sf.read(f, dtype="float32")[0] for f in files]


def props_from(a) -> dict:
    p = {}
    if a.cache:
        p["CACHE_DIR"] = a.cache
    if a.weightless:
        p["CACHE_MODE"] = "OPTIMIZE_SIZE"
    if a.no_mmap:
        p["ENABLE_MMAP"] = False
    return p


def run_pipe(a):
    import openvino_genai as g
    log("start")
    props = props_from(a)
    props.update(GPU_QUEUE_THROTTLE="LOW", GPU_HOST_TASK_PRIORITY="LOW")
    t = time.time()
    pipe = g.WhisperPipeline(a.model, "GPU", **props)
    log("loaded", load_s=round(time.time() - t, 1))
    time.sleep(2)
    log("loaded+2s")
    lat = []
    for x in clips():
        t = time.time()
        txt = pipe.generate(x.tolist(), language="<|it|>", task="transcribe").texts[0]
        lat.append(time.time() - t)
        log("after_call", secs=round(len(x) / 16000, 1), lat=round(lat[-1], 2), text=txt[:40])
    time.sleep(2)
    log("steady", mean_lat=round(float(np.mean(lat[1:])), 2))


def run_encoder(a):
    import openvino as ov
    core = ov.Core()
    log("start", core)
    cfg = props_from(a)
    if "ENABLE_MMAP" in cfg:
        core.set_property({"ENABLE_MMAP": cfg.pop("ENABLE_MMAP")})
    cfg.update(GPU_QUEUE_THROTTLE="LOW", GPU_HOST_TASK_PRIORITY="LOW")
    t = time.time()
    model = core.read_model(os.path.join(a.model, "openvino_encoder_model.xml"))
    log("read_model", core, s=round(time.time() - t, 1))
    t = time.time()
    cm = core.compile_model(model, "GPU", cfg)
    log("compiled", core, s=round(time.time() - t, 1))
    del model
    import gc
    gc.collect()
    time.sleep(1)
    log("model_deleted", core)
    req = cm.create_infer_request()
    x = np.random.default_rng(0).standard_normal((1, 128, 3000)).astype(np.float32)
    ts = []
    for _ in range(4):
        t = time.time()
        out = req.infer({0: x})
        ts.append(time.time() - t)
    y = next(iter(out.values()))
    log("after_infer", core, enc_ms=[round(v * 1000) for v in ts], out_shape=list(y.shape))
    if a.save:
        np.save(a.save, y)
        np.save(a.save.replace(".npy", "_in.npy"), x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pipe", "encoder"])
    ap.add_argument("--cache", default=None)
    ap.add_argument("--weightless", action="store_true")
    ap.add_argument("--no-mmap", action="store_true")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--save", default=None, help="encoder mode: save the output states (.npy) for comparisons")
    a = ap.parse_args()
    print(json.dumps({"variant": " ".join(sys.argv[1:])}), flush=True)
    (run_pipe if a.mode == "pipe" else run_encoder)(a)


if __name__ == "__main__":
    main()
