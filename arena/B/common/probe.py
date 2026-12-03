"""Memory breakdown of one model on one device, step by step (dev tool, run under the heavy lock).

    flock $ARENA/heavy.lock python probe.py --xml MODEL.xml --device GPU [--cache DIR] [--prop K=V ...]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def st():
    d = {}
    for line in open("/proc/self/status"):
        if line.startswith(("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmHWM")):
            d[line.split(":")[0]] = int(line.split()[1]) // 1024
    return d


def log(tag, gpu):
    d = st()
    print(f"{tag:28s} rss={d['VmRSS']:5d} anon={d['RssAnon']:5d} file={d['RssFile']:5d} shm={d['RssShmem']:4d} "
          f"hwm={d['VmHWM']:5d} gpu={gpu():6.0f} total={d['VmRSS'] + gpu():6.0f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True)
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--prop", action="append", default=[])
    ap.add_argument("--kind", default="enc", choices=["enc", "dec"])
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--static", action="store_true", help="reshape the encoder input to [1,128,3000]")
    ap.add_argument("--drop", type=float, default=0.0, help="FileDropper period during the run")
    a = ap.parse_args()
    import numpy as np
    import whisper_ov_common as w
    log("numpy+common", w.gpu_mib)
    import openvino as ov
    log("import openvino", w.gpu_mib)
    core = ov.Core()
    props = {}
    if a.cache:
        props["CACHE_DIR"] = a.cache
    for kv in a.prop:
        k, v = kv.split("=", 1)
        props[k] = v
    if a.device == "GPU":
        props.setdefault("GPU_QUEUE_THROTTLE", "LOW")
        props.setdefault("GPU_HOST_TASK_PRIORITY", "LOW")
    t = time.time()
    m = core.read_model(a.xml)
    if a.static:
        m.reshape({0: [1, 128, 3000]})
    log("read_model", w.gpu_mib)
    c = core.compile_model(m, a.device, props)
    log(f"compile ({time.time() - t:.1f}s)", w.gpu_mib)
    del m
    w.malloc_trim()
    log("del model + trim", w.gpu_mib)
    dr = w.FileDropper([os.path.dirname(a.xml)] + ([a.cache] if a.cache else []), a.drop or 3600)
    dr.drop()
    log("madvise files", w.gpu_mib)
    r = c.create_infer_request()
    for i in range(a.n):
        t = time.time()
        if a.kind == "enc":
            shp = (1, 1500, 1280) if c.input(0).get_partial_shape()[2].get_length() == 1280 else (1, 128, 3000)
            r.infer({0: np.zeros(shp, np.float32)})
        else:
            r.reset_state()
            h = np.zeros((1, 1500, 1280), np.float32)
            r.infer({"input_ids": np.array([[50258, 50274, 50360, 50364]]), "encoder_hidden_states": h,
                     "beam_idx": np.zeros(1, np.int32)})
            for _ in range(50):
                r.infer({"input_ids": np.array([[100]]), "encoder_hidden_states": h,
                         "beam_idx": np.zeros(1, np.int32)})
        log(f"infer {i} ({time.time() - t:.2f}s)", w.gpu_mib)
    dr.drop()
    w.malloc_trim()
    log("drop+trim after infer", w.gpu_mib)
    if a.device == "GPU":
        try:
            print({k: round(v / 2 ** 20) for k, v in core.get_property("GPU", "GPU_MEMORY_STATISTICS").items()})
        except Exception as e:  # noqa: BLE001
            print("stats", e)


if __name__ == "__main__":
    main()
