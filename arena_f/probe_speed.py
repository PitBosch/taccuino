"""Step-0 speed check: static (stock-shape) vs dynamic-length encoder on CPU, same process, same moment.
    flock $ARENA/heavy.lock python probe_speed.py ENCODER_XML [--parts DIR]"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import openvino as ov  # noqa: E402
from dyn_encoder import make_dynamic  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("xml"); ap.add_argument("--parts"); a = ap.parse_args()
core = ov.Core()
def bench(cm, shape, n=3):
    r = cm.create_infer_request(); x = np.zeros(shape, np.float32); r.infer({0: x})
    t = time.perf_counter()
    for _ in range(n): r.infer({0: x})
    return (time.perf_counter() - t) / n
cm = core.compile_model(a.xml, "CPU", {})
print(f"static 30 s window: {bench(cm, (1,128,3000)):.2f} s", flush=True); del cm
m = make_dynamic(core.read_model(a.xml)); m.reshape({0: [1, 128, 3000]})
cm = core.compile_model(m, "CPU", {})
print(f"dynamic graph reshaped static T=1500: {bench(cm, (1,128,3000)):.2f} s", flush=True); del cm
m = make_dynamic(core.read_model(a.xml)); m.reshape({0: [1, 128, 1456]})
cm = core.compile_model(m, "CPU", {})
print(f"dynamic graph reshaped static T=728 (12 s): {bench(cm, (1,128,1456)):.2f} s", flush=True); del cm
cm = core.compile_model(make_dynamic(core.read_model(a.xml)), "CPU", {})
for T in (1500, 728, 378):
    print(f"dynamic shape T={T}: {bench(cm, (1,128,2*T)):.2f} s", flush=True)
del cm
cm = core.compile_model(make_dynamic(core.read_model(a.xml)), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
print(f"dynamic shape f32 hint T=728: {bench(cm, (1,128,1456)):.2f} s", flush=True)
