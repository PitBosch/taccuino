"""Step-0 probes (b) and (c): per-part compile/import time and encoder activation memory vs length.
Run under the heavy lock. Prints numbers only.

    flock $ARENA/heavy.lock python probe_roll.py PARTS_DIR [--full ENCODER_XML]
"""
import argparse, ctypes, os, shutil, sys, threading, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ctypes.CDLL(None).mallopt(-8, 1)
import openvino as ov  # noqa: E402

def rss():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS"):
            return int(l.split()[1]) / 1024

def hwm():
    for l in open("/proc/self/status"):
        if l.startswith("VmHWM"):
            return int(l.split()[1]) / 1024

def reset_hwm():
    open("/proc/self/clear_refs", "w").write("5")

def trim():
    ctypes.CDLL("libc.so.6").malloc_trim(0)

libc = ctypes.CDLL(None)
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
def drop(root):
    for line in open("/proc/self/maps"):
        p = line.split(None, 5)
        if len(p) == 6 and p[5].strip().startswith(root) and p[5].strip().endswith((".bin", ".blob")):
            lo, hi = (int(v, 16) for v in p[0].split("-"))
            libc.madvise(lo, hi - lo, 4)

ap = argparse.ArgumentParser()
ap.add_argument("parts")
ap.add_argument("--full", default=None)
a = ap.parse_args()
root = os.path.realpath(a.parts)
core = ov.Core()
parts = sorted(f for f in os.listdir(root) if f.startswith("openvino_encoder_part") and f.endswith(".xml"))
parts.sort(key=lambda f: int(f[len("openvino_encoder_part"):-4]))
print(f"base rss {rss():.0f} MB, {len(parts)} parts", flush=True)
cache = os.path.join(os.path.dirname(root), "F-probe-cache")
shutil.rmtree(cache, ignore_errors=True)

def comp(xml, cache_dir=None):
    p = {"CACHE_DIR": cache_dir} if cache_dir else {}
    t = time.perf_counter()
    cm = core.compile_model(os.path.join(root, xml), "CPU", p)
    return cm, time.perf_counter() - t

# (b) compile times: k = 1 (middle part) and 0
for xml in (parts[1], parts[0]):
    for label, cd in (("nocache", None), ("cache-create", cache), ("cache-import", cache)):
        trim(); drop(root); r0 = rss(); reset_hwm()
        cm, dt = comp(xml, cd)
        drop(root); r1 = rss()
        del cm; trim(); drop(root); r2 = rss()
        print(f"(b) {xml} {label}: {dt*1000:.0f} ms, rss +{r1-r0:.0f} MB resident (hwm +{hwm()-r0:.0f}), after del +{r2-r0:.0f}", flush=True)

# (c) activation memory of one middle part at several T (hidden_in [1,T,1280])
cm, _ = comp(parts[1])
req = cm.create_infer_request()
drop(root); trim()
for T in (228, 378, 728, 878, 1378, 1500):
    x = np.random.default_rng(0).standard_normal((1, T, 1280)).astype(np.float32)
    req.infer({0: x}); trim(); drop(root)
    r0 = rss(); reset_hwm()
    t = time.perf_counter(); req.infer({0: x}); dt = time.perf_counter() - t
    print(f"(c) part {parts[1]} T={T}: infer {dt*1000:.0f} ms, peak over steady +{hwm()-r0:.0f} MB, steady {r0:.0f} MB", flush=True)
del req, cm; trim(); drop(root)
print(f"after parts rss {rss():.0f}", flush=True)

if a.full:
    from dyn_encoder import make_dynamic
    r0 = rss(); reset_hwm()
    t = time.perf_counter()
    cm = core.compile_model(make_dynamic(core.read_model(a.full)), "CPU", {})
    dt = time.perf_counter() - t
    drop(os.path.dirname(os.path.realpath(a.full))); trim()
    print(f"(c) full dyn encoder compile {dt:.1f} s, resident +{rss()-r0:.0f} MB (hwm +{hwm()-r0:.0f})", flush=True)
    req = cm.create_infer_request()
    for sec in (2, 5, 12, 15, 25, 30):
        T = min(1500, sec * 50 + 128) if sec < 30 else 1500
        x = np.zeros((1, 128, 2 * T), np.float32)
        req.infer({0: x}); trim(); drop(os.path.dirname(os.path.realpath(a.full)))
        r1 = rss(); reset_hwm()
        t = time.perf_counter(); req.infer({0: x}); dt = time.perf_counter() - t
        print(f"(c) full encoder {sec}s (T={T}): {dt*1000:.0f} ms, peak over steady +{hwm()-r1:.0f} MB, steady {r1:.0f} MB", flush=True)
shutil.rmtree(cache, ignore_errors=True)
