"""Prototype (issue #2, step 2): the Whisper turbo encoder on the iGPU with the layer weights streamed from disk.

The 32 encoder layers have the same graph. We compile ONE layer whose per-layer constants (int8 weights, zero points,
scales, biases, layer-norm parameters) are Parameters, and run it 32 times, feeding each layer's weights read with
pread() from openvino_encoder_model.bin (2 host buffers, a thread reads layer i+1 while the GPU computes layer i).
The stem (conv1, conv2, positions) and the final layer norm are small resident models.

Measured finding: with the zero points / scales as Parameters the GPU plugin does not use its int8 kernel
(FullyConnectedCompressed) and decompresses the weights to f16 first: ~2x slower. With `--post-scale` on a model
requantized with a fixed zero point (scripts/ov_requant_fixed_zp.py) the zero points are the same in every layer
(Constants) and each row's scale is applied after the MatMul (Multiply by a small resident Parameter), so the int8
kernel is used again.

    python scripts/ov_encoder_stream.py [--model DIR] [--post-scale] [--runs N] [--ref enc_ref.npy]

Prints RSS / GPU buffers (see ov_memory_probe.py), ms per encoder call and the max abs diff against the stock
encoder output saved by `ov_memory_probe.py encoder --save`.
"""
import argparse
import os
import queue
import re
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np

MODEL = os.path.expanduser("~/.local/share/taccuino/models/whisper-large-v3-turbo-int8-ov")
LAYER_OUT = "__module.layers.{}/aten::add/Add_1"
STEM_OUT = "aten::add/Add"  # conv stem + positional embedding


def _const_offsets(xml_path: str) -> dict:
    """name -> (offset, size) of every Const in the IR (the weights in the .bin)."""
    out = {}
    for layer in ET.parse(xml_path).getroot().iter("layer"):
        if layer.get("type") == "Const":
            d = layer.find("data")
            out[layer.get("name")] = (int(d.get("offset")), int(d.get("size")))
    return out


def _kind(c) -> str:
    et, shp = c.get_element_type().get_type_name(), list(c.get_output_shape(0))
    if et == "u8":
        return "zp" if shp[-1] == 1 else "w"
    return "scale" if et == "f16" else "f32"


class StreamedEncoder:
    def __init__(self, model_dir: str = MODEL, device: str = "GPU", cache_dir: str | None = None,
                 post_scale: bool = False, usm: bool = True, keep_kinds: tuple = ()):
        import openvino as ov
        from openvino import opset13 as ops
        self.ov = ov
        xml = os.path.join(model_dir, "openvino_encoder_model.xml")
        self.bin = os.path.join(model_dir, "openvino_encoder_model.bin")
        offsets = _const_offsets(xml)
        core = ov.Core()
        self.core = core
        cfg = {"GPU_QUEUE_THROTTLE": "LOW", "GPU_HOST_TASK_PRIORITY": "LOW"} if device.startswith("GPU") else {}
        if cache_dir:
            cfg["CACHE_DIR"] = cache_dir
        full = core.read_model(xml)
        ordered = full.get_ordered_ops()
        pos = {id(o): i for i, o in enumerate(ordered)}
        by_name = {o.get_friendly_name(): o for o in ordered}
        self.n_layers = sum(1 for n in by_name if re.fullmatch(r"__module\.layers\.\d+/aten::add/Add_1", n))
        hidden = by_name[STEM_OUT].get_output_partial_shape(0)

        def layer_consts(i):
            """The Constants of layer i in topological order (the graph is identical across layers)."""
            start = by_name[STEM_OUT] if i == 0 else by_name[LAYER_OUT.format(i - 1)]
            seen, consts, stack = set(), [], [by_name[LAYER_OUT.format(i)]]
            while stack:
                n = stack.pop()
                if id(n) in seen or n is start:
                    continue
                seen.add(id(n))
                if n.get_type_name() == "Constant":
                    consts.append(n)
                stack.extend(inp.get_source_output().get_node() for inp in n.inputs())
            return sorted(consts, key=lambda c: pos[id(c)])

        per_layer = [layer_consts(i) for i in range(self.n_layers)]
        sig = [(c.get_element_type().get_type_name(), tuple(c.get_output_shape(0))) for c in per_layer[0]]
        for i, cl in enumerate(per_layer):
            assert [(c.get_element_type().get_type_name(), tuple(c.get_output_shape(0))) for c in cl] == sig, i
        # constants equal in every layer stay Constants (shapes, SDPA scale, fixed zero points...)
        varying = []
        for k in range(len(sig)):
            if _kind(per_layer[0][k]) in keep_kinds:  # timing experiments only: wrong output
                continue
            d0 = per_layer[0][k].get_data()
            if any(not np.array_equal(d0, per_layer[i][k].get_data()) for i in range(1, self.n_layers)):
                varying.append(k)
        # --post-scale: the per-row scales become a Constant c (min over the layers) inside the int8 decompression
        # and a resident Parameter s / c multiplies the MatMul output
        scales = [k for k in varying if _kind(per_layer[0][k]) == "scale"] if post_scale else []
        if post_scale:
            assert not any(_kind(per_layer[0][k]) == "zp" for k in varying), "zero points differ: requantize first"
        streamed = [k for k in varying if k not in scales]
        self.resident = [[] for _ in range(self.n_layers)]
        self.plan = []  # per layer: (offset, size, dtype, shape) of each streamed Parameter
        for i in range(self.n_layers):
            row = []
            for k in streamed:
                c = per_layer[i][k]
                off, size = offsets[c.get_friendly_name()]
                row.append((off, size, c.get_element_type().to_dtype(), tuple(c.get_output_shape(0))))
            self.plan.append(row)
        self.layer_bytes = sum(r[1] for r in self.plan[0])

        x_in = ops.parameter(hidden, ov.Type.f32, name="hidden_in")
        stem = by_name[STEM_OUT]
        l0_out = by_name[LAYER_OUT.format(0)]
        last = by_name[LAYER_OUT.format(self.n_layers - 1)]
        # build the 3 sub-models by rewiring the full graph (it is not used afterwards)
        stem_res = ops.result(stem.output(0))
        self.stem_model = ov.Model([stem_res], [full.get_parameters()[0]], "stem")
        fin_in = ops.parameter(hidden, ov.Type.f32, name="final_in")
        for t in list(last.output(0).get_target_inputs()):
            t.replace_source_output(fin_in.output(0))
        self.final_model = ov.Model([full.get_results()[0]], [fin_in], "final_norm")
        for t in list(stem.output(0).get_target_inputs()):
            if t.get_node() is not stem_res:
                t.replace_source_output(x_in.output(0))
        params = []
        for k in streamed:
            c = per_layer[0][k]
            p = ops.parameter(c.get_output_shape(0), c.get_element_type(), name=f"w{k}")
            c.output(0).replace(p.output(0))
            params.append(p)
        for k in scales:
            c = per_layer[0][k]
            s_all = np.stack([per_layer[i][k].get_data().astype(np.float32) for i in range(self.n_layers)])
            cmin = s_all.min(axis=0)  # [N, 1]
            mul = next(iter(c.output(0).get_target_inputs())).get_node()  # Multiply(Subtract, scale)
            conv = next(iter(mul.output(0).get_target_inputs())).get_node()  # Convert to f32
            mm = next(iter(conv.output(0).get_target_inputs())).get_node()  # MatMul(x, W, transpose_b)
            assert mm.get_type_name() == "MatMul", mm.get_type_name()
            c.output(0).replace(ops.constant(cmin.astype(np.float16)).output(0))
            n = cmin.shape[0]
            p = ops.parameter([n], ov.Type.f32, name=f"rs{k}")
            consumers = list(mm.output(0).get_target_inputs())
            scaled = ops.multiply(mm.output(0), p.output(0))
            for t in consumers:
                t.replace_source_output(scaled.output(0))
            params.append(p)
            for i in range(self.n_layers):
                self.resident[i].append((s_all[i] / cmin).reshape(n).astype(np.float32))
        self.n_params = len(params)
        self.layer_model = ov.Model([ops.result(l0_out.output(0))], [x_in] + params, "layer")
        del full, by_name, per_layer, ordered
        t = time.time()
        self.stem = core.compile_model(self.stem_model, device, cfg)
        self.layer = core.compile_model(self.layer_model, device, cfg)
        self.final = core.compile_model(self.final_model, device, cfg)
        self.compile_s = time.time() - t
        del self.stem_model, self.layer_model, self.final_model
        self.r_stem = self.stem.create_infer_request()
        self.r_layer = [self.layer.create_infer_request() for _ in range(2)]  # ping-pong: hidden stays on the GPU
        self.r_final = self.final.create_infer_request()
        self.fd = os.open(self.bin, os.O_RDONLY)
        # 2 host buffers (USM host memory: the GPU reads them without an extra copy), one per in-flight layer
        ctx = core.get_default_context(device) if (usm and device.startswith("GPU")) else None
        self.bufs = [self._alloc(ctx) for _ in range(2)]
        self.res_tensors = [[ov.Tensor(a) for a in row] for row in self.resident]
        self.io_wait = self.io_time = 0.0

    def _alloc(self, ctx):
        out = []
        for off, size, dt, shape in self.plan[0]:
            if ctx is not None:
                t = ctx.create_host_tensor(self.ov.Type(dt), self.ov.Shape(list(shape)))
            else:
                t = self.ov.Tensor(np.empty(shape, dtype=dt), shared_memory=True)
            out.append(t)
        return out

    def _read(self, i: int, tensors):
        t = time.time()
        for (off, size, dt, shape), tt in zip(self.plan[i], tensors):
            mv = memoryview(tt.data.reshape(-1).view(np.uint8))
            got = os.preadv(self.fd, [mv], off)
            assert got == size, (got, size)
        self.io_time += time.time() - t

    def __call__(self, features: np.ndarray) -> np.ndarray:
        self.io_wait = self.io_time = 0.0
        ready: queue.Queue = queue.Queue()
        free: queue.Queue = queue.Queue()
        for b in range(2):
            free.put(b)

        def reader():
            for i in range(self.n_layers):
                b = free.get()
                self._read(i, self.bufs[b])
                ready.put(b)

        th = threading.Thread(target=reader, daemon=True)
        th.start()
        self.r_stem.infer({0: features})
        h = self.r_stem.get_output_tensor(0)
        nw = len(self.plan[0])
        for i in range(self.n_layers):
            t = time.time()
            b = ready.get()
            self.io_wait += time.time() - t
            r = self.r_layer[i % 2]
            r.set_input_tensor(0, h)
            for j, tt in enumerate(self.bufs[b]):
                r.set_input_tensor(j + 1, tt)
            for j, tt in enumerate(self.res_tensors[i]):
                r.set_input_tensor(nw + 1 + j, tt)
            r.infer()
            free.put(b)
            h = r.get_output_tensor(0)
        th.join()
        self.r_final.set_input_tensor(0, h)
        self.r_final.infer()
        return np.array(self.r_final.get_output_tensor(0).data)


def main():
    import json
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ov_memory_probe import log
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--ref", default=os.path.expanduser("~/.cache/taccuino-bench/ov-stream/enc_ref.npy"))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--post-scale", action="store_true")
    ap.add_argument("--no-usm", action="store_true")
    ap.add_argument("--keep-kinds", default="", help="experiment: zp,scale,f32 kept as constants (wrong output)")
    ap.add_argument("--save", default=None, help="save the output states (.npy)")
    a = ap.parse_args()
    log("start")
    t = time.time()
    enc = StreamedEncoder(a.model, cache_dir=a.cache, post_scale=a.post_scale, usm=not a.no_usm,
                          keep_kinds=tuple(k for k in a.keep_kinds.split(",") if k))
    log("built", load_s=round(time.time() - t, 1), compile_s=round(enc.compile_s, 1), n_layers=enc.n_layers,
        n_params=enc.n_params, streamed_mb_per_layer=round(enc.layer_bytes / 2**20, 1))
    x = np.load(a.ref.replace(".npy", "_in.npy")) if os.path.exists(a.ref) else \
        np.random.default_rng(0).standard_normal((1, 128, 3000)).astype(np.float32)
    ts = []
    for _ in range(a.runs):
        t = time.time()
        y = enc(x)
        ts.append(time.time() - t)
        log("call", ms=round(ts[-1] * 1000), io_ms=round(enc.io_time * 1000), io_wait_ms=round(enc.io_wait * 1000))
    print(json.dumps({"median_ms_after_first": round(float(np.median(ts[1:])) * 1000) if len(ts) > 1 else None}))
    if a.save:
        np.save(a.save, y)
    if os.path.exists(a.ref):
        ref = np.load(a.ref)
        print(json.dumps({"max_abs_diff": float(np.abs(y - ref).max()), "ref_max_abs": float(np.abs(ref).max()),
                          "mean_abs_diff": float(np.abs(y - ref).mean())}))


if __name__ == "__main__":
    main()
