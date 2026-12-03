"""Challenger D: Whisper large-v3-turbo on OpenVINO with the encoder layer weights streamed from disk.

- Encoder: the stem (conv1, conv2, positions) and the final layer norm are small resident models; ONE encoder layer
  is compiled with its per-layer constants as Parameters and run 32 times, each layer's weights read with preadv()
  from openvino_encoder_model.bin into 2 buffers by a thread while the device computes the previous layer.
  `post_scale` (for an encoder requantized with zero point 128, see export.py): the zero points are equal in every
  layer and stay Constants, the per-row scale is applied after the MatMul, so the GPU keeps its int8 kernel.
- Decoder: the stock stateful openvino_decoder_model, resident, custom greedy loop (forced <|it|>, transcribe,
  no timestamps; suppress_tokens / begin_suppress_tokens from generation_config.json, like WhisperPipeline).
- Features: Whisper log-mel (128 bins) in numpy, mel filters precomputed by export.py (mel_filters.npy).
- Detokenizer: byte-level BPE vocab.json in pure Python.
No torch / transformers at inference time.
"""
import json
import os
import queue
import re
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np

LAYER_OUT = "__module.layers.{}/aten::add/Add_1"
STEM_OUT = "aten::add/Add"  # conv stem + positional embedding
SR, N_FFT, HOP, N_SAMPLES = 16000, 400, 160, 480000


def _const_offsets(xml_path: str) -> dict:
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


def device_config(device: str, cache_dir: str | None) -> dict:
    cfg = {}
    if device.startswith("GPU"):
        cfg.update(GPU_QUEUE_THROTTLE="LOW", GPU_HOST_TASK_PRIORITY="LOW")
    if cache_dir:
        cfg["CACHE_DIR"] = cache_dir
    return cfg


class StreamedEncoder:
    def __init__(self, core, encoder_dir: str, device: str = "GPU", cache_dir: str | None = None,
                 post_scale: bool = False, usm: bool = True, extra_cfg: dict | None = None,
                 n_requests: int | None = None, split: bool | None = None):
        import openvino as ov
        from openvino import opset13 as ops
        self.ov = ov
        xml = os.path.join(encoder_dir, "openvino_encoder_model.xml")
        self.bin = os.path.join(encoder_dir, "openvino_encoder_model.bin")
        offsets = _const_offsets(xml)
        cfg = device_config(device, cache_dir)
        cfg.update(extra_cfg or {})
        full = core.read_model(xml)
        ordered = full.get_ordered_ops()
        pos = {id(o): i for i, o in enumerate(ordered)}
        by_name = {o.get_friendly_name(): o for o in ordered}
        self.n_layers = sum(1 for n in by_name if re.fullmatch(r"__module\.layers\.\d+/aten::add/Add_1", n))
        hidden = by_name[STEM_OUT].get_output_partial_shape(0)

        def layer_consts(i):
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
        varying = []
        for k in range(len(sig)):
            d0 = per_layer[0][k].get_data()
            if any(not np.array_equal(d0, per_layer[i][k].get_data()) for i in range(1, self.n_layers)):
                varying.append(k)
        scales = [k for k in varying if _kind(per_layer[0][k]) == "scale"] if post_scale else []
        if post_scale:
            assert not any(_kind(per_layer[0][k]) == "zp" for k in varying), "zero points differ: requantize first"
        streamed = [k for k in varying if k not in scales]
        self.resident = [[] for _ in range(self.n_layers)]
        self.plan = []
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
        stem_res = ops.result(stem.output(0))
        stem_model = ov.Model([stem_res], [full.get_parameters()[0]], "stem")
        fin_in = ops.parameter(hidden, ov.Type.f32, name="final_in")
        for t in list(last.output(0).get_target_inputs()):
            t.replace_source_output(fin_in.output(0))
        final_model = ov.Model([full.get_results()[0]], [fin_in], "final_norm")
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
            cmin = s_all.min(axis=0)
            mul = next(iter(c.output(0).get_target_inputs())).get_node()
            conv = next(iter(mul.output(0).get_target_inputs())).get_node()
            mm = next(iter(conv.output(0).get_target_inputs())).get_node()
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
        # split (off by default): the layer runs as 2 models, attention block then MLP block, so that only one block's
        # decompressed weights and activations are allocated at a time
        split = False if split is None else split  # measured on CPU: +29 MB, no saving
        gidx = {id(p): g for g, p in enumerate(params)}

        def reachable_params(res):
            seen, found, stack = set(), [], [res]
            while stack:
                n = stack.pop()
                if id(n) in seen:
                    continue
                seen.add(id(n))
                if n.get_type_name() == "Parameter" and id(n) in gidx:
                    found.append(n)
                stack.extend(inp.get_source_output().get_node() for inp in n.inputs())
            return sorted(found, key=lambda p: gidx[id(p)])

        seg_models = []
        if split:
            mid = by_name["__module.layers.0/aten::add/Add"]  # residual after self-attention
            res_a = ops.result(mid.output(0))
            h_mid = ops.parameter(hidden, ov.Type.f32, name="hidden_mid")
            for t in list(mid.output(0).get_target_inputs()):
                if t.get_node() is not res_a:
                    t.replace_source_output(h_mid.output(0))
            res_b = ops.result(l0_out.output(0))
            pa, pb = reachable_params(res_a), reachable_params(res_b)
            seg_models.append((ov.Model([res_a], [x_in] + pa, "attn"), [gidx[id(p)] for p in pa]))
            seg_models.append((ov.Model([res_b], [h_mid] + pb, "mlp"), [gidx[id(p)] for p in pb]))
        else:
            seg_models.append((ov.Model([ops.result(l0_out.output(0))], [x_in] + params, "layer"),
                               list(range(len(params)))))
        del full, by_name, per_layer, ordered
        self.stem = core.compile_model(stem_model, device, cfg)
        self.final = core.compile_model(final_model, device, cfg)
        # GPU: 2 requests per block in ping-pong keep the hidden state on the device; CPU: every request has its own
        # activation memory, so 1 request and a host copy of the hidden state (7.7 MB) per block
        n_requests = n_requests or (2 if device.startswith("GPU") else 1)
        self.segments = []
        for m, idx in seg_models:
            cm = core.compile_model(m, device, cfg)
            self.segments.append((cm, [cm.create_infer_request() for _ in range(n_requests)], idx))
        del stem_model, final_model, seg_models
        self.r_stem = self.stem.create_infer_request()
        self.h_host = None if n_requests > 1 else np.empty((1, 1500, 1280), dtype=np.float32)
        self.r_final = self.final.create_infer_request()
        self.fd = os.open(self.bin, os.O_RDONLY)
        ctx = core.get_default_context(device) if (usm and device.startswith("GPU")) else None
        self.bufs = [self._alloc(ctx) for _ in range(2)]
        self.res_tensors = [[ov.Tensor(a) for a in row] for row in self.resident]
        self.io_wait = self.io_time = 0.0

    def _alloc(self, ctx):
        out = []
        for off, size, dt, shape in self.plan[0]:
            if ctx is not None:
                out.append(ctx.create_host_tensor(self.ov.Type(dt), self.ov.Shape(list(shape))))
            else:
                out.append(self.ov.Tensor(np.empty(shape, dtype=dt), shared_memory=True))
        return out

    def _read(self, i: int, tensors):
        t = time.time()
        for (off, size, dt, shape), tt in zip(self.plan[i], tensors):
            mv = memoryview(tt.data.reshape(-1).view(np.uint8))
            got = os.preadv(self.fd, [mv], off)
            assert got == size, (got, size)
        self.io_time += time.time() - t

    def __call__(self, features: np.ndarray):
        """features [1, 128, 3000] -> output Tensor [1, 1500, 1280] (owned by the encoder until the next call)."""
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
            for _, reqs, idx in self.segments:
                r = reqs[i % len(reqs)]
                if self.h_host is not None:  # single request: its output is overwritten by the next inference
                    np.copyto(self.h_host, h.data)
                    h = self.ov.Tensor(self.h_host, shared_memory=True)
                r.set_input_tensor(0, h)
                for j, g in enumerate(idx):
                    r.set_input_tensor(j + 1, self.bufs[b][g] if g < nw else self.res_tensors[i][g - nw])
                r.infer()
                h = r.get_output_tensor(0)
            free.put(b)
        th.join()
        self.r_final.set_input_tensor(0, h)
        self.r_final.infer()
        return self.r_final.get_output_tensor(0)


# ------------------------------------------------------------------ memory housekeeping

def drop_mapped_pages(name_part: str) -> int:
    """madvise(MADV_DONTNEED) on this process' read-only file mappings whose path contains `name_part`.

    OpenVINO keeps the IR .bin mmap-ed; once the plugin has made its own (repacked / device) copy of the weights the
    mapped pages are only cache, but they stay in our RSS. Dropping them is safe: they are clean file pages, and if
    the runtime touches them again (e.g. a Gather on the int8 embedding) the kernel faults them back in from the page
    cache / disk. Returns the bytes advised."""
    import ctypes
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    total = 0
    for line in open("/proc/self/maps"):
        parts = line.split()
        if len(parts) < 6 or name_part not in parts[5] or "w" in parts[1]:
            continue
        lo, hi = (int(v, 16) for v in parts[0].split("-"))
        if libc.madvise(ctypes.c_void_p(lo), hi - lo, 4) == 0:  # MADV_DONTNEED
            total += hi - lo
    return total


class PageDropper:
    """While active, drops the mapped pages of `name_part` every `period` s (the plugin repacks the weights at the
    first inference: without this, the mmap-ed original and the repacked copy are both in RSS at that moment)."""

    def __init__(self, name_part: str, period: float = 0.02):
        self.name_part, self.period = name_part, period
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.wait(self.period):
            drop_mapped_pages(self.name_part)

    def __enter__(self):
        self.th.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.th.join()
        drop_mapped_pages(self.name_part)


def malloc_trim():
    import ctypes
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


# ------------------------------------------------------------------ features

def log_mel(x: np.ndarray, filters: np.ndarray) -> np.ndarray:
    """Whisper log-mel spectrogram, as transformers' WhisperFeatureExtractor (numpy path): [1, n_mels, 3000]."""
    x = np.asarray(x, dtype=np.float32)[:N_SAMPLES]
    x = np.pad(x, (0, N_SAMPLES - x.size))
    x = np.pad(x, (N_FFT // 2, N_FFT // 2), mode="reflect").astype(np.float64)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)  # periodic hann
    n_frames = 1 + (x.size - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * window, axis=1)) ** 2  # [frames, 201]
    mel = filters.T.astype(np.float64) @ spec.T if filters.shape[0] == spec.shape[1] else filters @ spec.T
    mel = np.log10(np.maximum(mel, 1e-10))[:, :-1]
    mel = np.maximum(mel, mel.max() - 8.0)
    return ((mel + 4.0) / 4.0).astype(np.float32)[None]


# ------------------------------------------------------------------ tokens

def _bytes_to_unicode() -> dict:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class Detokenizer:
    def __init__(self, model_dir: str):
        vocab = json.load(open(os.path.join(model_dir, "vocab.json"), encoding="utf-8"))
        added = os.path.join(model_dir, "added_tokens.json")
        if os.path.exists(added):
            vocab.update(json.load(open(added, encoding="utf-8")))
        self.id2tok = {i: t for t, i in vocab.items()}
        self.byte = _bytes_to_unicode()
        self.first_special = 50257  # <|endoftext|>: everything from here on is special

    def __call__(self, ids) -> str:
        bs = bytearray()
        for i in ids:
            if i >= self.first_special:
                continue
            bs.extend(self.byte[ch] for ch in self.id2tok[i])
        return bs.decode("utf-8", errors="replace")


# ------------------------------------------------------------------ decoder

def untie_embedding(model) -> int:
    """The int8 token embedding is shared by the input Gather and the output projection (lm_head) through ONE
    decompression chain (Convert/Subtract/Multiply/Convert). Then the plugins cannot use their compressed kernels
    and fold it to a float copy (51866 x 1280: ~250 MB in f32 on the CPU). Give the Gather its own chain (same u8
    Constant, no extra weights)."""
    n_fixed = 0
    for mm in [o for o in model.get_ordered_ops() if o.get_type_name() == "MatMul"]:
        w = mm.input_value(1).get_node()
        users = [t.get_node() for t in w.output(0).get_target_inputs()]
        gathers = [u for u in users if u.get_type_name() == "Gather"]
        if not gathers or w.get_type_name() != "Convert":
            continue
        # rebuild the chain bottom-up for the Gather
        chain, n = [], w
        while n.get_type_name() != "Constant":
            chain.append(n)
            n = n.input_value(0).get_node()
        from openvino import opset13 as ops
        new = n.output(0)
        for node in reversed(chain):
            t = node.get_type_name()
            if t == "Convert":
                new = ops.convert(new, node.get_attributes()["destination_type"]).output(0)
            elif t == "Subtract":
                new = ops.subtract(new, node.input_value(1)).output(0)
            elif t == "Multiply":
                new = ops.multiply(new, node.input_value(1)).output(0)
            else:
                raise RuntimeError(f"unexpected op in the embedding decompression: {t}")
        for g in gathers:
            for inp in g.inputs():
                if inp.get_source_output().get_node() is w:
                    inp.replace_source_output(new)
        n_fixed += 1
    return n_fixed


class GreedyDecoder:
    def __init__(self, core, model_dir: str, device: str, cache_dir: str | None = None, language: str = "it",
                 untie: bool = True, drop_pages: bool = True):
        gc_ = json.load(open(os.path.join(model_dir, "generation_config.json")))
        self.sot = gc_["decoder_start_token_id"]
        self.eot = gc_["eos_token_id"]
        self.prefix = [self.sot, gc_["lang_to_id"][f"<|{language}|>"], gc_["task_to_id"]["transcribe"],
                       gc_["no_timestamps_token_id"]]
        self.max_len = gc_.get("max_length", 448)
        self.suppress = np.array(gc_.get("suppress_tokens", []), dtype=np.int64)
        self.begin_suppress = np.array(gc_.get("begin_suppress_tokens", []), dtype=np.int64)
        model = core.read_model(os.path.join(model_dir, "openvino_decoder_model.xml"))
        self.untied = untie_embedding(model) if untie else 0
        self.compiled = core.compile_model(model, device, device_config(device, cache_dir))
        del model
        self.drop_pages = drop_pages
        self.req = self.compiled.create_infer_request()
        n_vocab = self.compiled.output("logits").get_partial_shape()[2].get_length()
        self.mask = np.zeros(n_vocab, dtype=bool)  # like WhisperPipeline without timestamps: suppress_tokens only
        self.mask[self.suppress] = True

    def __call__(self, enc_out, on_first=None, audio_s: float | None = None) -> list[int]:
        if not self.drop_pages:
            return self._decode(enc_out, on_first, audio_s)
        with PageDropper("openvino_decoder_model.bin"):
            return self._decode(enc_out, on_first, audio_s)

    # repetition guard (greedy Whisper can loop on a phrase until the 448-token limit): stop when the last
    # REP_MIN_TOKENS+ tokens are >= 3 copies of the same chunk (period <= REP_MAX_PERIOD) and keep one copy;
    # and at most TOKENS_PER_S * audio seconds + 16 tokens (Italian speech is ~3-4 tokens/s)
    REP_MAX_PERIOD, REP_MIN_TOKENS, TOKENS_PER_S = 40, 40, 10

    @classmethod
    def _repeat_cut(cls, out: list[int]) -> int | None:
        n = len(out)
        for p in range(1, min(cls.REP_MAX_PERIOD, n // 3) + 1):
            k = 1
            while (k + 1) * p <= n and out[n - (k + 1) * p:n - k * p] == out[n - p:]:
                k += 1
            if k >= 3 and k * p >= cls.REP_MIN_TOKENS:
                return n - (k - 1) * p  # keep the first copy
        return None

    def _decode(self, enc_out, on_first=None, audio_s: float | None = None) -> list[int]:
        import openvino as ov
        r = self.req
        r.reset_state()
        r.set_tensor("encoder_hidden_states", enc_out)
        r.set_tensor("beam_idx", ov.Tensor(np.zeros(1, dtype=np.int32)))
        ids = list(self.prefix)
        cur = np.array([ids], dtype=np.int64)
        out = []
        cap = self.max_len if audio_s is None else min(self.max_len, len(ids) + int(self.TOKENS_PER_S * audio_s) + 16)
        while len(ids) < cap:
            r.set_tensor("input_ids", ov.Tensor(cur))
            r.infer()
            logits = r.get_tensor("logits").data[0, -1].copy()
            logits[self.mask] = -np.inf
            if not out:
                logits[self.begin_suppress] = -np.inf
                if on_first:
                    on_first()
            tok = int(np.argmax(logits))
            if tok == self.eot:
                break
            out.append(tok)
            ids.append(tok)
            cut = self._repeat_cut(out)
            if cut is not None:
                self.guard_hits = getattr(self, "guard_hits", 0) + 1
                return out[:cut]
            cur = np.array([[tok]], dtype=np.int64)
        return out
