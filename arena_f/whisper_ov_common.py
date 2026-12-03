"""Reusable building blocks for running Whisper (large-v3 / turbo) as two separate OpenVINO models, without
openvino_genai.WhisperPipeline.

    from whisper_ov_common import log_mel, Encoder, Decoder, Detok, mark

    enc = Encoder(core, model_dir / "openvino_encoder_model.xml", "GPU", props)
    dec = Decoder(core, model_dir / "openvino_decoder_model.xml", "GPU", props, gen_cfg=model_dir)
    tok = Detok(model_dir)
    h = enc(log_mel(audio))                 # [1, 1500, 1280] float32 (numpy)
    ids = dec.greedy(h)                     # generated token ids (no prompt, no EOS)
    text = tok(ids)

Pieces:
  * log_mel(audio): numpy re-implementation of WhisperFeatureExtractor (128 mel bins, 30 s window, n_fft 400,
    hop 160, Slaney mel filters, log10, max-8 dynamic range clamp, (x+4)/4). No torch/transformers import
    (they cost a lot of RSS). Checked against transformers.WhisperFeatureExtractor: see selftest().
  * Decoder: greedy decoding with the stateful optimum decoder IR (inputs input_ids, encoder_hidden_states,
    beam_idx; self/cross KV in internal state). Prompt <|startoftranscript|><|it|><|transcribe|><|notimestamps|>,
    suppress_tokens on every step, begin_suppress_tokens on the first generated step, stop at EOS or at
    max_length (448 tokens incl. the prompt), like openvino_genai's greedy Whisper path. Optional loop guard.
  * Detok: tokenizer.json via the `tokenizers` package (Rust, light), skip_special_tokens, strip().
  * gpu_mib(): this process' i915 drm-resident-system0 (GPU buffers in system RAM; not in RSS on an iGPU).
  * malloc_trim(): return freed glibc heap to the OS.

Author: challenger B (arena). Only code, no data.
"""
from __future__ import annotations

import ctypes
import glob
import json
import os
import sys
import time

import numpy as np

SR = 16000
N_FFT = 400
HOP = 160
N_SAMPLES = 30 * SR
N_FRAMES = 3000

SOT, EOT = 50258, 50257
TRANSCRIBE, NO_TIMESTAMPS = 50360, 50364
LANG_IT = 50274


def mark(s: str) -> None:
    print(s, file=sys.stderr, flush=True)


# ------------------------------------------------------------------ memory helpers

def gpu_mib(pid: str = "self") -> float:
    """drm-resident-system0 of a process, de-duplicated by drm-client-id (MiB)."""
    seen, tot = set(), 0
    for fd in glob.glob(f"/proc/{pid}/fdinfo/*"):
        try:
            txt = open(fd).read()
        except OSError:
            continue
        if "drm-resident-system0" not in txt:
            continue
        cid, val = None, 0
        for line in txt.splitlines():
            if line.startswith("drm-client-id:"):
                cid = line.split()[1]
            elif line.startswith("drm-resident-system0:"):
                p = line.split()
                val = int(p[1]) * {"KiB": 1024, "MiB": 2 ** 20, "B": 1}.get(p[2] if len(p) > 2 else "B", 1)
        if cid in seen:
            continue
        seen.add(cid)
        tot += val
    return tot / 2 ** 20


def rss_mib() -> float:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20


def malloc_trim() -> None:
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ features

def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    min_log_hz, min_log_mel, logstep = 1000.0, 15.0, 27.0 / np.log(6.4)
    mel = 3.0 * f / 200.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) * logstep, mel)


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    min_log_hz, min_log_mel, logstep = 1000.0, 15.0, np.log(6.4) / 27.0
    f = 200.0 * m / 3.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f)


def mel_filters(n_mels: int = 128) -> np.ndarray:
    """[n_freq=201, n_mels] Slaney-normalised triangular filters (same as transformers mel_filter_bank)."""
    n_freq = N_FFT // 2 + 1
    fft_freqs = np.linspace(0, SR // 2, n_freq)
    mel_pts = np.linspace(_hz_to_mel(0.0), _hz_to_mel(8000.0), n_mels + 2)
    filter_freqs = _mel_to_hz(mel_pts)
    fdiff = np.diff(filter_freqs)
    slopes = filter_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / fdiff[:-1]
    up = slopes[:, 2:] / fdiff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (filter_freqs[2:n_mels + 2] - filter_freqs[:n_mels])
    return (fb * enorm[None, :]).astype(np.float64)


_FILTERS: dict[int, np.ndarray] = {}


def log_mel(audio: np.ndarray, n_mels: int = 128) -> np.ndarray:
    """16 kHz mono float audio (<= 30 s) -> [1, n_mels, 3000] float32 log-mel, Whisper style."""
    if n_mels not in _FILTERS:
        _FILTERS[n_mels] = mel_filters(n_mels)
    x = np.zeros(N_SAMPLES, dtype=np.float64)
    a = np.asarray(audio, dtype=np.float64)[:N_SAMPLES]
    x[:a.shape[0]] = a
    x = np.pad(x, N_FFT // 2, mode="reflect")
    win = np.hanning(N_FFT + 1)[:-1]
    n = 1 + (x.shape[0] - N_FFT) // HOP
    frames = np.lib.stride_tricks.as_strided(x, (n, N_FFT), (x.strides[0] * HOP, x.strides[0]))
    spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2  # [3001, 201]
    mel = spec[:-1] @ _FILTERS[n_mels]                     # [3000, n_mels]
    logm = np.log10(np.maximum(mel, 1e-10))
    logm = np.maximum(logm, logm.max() - 8.0)
    logm = (logm + 4.0) / 4.0
    return np.ascontiguousarray(logm.T[None].astype(np.float32))


# ------------------------------------------------------------------ models

class Encoder:
    def __init__(self, core, xml, device="GPU", props=None, static=False):
        model = core.read_model(str(xml))
        if static:
            ps = model.input(0).get_partial_shape()
            model.reshape({0: [1] + [d.get_length() if d.is_static else (128 if i == 0 else 3000)
                                     for i, d in enumerate(list(ps)[1:])]})
        self.compiled = core.compile_model(model, device, props or {})
        del model
        self.req = self.compiled.create_infer_request()

    def __call__(self, feats: np.ndarray) -> np.ndarray:
        self.req.infer({0: feats})
        return self.req.get_output_tensor(0).data.copy()

    def release(self):
        self.req = None
        self.compiled = None


def _load_gen_cfg(model_dir):
    p = os.path.join(str(model_dir), "generation_config.json")
    with open(p) as f:
        return json.load(f)


def find_loop(ids: list[int], max_period: int = 40, min_span: int = 40, min_reps: int = 4) -> int:
    """If the tail of ids is a pattern of period p repeated >= max(min_reps, ceil(min_span/p)) times, return the
    index where the repeats beyond the first two copies start (the caller truncates there); else -1."""
    n = len(ids)
    for p in range(1, max_period + 1):
        reps = max(min_reps, -(-min_span // p))
        if n < p * reps:
            continue
        tail = ids[n - p:]
        if all(ids[n - (r + 1) * p:n - r * p] == tail for r in range(1, reps)):
            start = n - reps * p
            while start - p >= 0 and ids[start - p:start] == tail:
                start -= p
            return start + 2 * p
    return -1


class Decoder:
    """Greedy decoding with the stateful optimum Whisper decoder."""

    def __init__(self, core, xml, device="GPU", props=None, gen_cfg=None, language=LANG_IT,
                 loop_guard=True, max_length=None):
        model = core.read_model(str(xml))
        self.compiled = core.compile_model(model, device, props or {})
        del model
        self.req = self.compiled.create_infer_request()
        self.embeds = None
        if any("inputs_embeds" in i.get_names() for i in self.compiled.inputs):
            d = os.path.dirname(str(xml))
            self.embeds = tuple(np.load(os.path.join(d, f"embed_tokens_{k}.npy"), mmap_mode="r")
                                for k in ("q", "scale", "zp"))
        cfg = _load_gen_cfg(gen_cfg) if gen_cfg is not None else {}
        self.vocab = 51866
        self.suppress = np.array(cfg.get("suppress_tokens", []), dtype=np.int64)
        self.begin_suppress = np.array(cfg.get("begin_suppress_tokens", [220, EOT]), dtype=np.int64)
        self.max_length = max_length or cfg.get("max_length", 448)
        self.eot = cfg.get("eos_token_id", EOT)
        self.prompt = [cfg.get("decoder_start_token_id", SOT), language,
                       cfg.get("task_to_id", {}).get("transcribe", TRANSCRIBE),
                       cfg.get("no_timestamps_token_id", NO_TIMESTAMPS)]
        self.loop_guard = loop_guard
        self.beam0 = np.zeros(1, dtype=np.int32)
        self.first_step_s = 0.0
        self.loop_hits = 0
        self.steps = 0

    def greedy(self, hidden: np.ndarray, on_first_token=None, max_new=None) -> list[int]:
        req = self.req
        req.reset_state()
        ids = np.array([self.prompt], dtype=np.int64)
        out: list[int] = []
        t0 = time.perf_counter()
        for step in range(max_new or (self.max_length - len(self.prompt))):
            feed = {"input_ids": ids, "encoder_hidden_states": hidden, "beam_idx": self.beam0}
            if self.embeds is not None:
                feed["inputs_embeds"] = self.embed(ids)
            req.infer(feed)
            self.steps += 1
            logits = req.get_tensor("logits").data[0, -1].astype(np.float32, copy=True)
            if logits.shape[0] > self.vocab:
                logits = logits[:self.vocab]
            logits[self.suppress] = -np.inf
            if step == 0:
                logits[self.begin_suppress] = -np.inf
                self.first_step_s = time.perf_counter() - t0
                if on_first_token:
                    on_first_token()
            tok = int(np.argmax(logits))
            if tok == self.eot:
                break
            out.append(tok)
            if self.loop_guard and len(out) >= 40 and len(out) % 8 == 0:
                cut = find_loop(out)
                if cut >= 0:
                    self.loop_hits += 1
                    out = out[:cut]
                    break
            ids = np.array([[tok]], dtype=np.int64)
        return out

    def embed(self, ids: np.ndarray) -> np.ndarray:
        """Rows of the int8 token-embedding table, dequantised like the IR: (q - zp) * scale."""
        q, sc, zp = self.embeds
        flat = ids.reshape(-1)
        rows = (q[flat].astype(np.float32) - zp[flat].astype(np.float32)) * sc[flat]
        return rows.reshape(ids.shape + (q.shape[1],)).astype(np.float32)

    def release(self):
        self.req = None
        self.compiled = None


class FileDropper:
    """Background thread: madvise(MADV_DONTNEED) on the read-only file mappings (.bin/.blob) under `roots`.

    The CPU plugin repacks weights into anonymous buffers but the mmapped .bin pages stay mapped and count in RSS
    (idea and measurement: challenger A). Dropping them from the page tables leaves them in the page cache (not
    RSS); a later access re-faults from the cache, so it is always safe for read-only mappings.
    """

    def __init__(self, roots, period=0.05):
        import threading
        self.roots = [os.path.realpath(r) for r in roots if r]
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.period = period
        self.stop = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def drop(self):
        for line in open("/proc/self/maps"):
            parts = line.split(None, 5)
            if len(parts) < 6 or not parts[1].startswith("r-"):
                continue
            path = parts[5].strip()
            if not path.endswith((".bin", ".blob")) or not any(path.startswith(r) for r in self.roots):
                continue
            lo, hi = (int(v, 16) for v in parts[0].split("-"))
            self.libc.madvise(lo, hi - lo, 4)  # MADV_DONTNEED

    def _run(self):
        while not self.stop.wait(self.period):
            try:
                self.drop()
            except OSError:
                pass


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
        list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class PyDetok:
    """Pure-Python byte-level BPE detokenizer (vocab.json only): ~8 MB instead of ~30 MB for `tokenizers`."""

    def __init__(self, model_dir):
        with open(os.path.join(str(model_dir), "vocab.json"), encoding="utf-8") as f:
            vocab = json.load(f)
        self.id2tok = {i: t for t, i in vocab.items()}
        del vocab
        self.byte_of = {c: b for b, c in _bytes_to_unicode().items()}

    def __call__(self, ids: list[int]) -> str:
        s = "".join(self.id2tok.get(i, "") for i in ids if i < EOT)
        return bytes(self.byte_of[c] for c in s if c in self.byte_of).decode("utf-8", errors="replace").strip()


class Detok:
    def __init__(self, model_dir):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(os.path.join(str(model_dir), "tokenizer.json"))

    def __call__(self, ids: list[int]) -> str:
        ids = [i for i in ids if i < EOT]  # plain text tokens only
        return self.tok.decode(ids, skip_special_tokens=True).strip()


def read_list(path):
    return [l.strip() for l in open(path) if l.strip()]


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def selftest():
    """Compare log_mel with transformers' WhisperFeatureExtractor on random audio (dev only)."""
    from transformers import WhisperFeatureExtractor
    fe = WhisperFeatureExtractor(feature_size=128)
    rng = np.random.default_rng(0)
    for n in (SR * 3, SR * 17, N_SAMPLES):
        a = (rng.standard_normal(n) * 0.1).astype(np.float32)
        ref = fe(a, sampling_rate=SR, return_tensors="np").input_features
        mine = log_mel(a)
        print(n, ref.shape, mine.shape, float(np.abs(ref - mine).max()))


if __name__ == "__main__":
    selftest()
