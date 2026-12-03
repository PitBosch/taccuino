"""Challenger F, "Turbo a misura": live Whisper on OpenVINO CPU with a dynamic-length encoder (ACFT turbo), the
encoder optionally split in layer ranges and rolled inside this one process, decoder resident.

    python infer.py --audio-list LIST --out OUT.jsonl --model DIR [--enc-mode full|roll] [--parts-dir DIR]
                    [--ctx dyn|30] [--pad 128] [--max-seg 15] [--slots 2] [--cache DIR|none] [--drop 0.02]

  --model      dir with openvino_decoder_model.xml, openvino_encoder_model.xml (full mode), vocab.json,
               generation_config.json
  --ctx dyn    encode only the real length: T = ceil(seconds * 50) + pad encoder frames (<= 1500); the log-mel is
               computed on the usual 30 s zero-padded window (same normalisation as stock) and cut to 2T frames.
               --ctx 30 = the stock 1500-frame window (control).
  --enc-mode full  the whole (dynamic) encoder compiled once, resident.
             roll  the encoder is split in N parts (--parts-dir, openvino_encoder_part{i}.xml, made by
                   dyn_encoder.split_dynamic). Per segment every part is compiled (or imported from CACHE_DIR),
                   run, and freed; a loader thread prepares part k+1 while part k runs. --slots bounds how many
                   compiled parts exist at once (2 = current + next).
  --max-seg S  clips longer than S seconds are cut at the quietest point of the last third (Taccuino's
               split_quiet) and the texts joined with a space.

Bench interface: PHASE ready after load; per file PHASE encoder / PHASE decoder / PHASE idle; one JSON line per file.
Greedy decoding, <|it|><|transcribe|><|notimestamps|>, suppress tokens, loop guard: B-common's Decoder.
"""
import argparse
import ctypes
import json
import math
import os
import queue
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--enc-model", default=None, help="dir of openvino_encoder_model.xml for full mode (default --model)")
    ap.add_argument("--enc-mode", default="full", choices=["full", "roll"])
    ap.add_argument("--parts-dir", default=None)
    ap.add_argument("--ctx", default="dyn", choices=["dyn", "30"])
    ap.add_argument("--pad", type=int, default=128)
    ap.add_argument("--max-seg", type=float, default=0.0)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--cache", default="none")
    ap.add_argument("--drop", type=float, default=0.02)
    ap.add_argument("--arenas", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--kv", default="none")
    ap.add_argument("--no-loop-guard", action="store_true")
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--stats", action="store_true", help="per-segment timing lines on stderr (F-SEG ...)")
    return ap.parse_args(argv)


def x(p):
    return os.path.abspath(os.path.expanduser(p)) if p else p


def load_audio(f):
    import soundfile as sf
    audio, sr = sf.read(f, dtype="float32")
    assert sr == 16000, f
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio


def split_quiet(a, max_secs, sr=16000):
    """Taccuino engines.split_quiet: pieces <= max_secs, each cut at the quietest point of its last third."""
    import numpy as np
    out, n, hop = [], int(max_secs * sr), sr // 20
    while a.size > n:
        lo = int(n * 2 / 3)
        frames = a[lo:n][: (n - lo) // hop * hop].reshape(-1, hop)
        cut = lo + int(np.argmin((frames ** 2).mean(axis=1))) * hop + hop // 2
        out.append(a[:cut])
        a = a[cut:]
    out.append(a)
    return out


class RollingEncoder:
    """Encoder parts compiled one after the other inside this process; at most `slots` compiled parts alive."""

    def __init__(self, core, parts_dir, props, slots=2, w=None):
        self.core, self.props, self.w = core, props, w
        names = [f for f in os.listdir(parts_dir) if f.startswith("openvino_encoder_part") and f.endswith(".xml")]
        names.sort(key=lambda f: int(f[len("openvino_encoder_part"):-4]))
        self.paths = [os.path.join(parts_dir, f) for f in names]
        self.slots = slots
        self.compile_s = 0.0
        self.wait_s = 0.0

    def _loader(self, q, sem, stop):
        for k, p in enumerate(self.paths):
            sem.acquire()
            if stop.is_set():
                return
            t = time.perf_counter()
            try:
                cm = self.core.compile_model(p, "CPU", self.props)
            except Exception as e:  # noqa: BLE001
                q.put(e)
                return
            self.compile_s += time.perf_counter() - t
            q.put(cm)

    def __call__(self, h):
        q, sem, stop = queue.Queue(), threading.Semaphore(self.slots), threading.Event()
        th = threading.Thread(target=self._loader, args=(q, sem, stop), daemon=True)
        th.start()
        try:
            for k in range(len(self.paths)):
                t = time.perf_counter()
                cm = q.get()
                self.wait_s += time.perf_counter() - t
                if isinstance(cm, Exception):
                    raise cm
                req = cm.create_infer_request()
                req.infer({0: h})
                h = req.get_output_tensor(0).data.copy()
                del req, cm
                if k % 2 == 1:
                    self.w.malloc_trim()
                sem.release()
        finally:
            stop.set()
            sem.release()
            th.join()
        return h


def main():
    a = args()
    if a.arenas:
        ctypes.CDLL(None).mallopt(-8, a.arenas)  # M_ARENA_MAX before OpenVINO starts its threads
    sys.path.insert(0, HERE)
    import numpy as np
    import openvino as ov
    import whisper_ov_common as w

    model = x(a.model)
    enc_dir = x(a.enc_model) or model
    core = ov.Core()

    def props(which):
        p = {}
        if a.cache != "none":
            d = os.path.join(x(a.cache), which)
            os.makedirs(d, exist_ok=True)
            p["CACHE_DIR"] = d
        if a.threads:
            p["INFERENCE_NUM_THREADS"] = a.threads
        if which == "dec" and a.kv != "none":
            p["KV_CACHE_PRECISION"] = a.kv
        return p

    roots = [model, enc_dir] + ([x(a.parts_dir)] if a.parts_dir else []) + ([x(a.cache)] if a.cache != "none" else [])
    dropper = w.FileDropper(roots, a.drop) if a.drop > 0 else None

    if a.enc_mode == "full":
        from dyn_encoder import make_dynamic
        m = core.read_model(os.path.join(enc_dir, "openvino_encoder_model.xml"))
        if a.ctx == "dyn":
            m = make_dynamic(m)
        cm = core.compile_model(m, "CPU", props("enc"))
        del m
        ereq = cm.create_infer_request()

        def encode(feats):
            ereq.infer({0: feats})
            return ereq.get_output_tensor(0).data.copy()
        roll = None
    else:
        roll = RollingEncoder(core, x(a.parts_dir), props("enc"), a.slots, w)
        encode = roll

    dec = w.Decoder(core, os.path.join(model, "openvino_decoder_model.xml"), "CPU", props("dec"), gen_cfg=model,
                    loop_guard=not a.no_loop_guard)
    tok = w.PyDetok(model)

    def feats_for(audio):
        mel = w.log_mel(audio)
        if a.ctx == "30":
            return mel
        t = min(1500, int(math.ceil(len(audio) / w.SR * 50)) + a.pad)
        return np.ascontiguousarray(mel[:, :, :2 * t])

    if a.warmup:
        h = encode(feats_for(np.zeros(w.SR, dtype=np.float32)))
        dec.greedy(h, max_new=2)
        dec.steps = 0
        del h
        if roll is not None:
            roll.compile_s = roll.wait_s = 0.0
    if dropper:
        dropper.drop()
    w.malloc_trim()
    w.mark("PHASE ready")

    files = w.read_list(a.audio_list)
    out = open(a.out, "w", encoding="utf-8")
    for f in files:
        audio = load_audio(f)
        pieces = split_quiet(audio, a.max_seg) if a.max_seg and len(audio) > a.max_seg * w.SR else [audio]
        texts = []
        t0 = time.perf_counter()
        enc_s = dec_s = 0.0
        w.mark("PHASE encoder")
        for j, piece in enumerate(pieces):
            te = time.perf_counter()
            h = encode(feats_for(piece))
            enc_s += time.perf_counter() - te
            if j == 0:  # one marker set per file (the harness measures PHASE encoder -> PHASE idle)
                w.mark("PHASE decoder")
            td = time.perf_counter()
            texts.append(tok(dec.greedy(h)))
            dec_s += time.perf_counter() - td
            del h
        text = " ".join(t for t in texts if t)
        out.write(json.dumps({"id": w.stem(f), "text": text}, ensure_ascii=False) + "\n")
        out.flush()
        w.mark("PHASE idle")
        if a.stats:
            extra = f" compile={roll.compile_s:.2f} wait={roll.wait_s:.2f}" if roll else ""
            w.mark(f"F-SEG dur={len(audio) / w.SR:.2f} pieces={len(pieces)} enc={enc_s:.2f} dec={dec_s:.2f} "
                   f"tot={time.perf_counter() - t0:.2f}{extra}")
            if roll:
                roll.compile_s = roll.wait_s = 0.0
        w.malloc_trim()
    out.close()
    print(f"F-STATS loop_hits={dec.loop_hits} steps={dec.steps}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
