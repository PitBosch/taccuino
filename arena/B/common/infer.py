"""Bench-interface inference with separate OpenVINO encoder/decoder models (challenger B, "loading architecture").

    python infer.py --audio-list LIST --out OUT.jsonl --model DIR [--mode live|twophase]
                    [--enc-device GPU|CPU] [--dec-device GPU|CPU] [--enc-model DIR] [--cache DIR|none]
                    [--kv u8|f16|none] [--no-loop-guard] [--work DIR]

Modes
  live      one process, encoder and decoder both resident, per segment: mel -> encoder -> greedy decode.
            (what Taccuino's live transcription needs: latency per segment = encoder + decode)
  twophase  the launcher (stdlib only, ~10 MB) runs two worker processes one after the other:
              1. encoder worker: loads only the encoder, encodes every file, writes the hidden states (f16 .npy)
                 to --work, exits;
              2. decoder worker: loads only the decoder, decodes every hidden state, writes OUT.jsonl, exits.
            Only one of the two models is resident at any time (fits the final transcription of a meeting, not
            live captions).

Phase markers on stderr: PHASE ready (after the first model load), PHASE encoder / PHASE decoder per file,
PHASE idle. GPUMEM <MiB> lines = this process' drm-resident-system0 (informative).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, help="dir with openvino_{encoder,decoder}_model + tokenizer.json")
    ap.add_argument("--enc-model", default=None, help="dir with an alternative openvino_encoder_model.xml")
    ap.add_argument("--dec-model", default=None, help="dir with an alternative openvino_decoder_model.xml")
    ap.add_argument("--mode", default="live", choices=["live", "twophase", "_enc", "_dec"])
    ap.add_argument("--enc-device", default="GPU")
    ap.add_argument("--dec-device", default="GPU")
    ap.add_argument("--cache", default="ov_cache", help="CACHE_DIR root ('none' = no cache)")
    ap.add_argument("--kv", default="none", help="KV_CACHE_PRECISION for the decoder (u8, f16, none=default)")
    ap.add_argument("--enc-precision", default="none", help="INFERENCE_PRECISION_HINT for the encoder")
    ap.add_argument("--dec-precision", default="none", help="INFERENCE_PRECISION_HINT for the decoder")
    ap.add_argument("--threads", type=int, default=0, help="INFERENCE_NUM_THREADS on CPU (0 = default)")
    ap.add_argument("--no-loop-guard", action="store_true")
    ap.add_argument("--drop", type=float, default=0.0,
                    help="period (s) of madvise(DONTNEED) on the read-only mmapped model/cache files (0 = off)")
    ap.add_argument("--arenas", type=int, default=0, help="glibc M_ARENA_MAX (0 = default)")
    ap.add_argument("--warmup", action="store_true", help="one dummy inference per model before PHASE ready")
    ap.add_argument("--work", default="work", help="hidden-state dir for twophase (deleted at the end)")
    return ap.parse_args()


def x(p):
    return os.path.abspath(os.path.expanduser(p)) if p else p


def props(a, device, which):
    p = {}
    if a.cache != "none":
        d = os.path.join(x(a.cache), f"{which}_{device}")
        os.makedirs(d, exist_ok=True)
        p["CACHE_DIR"] = d
    if device.startswith("GPU"):
        p.update(GPU_QUEUE_THROTTLE="LOW", GPU_HOST_TASK_PRIORITY="LOW")
    elif a.threads:
        p["INFERENCE_NUM_THREADS"] = a.threads
    prec = a.enc_precision if which == "enc" else a.dec_precision
    if prec != "none":
        p["INFERENCE_PRECISION_HINT"] = prec
    if which == "dec" and a.kv != "none":
        p["KV_CACHE_PRECISION"] = a.kv
    return p


def load_audio(f):
    import soundfile as sf
    audio, sr = sf.read(f, dtype="float32")
    assert sr == 16000, f
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio


def worker(a):
    sys.path.insert(0, HERE)
    import ctypes
    if a.arenas:
        ctypes.CDLL(None).mallopt(-8, a.arenas)  # M_ARENA_MAX, before OpenVINO starts its threads
    import numpy as np
    import openvino as ov
    import whisper_ov_common as w

    files = w.read_list(a.audio_list)
    core = ov.Core()
    model = x(a.model)
    enc_xml = os.path.join(x(a.enc_model) or model, "openvino_encoder_model.xml")
    dec_xml = os.path.join(x(a.dec_model) or model, "openvino_decoder_model.xml")
    enc = dec = tok = None
    if a.mode in ("live", "_enc"):
        enc = w.Encoder(core, enc_xml, a.enc_device, props(a, a.enc_device, "enc"))
    if a.mode in ("live", "_dec"):
        dec = w.Decoder(core, dec_xml, a.dec_device, props(a, a.dec_device, "dec"), gen_cfg=model,
                        loop_guard=not a.no_loop_guard)
        tok = w.Detok(model)
    dropper = None
    if a.drop > 0:
        roots = [model, x(a.enc_model) or model, x(a.dec_model) or model]
        if a.cache != "none":
            roots.append(x(a.cache))
        dropper = w.FileDropper(roots, a.drop)
    if a.warmup:
        if enc is not None:
            hw = enc(w.log_mel(np.zeros(16000, dtype=np.float32)))
        else:
            hw = np.zeros((1, 1500, 1280), dtype=np.float32)
        if dec is not None:
            dec.greedy(hw, max_new=2)
        del hw
        if dropper:
            dropper.drop()
    w.malloc_trim()
    w.mark(f"GPUMEM {w.gpu_mib():.0f}")
    if a.mode != "_dec":
        w.mark("PHASE ready")

    work = x(a.work)
    out = open(a.out, "w" if a.mode != "_enc" else "a", encoding="utf-8") if a.mode != "_enc" else None
    for i, f in enumerate(files):
        sid = w.stem(f)
        if enc is not None:
            w.mark("PHASE encoder")
            h = enc(w.log_mel(load_audio(f)))
            if a.mode == "_enc":
                np.save(os.path.join(work, f"{i:05d}.npy"), h.astype(np.float16))
                w.mark("PHASE idle")
                continue
        else:
            h = np.load(os.path.join(work, f"{i:05d}.npy")).astype(np.float32)
            os.remove(os.path.join(work, f"{i:05d}.npy"))
        w.mark("PHASE decoder")
        ids = dec.greedy(h)
        text = tok(ids)
        w.mark("PHASE idle")
        out.write(json.dumps({"id": sid, "text": text}, ensure_ascii=False) + "\n")
        out.flush()
        if a.arenas or a.drop:
            w.malloc_trim()
        if i % 10 == 0:
            w.mark(f"GPUMEM {w.gpu_mib():.0f}")
    w.mark(f"GPUMEM {w.gpu_mib():.0f}")
    if dec is not None:
        print(f"B-STATS loop_hits={dec.loop_hits} steps={dec.steps}", file=sys.stderr, flush=True)
    if out:
        out.close()


def launcher(a):
    """Two-phase: stdlib-only parent, one worker process per phase."""
    work = x(a.work)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    base = [sys.executable, os.path.abspath(__file__)] + [s for s in sys.argv[1:]]
    i = base.index("--mode")
    try:
        for phase in ("_enc", "_dec"):
            cmd = base[:i + 1] + [phase] + base[i + 2:]
            r = subprocess.run(cmd)
            if r.returncode:
                sys.exit(r.returncode)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    a = args()
    if a.mode == "twophase":
        launcher(a)
    else:
        worker(a)
