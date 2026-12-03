"""Challenger C copy of challenger B's B-common/infer.py (+ --prop). Original docstring follows.

Bench-interface inference with separate OpenVINO encoder/decoder models (challenger B, "loading architecture").

    python infer.py --audio-list LIST --out OUT.jsonl --model DIR [--mode live|phased]
                    [--enc-parts N] [--enc-model DIR] [--enc-device CPU|GPU] [--dec-device CPU|GPU]
                    [--cache DIR|none] [--drop SEC] [--arenas N] [--warmup] [--no-loop-guard] [--work DIR]

Modes
  live    one process, encoder and decoder both resident; per segment: mel -> encoder -> greedy decode.
          What Taccuino's live transcription needs: latency per segment = encoder + decode.
  phased  (alias: twophase) a stdlib-only launcher runs one worker process per phase, one after the other, so only
          one model (part) is resident at any time:
            encoder phase(s): with --enc-parts N the encoder is split into N layer ranges
              (export_split.py: openvino_encoder_part{i}.xml in --enc-model); phase i loads only part i, runs it on
              every segment (mel for part 0, the previous part's hidden state from --work otherwise), writes the
              hidden states back to --work (f32 .npy, on disk) and exits; N=0 = the whole encoder in one phase;
            decoder phase: loads only the decoder, decodes every stored hidden state, writes OUT.jsonl.
          Fits a final/batch transcription of a meeting, not live captions.

Phase markers on stderr: PHASE ready (once, after the first model is loaded), PHASE encoder / PHASE decoder per
segment, PHASE idle. GPUMEM <MiB> = this process' drm-resident-system0 (informative).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, help="dir with openvino_decoder_model + tokenizer.json (+ encoder)")
    ap.add_argument("--enc-model", default=None, help="dir with the encoder IR(s) (default: --model)")
    ap.add_argument("--dec-model", default=None, help="dir with the decoder IR (default: --model)")
    ap.add_argument("--enc-parts", type=int, default=0, help="encoder split in N parts (phased mode)")
    ap.add_argument("--mode", default="live", choices=["live", "phased", "twophase"])
    ap.add_argument("--phase", default=None, help=argparse.SUPPRESS)  # internal: enc<i> | dec
    ap.add_argument("--enc-device", default="GPU")
    ap.add_argument("--dec-device", default="GPU")
    ap.add_argument("--cache", default="ov_cache", help="CACHE_DIR root ('none' = no cache)")
    ap.add_argument("--kv", default="none", help="KV_CACHE_PRECISION for the decoder (u8, f16, none=default)")
    ap.add_argument("--enc-precision", default="none", help="INFERENCE_PRECISION_HINT for the encoder")
    ap.add_argument("--dec-precision", default="none", help="INFERENCE_PRECISION_HINT for the decoder")
    ap.add_argument("--threads", type=int, default=0, help="INFERENCE_NUM_THREADS on CPU (0 = default)")
    ap.add_argument("--dec-threads", type=int, default=0, help="INFERENCE_NUM_THREADS for the decoder on CPU")
    ap.add_argument("--static", action="store_true", help="reshape encoder inputs to batch 1 (static shapes)")
    ap.add_argument("--no-loop-guard", action="store_true")
    ap.add_argument("--drop", type=float, default=0.0,
                    help="period (s) of madvise(DONTNEED) on the read-only mmapped model/cache files (0 = off)")
    ap.add_argument("--arenas", type=int, default=0, help="glibc M_ARENA_MAX (0 = default)")
    ap.add_argument("--warmup", action="store_true", help="one dummy inference per model before PHASE ready")
    ap.add_argument("--prop", action="append", default=[], help="extra plugin property KEY=VALUE (all models)")
    ap.add_argument("--work", default="work", help="hidden-state dir for phased mode (deleted at the end)")
    return ap.parse_args(argv)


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
    elif which == "dec" and a.dec_threads:
        p["INFERENCE_NUM_THREADS"] = a.dec_threads
    elif a.threads:
        p["INFERENCE_NUM_THREADS"] = a.threads
    prec = a.dec_precision if which == "dec" else a.enc_precision
    if prec != "none":
        p["INFERENCE_PRECISION_HINT"] = prec
    if which == "dec" and a.kv != "none":
        p["KV_CACHE_PRECISION"] = a.kv
    for kv in a.prop:
        k, v = kv.split("=", 1)
        p[k] = int(v) if v.lstrip("-").isdigit() else v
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
    model = x(a.model)
    enc_dir = x(a.enc_model) or model
    dec_dir = x(a.dec_model) or model
    phase = a.phase or "live"
    part = int(phase[3:]) if phase.startswith("enc") else None
    first_phase = phase in ("live", "enc0")
    work = x(a.work)

    core = ov.Core()
    dropper = None
    if a.drop > 0:
        roots = [model, enc_dir, dec_dir] + ([x(a.cache)] if a.cache != "none" else [])
        dropper = w.FileDropper(roots, a.drop)
    enc = dec = tok = None
    if phase == "live" or part is not None:
        name = (f"openvino_encoder_part{part}.xml" if a.enc_parts else "openvino_encoder_model.xml")
        enc = w.Encoder(core, os.path.join(enc_dir, name), a.enc_device,
                        props(a, a.enc_device, f"enc{part if a.enc_parts else ''}"), static=a.static)
    if phase in ("live", "dec"):
        dec = w.Decoder(core, os.path.join(dec_dir, "openvino_decoder_model.xml"), a.dec_device,
                        props(a, a.dec_device, "dec"), gen_cfg=model, loop_guard=not a.no_loop_guard)
        tok = w.Detok(model)
    if a.warmup:
        hw = None
        if enc is not None:
            inp = w.log_mel(np.zeros(16000, dtype=np.float32)) if part in (None, 0) else \
                np.zeros((1, 1500, 1280), dtype=np.float32)
            hw = enc(inp)
        if dec is not None:
            dec.greedy(hw if hw is not None and hw.shape[-1] == 1280 and phase == "live"
                       else np.zeros((1, 1500, 1280), dtype=np.float32), max_new=2)
            dec.steps = 0
        del hw
        if dropper:
            dropper.drop()
    w.malloc_trim()
    w.mark(f"GPUMEM {w.gpu_mib():.0f}")
    if first_phase:
        w.mark("PHASE ready")

    out = open(a.out, "w", encoding="utf-8") if dec is not None else None
    for i, f in enumerate(files):
        hp = os.path.join(work, f"{i:05d}.npy")
        if enc is not None:
            w.mark("PHASE encoder")
            inp = w.log_mel(load_audio(f)) if part in (None, 0) else np.load(hp)
            h = enc(inp)
            del inp
            if part is not None:
                np.save(hp, h)
                del h
                w.mark("PHASE idle")
                continue
        else:
            h = np.load(hp)
            os.remove(hp)
        w.mark("PHASE decoder")
        ids = dec.greedy(h)
        del h
        text = tok(ids)
        w.mark("PHASE idle")
        out.write(json.dumps({"id": w.stem(f), "text": text}, ensure_ascii=False) + "\n")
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
    """Phased: stdlib-only parent, one worker process per phase, strictly one after the other."""
    work = x(a.work)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    base = [sys.executable, os.path.abspath(__file__)] + sys.argv[1:]
    phases = [f"enc{i}" for i in range(max(a.enc_parts, 1))] + ["dec"]
    try:
        for ph in phases:
            r = subprocess.run(base + ["--phase", ph])
            if r.returncode:
                sys.exit(r.returncode)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    a = args()
    if a.mode in ("phased", "twophase") and a.phase is None:
        launcher(a)
    else:
        worker(a)
