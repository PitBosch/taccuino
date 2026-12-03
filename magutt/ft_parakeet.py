"""CPU fine-tuning of Parakeet TDT (NeMo) with a frozen lower encoder and cached activations.

The lower S conformer layers (plus preprocessor, subsampling, positional scaling) are frozen and run ONCE per clip
in eval mode; their output (T x 1024 at 12.5 Hz, fp16) is cached on disk. Training then runs only the top
(24 - S) layers + prediction network + joint + TDT loss on the cached activations, which makes CPU training
affordable. The weights keep their shapes, so the result converts to ggml with whisper.cpp's
convert-parakeet-to-ggml.py like the original model.

    ft_parakeet.py cache  --nemo M.nemo --manifest train.json --split 16 --out CACHE
    ft_parakeet.py train  --nemo M.nemo --cache CACHE --val-cache VCACHE --split 16 --run RUN --max-minutes 60
    ft_parakeet.py eval   --nemo M.nemo --val-cache VCACHE --split 16 [--ckpt RUN/last.pt] --out hyps.jsonl
    ft_parakeet.py export --nemo M.nemo --ckpt RUN/best.pt --out FT.nemo

Every heavy subcommand must run under `flock $ARENA/heavy.lock`. Training is resumable (RUN/last.pt) and stops
after --max-minutes, so it can be split into chunks that each take the lock.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def load_model(nemo):
    import logging
    from nemo.collections.asr.models import ASRModel
    from nemo.utils import logging as nlog
    nlog.setLevel(logging.ERROR)
    m = ASRModel.restore_from(nemo, map_location="cpu")
    m.eval()
    # deterministic preprocessing (no dither) so cached features are reproducible
    if hasattr(m.preprocessor, "featurizer"):
        m.preprocessor.featurizer.dither = 0.0
        m.preprocessor.featurizer.pad_to = 0
    return m


def read_manifest(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


# ------------------------------------------------------------------ frozen lower part

@torch.inference_mode()
def lower_forward(m, wav, split):
    import soundfile as sf
    x, sr = sf.read(wav, dtype="float32")
    assert sr == 16000
    if x.ndim > 1:
        x = x.mean(1)
    sig = torch.from_numpy(x)[None]
    ln = torch.tensor([sig.shape[1]])
    feats, flen = m.preprocessor(input_signal=sig, length=ln)
    enc = m.encoder
    h = feats.transpose(1, 2)
    h, flen = enc.pre_encode(x=h, lengths=flen)
    h, pos_emb = enc.pos_enc(x=h, cache_len=0)
    pad_mask, att_mask = enc._create_masks(att_context_size=enc.att_context_size, padding_length=flen.to(torch.int64),
                                           max_audio_length=h.size(1), offset=None, device=h.device)
    for layer in enc.layers[:split]:
        h = layer(x=h, att_mask=att_mask, pos_emb=pos_emb, pad_mask=pad_mask)
    return h[0]


def upper_forward(m, h, lens, split):
    """h: (B, T, D) cached lower activations (already positionally scaled); returns encoder output (B, D, T)."""
    enc = m.encoder
    _, pos_emb = enc.pos_enc(x=torch.zeros_like(h[:, :, :1]).expand_as(h), cache_len=0)
    pad_mask, att_mask = enc._create_masks(att_context_size=enc.att_context_size, padding_length=lens,
                                           max_audio_length=h.size(1), offset=None, device=h.device)
    for layer in enc.layers[split:]:
        h = layer(x=h, att_mask=att_mask, pos_emb=pos_emb, pad_mask=pad_mask)
    if enc.out_proj is not None:
        h = enc.out_proj(h)
    return h.transpose(1, 2)


def cmd_cache(a):
    torch.set_num_threads(a.threads)
    m = load_model(a.nemo)
    rows = read_manifest(a.manifest)
    os.makedirs(a.out, exist_ok=True)
    index, t0, audio_s = [], time.time(), 0.0
    for i, r in enumerate(rows):
        key = os.path.splitext(os.path.basename(r["audio_filepath"]))[0]
        path = os.path.join(a.out, key + ".npy")
        if not os.path.exists(path):
            h = lower_forward(m, r["audio_filepath"], a.split)
            np.save(path, h.numpy().astype(np.float16))
        ids = m.tokenizer.text_to_ids(r["text"])
        index.append({**r, "key": key, "cache": path, "tokens": ids})
        audio_s += r["duration"]
        if (i + 1) % 100 == 0:
            el = time.time() - t0
            log(f"cached {i + 1}/{len(rows)}  {audio_s / 3600:.2f} h audio in {el / 60:.1f} min (RTF {el / audio_s:.3f})")
    with open(os.path.join(a.out, "index.json"), "w", encoding="utf-8") as f:
        for r in index:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"done: {len(index)} clips, {audio_s / 3600:.2f} h, {(time.time() - t0) / 60:.1f} min")


# ------------------------------------------------------------------ training

def trainable_params(m, split):
    for p in m.parameters():
        p.requires_grad_(False)
    mods = [m.encoder.layers[i] for i in range(split, len(m.encoder.layers))] + [m.decoder, m.joint]
    params = []
    for mod in mods:
        for p in mod.parameters():
            p.requires_grad_(True)
            params.append(p)
    return mods, params


def trainable_state(m, split):
    sd = m.state_dict()
    keep = [f"encoder.layers.{i}." for i in range(split, len(m.encoder.layers))] + ["decoder.", "joint."]
    return {k: v.clone() for k, v in sd.items() if any(k.startswith(p) for p in keep)}


def batches(index, max_frames, rng):
    """Length-bucketed batches with at most max_frames total encoder frames (T x B)."""
    items = sorted(index, key=lambda r: r["T"])
    out, cur = [], []
    for r in items:
        if cur and (len(cur) + 1) * r["T"] > max_frames:
            out.append(cur)
            cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    rng.shuffle(out)
    return out


def collate(batch, time_mask=0.0, rng=None):
    hs = [torch.from_numpy(np.load(r["cache"]).astype(np.float32)) for r in batch]
    T = max(h.shape[0] for h in hs)
    H = torch.zeros(len(hs), T, hs[0].shape[1])
    for i, h in enumerate(hs):
        H[i, :h.shape[0]] = h
        if time_mask > 0 and rng is not None:  # mask a few short spans of the cached activations
            n = h.shape[0]
            for _ in range(max(1, int(n * time_mask / 5))):
                s = rng.randrange(0, max(1, n - 5))
                H[i, s:s + rng.randint(1, 5)] = 0
    lens = torch.tensor([h.shape[0] for h in hs], dtype=torch.int64)
    U = max(len(r["tokens"]) for r in batch)
    Y = torch.zeros(len(batch), U, dtype=torch.int64)
    for i, r in enumerate(batch):
        Y[i, :len(r["tokens"])] = torch.tensor(r["tokens"])
    ylens = torch.tensor([len(r["tokens"]) for r in batch], dtype=torch.int64)
    return H, lens, Y, ylens


def loss_on(m, H, lens, Y, ylens, split):
    enc = upper_forward(m, H, lens, split)
    dec, tlen, _ = m.decoder(targets=Y, target_length=ylens)
    joint = m.joint.joint(enc.transpose(1, 2), dec.transpose(1, 2))
    return m.loss(log_probs=joint, targets=Y, input_lengths=lens, target_lengths=tlen)


def load_index(cache_dir, max_tokens_per_frame=1.0):
    idx = read_manifest(os.path.join(cache_dir, "index.json"))
    keep = []
    for r in idx:
        r["T"] = int(np.load(r["cache"], mmap_mode="r").shape[0])
        if 0 < len(r["tokens"]) <= r["T"] * max_tokens_per_frame:
            keep.append(r)
    return keep


def cmd_train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    m = load_model(a.nemo)
    os.makedirs(a.run, exist_ok=True)
    mods, params = trainable_params(m, a.split)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))
    state = {"step": 0, "epoch": 0, "best": None, "history": []}
    last = os.path.join(a.run, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        log(f"resumed at step {state['step']} epoch {state['epoch']}")
    with open(os.path.join(a.run, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)
    index = load_index(a.cache)
    if a.limit_hours:
        rng0 = random.Random(0)
        rng0.shuffle(index)
        acc, sub = 0.0, []
        for r in index:
            if acc >= a.limit_hours * 3600:
                break
            sub.append(r)
            acc += r["duration"]
        index = sub
    log(f"train clips {len(index)} ({sum(r['duration'] for r in index) / 3600:.2f} h), "
        f"trainable params {sum(p.numel() for p in params) / 1e6:.1f} M")
    t_start = time.time()
    rng = random.Random(a.seed + state["epoch"])
    total_steps = a.max_steps

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        prog = min(1.0, (step - a.warmup) / max(1, total_steps - a.warmup))
        return a.lr * (a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))

    def save(path):
        torch.save({"model": trainable_state(m, a.split), "opt": opt.state_dict(), "state": state}, path + ".tmp")
        os.replace(path + ".tmp", path)

    done = False
    while not done:
        bl = batches(index, a.max_frames, random.Random(a.seed * 1000 + state["epoch"]))
        start_b = state.get("batch_in_epoch", 0)
        for bi in range(start_b, len(bl)):
            for mod in mods:
                mod.train()
            m.encoder.layers[:a.split].eval()
            H, lens, Y, ylens = collate(bl[bi], a.time_mask, rng)
            for g in opt.param_groups:
                g["lr"] = lr_at(state["step"])
            t0 = time.time()
            loss = loss_on(m, H, lens, Y, ylens, a.split)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
            opt.step()
            state["step"] += 1
            state["batch_in_epoch"] = bi + 1
            dt = time.time() - t0
            audio = sum(r["duration"] for r in bl[bi])
            if state["step"] % a.log_every == 0:
                log(f"step {state['step']} ep {state['epoch']} loss {loss.item():.4f} gnorm {gn:.2f} "
                    f"lr {lr_at(state['step']):.2e} bs {len(bl[bi])} {dt:.2f}s/step ({audio / dt:.1f} audio-s/s)")
            if a.val_every and state["step"] % a.val_every == 0:
                v = evaluate(m, a, tag=f"step{state['step']}")
                state["history"].append({"step": state["step"], **v})
                if state["best"] is None or v["wer_silver"] < state["best"]["wer_silver"]:
                    state["best"] = {"step": state["step"], **v}
                    save(os.path.join(a.run, "best.pt"))
                save(last)
            if state["step"] >= total_steps:
                done = True
                break
            if (time.time() - t_start) / 60 > a.max_minutes:
                save(last)
                log(f"chunk time limit reached at step {state['step']}; resume to continue")
                return
        else:
            state["epoch"] += 1
            state["batch_in_epoch"] = 0
    v = evaluate(m, a, tag=f"step{state['step']}")
    state["history"].append({"step": state["step"], **v})
    if state["best"] is None or v["wer_silver"] < state["best"]["wer_silver"]:
        state["best"] = {"step": state["step"], **v}
        save(os.path.join(a.run, "best.pt"))
    save(last)
    log(f"finished at step {state['step']}; best {state['best']}")


# ------------------------------------------------------------------ evaluation

def wer_pair(refs, hyps):
    sys.path.insert(0, os.path.expanduser("~/.cache/taccuino-bench/arena/bench"))
    from normalize import normalize
    import jiwer
    R, Hh = [], []
    for r, h in zip(refs, hyps):
        rn = normalize(r)
        if rn.strip():
            R.append(rn)
            Hh.append(normalize(h) or "")
    return jiwer.wer(R, Hh)


@torch.inference_mode()
def decode_cached(m, rows, split):
    m.eval()
    hyps = []
    for r in rows:
        h = torch.from_numpy(np.load(r["cache"]).astype(np.float32))[None]
        lens = torch.tensor([h.shape[1]])
        enc = upper_forward(m, h, lens, split)
        out = m.decoding.rnnt_decoder_predictions_tensor(encoder_output=enc, encoded_lengths=lens,
                                                         return_hypotheses=False)
        hy = out[0] if isinstance(out, tuple) else out
        hy = hy[0]
        hyps.append(hy.text if hasattr(hy, "text") else str(hy))
    return hyps


def evaluate(m, a, tag=""):
    rows = read_manifest(os.path.join(a.val_cache, "index.json"))
    t0 = time.time()
    hyps = decode_cached(m, rows, a.split)
    v = {"wer_silver": wer_pair([r["text"] for r in rows], hyps)}
    if all("turbo" in r for r in rows):
        v["wer_turbo"] = wer_pair([r["turbo"] for r in rows], hyps)
    log(f"VAL {tag}: " + " ".join(f"{k} {x:.4f}" for k, x in v.items()) + f" ({time.time() - t0:.0f}s)")
    if getattr(a, "run", None):
        with open(os.path.join(a.run, f"val_{tag}.jsonl"), "w", encoding="utf-8") as f:
            for r, h in zip(rows, hyps):
                f.write(json.dumps({"id": r.get("id", r["key"]), "text": h}, ensure_ascii=False) + "\n")
    m.train()
    return v


def cmd_eval(a):
    torch.set_num_threads(a.threads)
    m = load_model(a.nemo)
    if a.ckpt:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model"], strict=False)
    a.run = None
    v = evaluate(m, a, tag="eval")
    print(json.dumps(v))


def cmd_export(a):
    m = load_model(a.nemo)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    missing = m.load_state_dict(ck["model"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    m.save_to(a.out)
    log(f"saved {a.out} (from step {ck['state']['step']})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cache", "train", "eval", "export"):
        p = sub.add_parser(name)
        p.add_argument("--nemo", required=True)
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--split", type=int, default=16)
        if name == "cache":
            p.add_argument("--manifest", required=True)
            p.add_argument("--out", required=True)
        if name in ("train", "eval"):
            p.add_argument("--val-cache", required=True)
        if name == "train":
            p.add_argument("--cache", required=True)
            p.add_argument("--run", required=True)
            p.add_argument("--lr", type=float, default=5e-5)
            p.add_argument("--min-lr-ratio", type=float, default=0.1)
            p.add_argument("--wd", type=float, default=1e-3)
            p.add_argument("--warmup", type=int, default=50)
            p.add_argument("--max-steps", type=int, default=1000)
            p.add_argument("--max-frames", type=int, default=1200, help="encoder frames per batch (12.5/s)")
            p.add_argument("--clip", type=float, default=1.0)
            p.add_argument("--time-mask", type=float, default=0.0)
            p.add_argument("--val-every", type=int, default=200)
            p.add_argument("--log-every", type=int, default=10)
            p.add_argument("--max-minutes", type=float, default=60)
            p.add_argument("--limit-hours", type=float, default=0)
            p.add_argument("--seed", type=int, default=1)
        if name == "eval":
            p.add_argument("--ckpt")
        if name == "export":
            p.add_argument("--ckpt", required=True)
            p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"cache": cmd_cache, "train": cmd_train, "eval": cmd_eval, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
