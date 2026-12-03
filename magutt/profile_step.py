"""Time the parts of one training step (upper encoder, decoder, joint, TDT loss, backward) on cached activations.

    python profile_step.py --nemo M.nemo --cache CACHE --split 16 [--max-frames 600] [--n 3]
"""
import argparse
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ft_parakeet as F  # noqa: E402
from tdt_loss import tdt_loss  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", type=int, default=16)
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--band", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    m = F.load_model(a.nemo)
    mods, params = F.trainable_params(m, a.split)
    idx = F.load_index(a.cache)
    bl = F.batches(idx, a.max_frames, random.Random(0))
    lc = m.cfg.loss.tdt_kwargs
    for b in bl[:a.n]:
        H, lens, Y, ylens = F.collate(b)
        T = {}
        t0 = time.time()
        enc = F.upper_forward(m, H, lens, a.split)
        T["enc"] = time.time() - t0
        t0 = time.time()
        dec, tlen, _ = m.decoder(targets=Y, target_length=ylens)
        T["dec"] = time.time() - t0
        t0 = time.time()
        m.joint.log_softmax = False
        joint = m.joint.joint(enc.transpose(1, 2), dec.transpose(1, 2))
        T["joint"] = time.time() - t0
        t0 = time.time()
        loss = tdt_loss(joint, Y, lens, ylens, blank=m.decoder.blank_idx, durations=list(lc.durations),
                        sigma=float(lc.sigma))
        T["loss"] = time.time() - t0
        t0 = time.time()
        loss.backward()
        T["backward"] = time.time() - t0
        for p in params:
            p.grad = None
        if a.band:
            m.eval()
            tau = torch.full((len(b), Y.shape[1]), float("inf"))
            for i, r in enumerate(b):
                t = F.align_one(m, r, a.split)
                tau[i, :t.shape[0]] = t
            for mod in mods:
                mod.train()
            with torch.no_grad():
                m.eval()
                full = F.loss_on(m, H, lens, Y, ylens, a.split).item()
                band = F.loss_on_band(m, H, lens, Y, ylens, tau, a.split, a.band).item()
            for mod in mods:
                mod.train()
            t0 = time.time()
            lb = F.loss_on_band(m, H, lens, Y, ylens, tau, a.split, a.band)
            T["band_fwd"] = time.time() - t0
            t0 = time.time()
            lb.backward()
            T["band_bwd"] = time.time() - t0
            for p in params:
                p.grad = None
            print(f"  eval-mode loss full {full:.4f} band(W={a.band}) {band:.4f}", flush=True)
        print(f"B={len(b)} T={H.shape[1]} U={Y.shape[1]} joint={tuple(joint.shape)} " +
              " ".join(f"{k} {v:.2f}s" for k, v in T.items()), flush=True)


if __name__ == "__main__":
    main()
