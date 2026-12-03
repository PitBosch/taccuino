"""LiteASR calibration (port of efeslab/LiteASR src/compress.py, commit da5be85) to HF transformers on CPU.

LiteASR collects the OUTPUT activations Y of every encoder linear (q, k, v, out, fc1, fc2) on calibration audio
with the ORIGINAL model, runs PCA on them and replaces W by the rank-k chain (W V_k) V_k^T. The original code keeps
every activation in memory and runs the SVD on CUDA; here the PCA is computed from streamed second moments
(centered covariance -> eigh), which gives the same principal directions and spectrum (S^2 = eigenvalues * N),
one encoder layer at a time (hidden states of all clips cached between layers), so it fits in ~6 GB of RAM.

Output: <out>/layerNN.pt with {name: (eigvals_desc fp64, eigvecs fp32 [d, d], mean fp64)} for the 6 linears.
Thresholds are applied later by lite_build.py (no recalibration needed per threshold).

    python lite_calib.py --model <HF dir of openai/whisper-large-v3-turbo> --list calib.list --out stats/

Run under: flock $ARENA/heavy.lock
"""
import argparse
import os
import time

import numpy as np
import soundfile as sf
import torch

LINEARS = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--weightings", default="all",
                    help="comma list: all (LiteASR: every encoder frame incl. the 30 s zero padding), "
                         "speech (only frames inside the audio), mix (speech and padding frames 50/50). "
                         "With more than one, stats go to <out>/<weighting>/")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)

    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration
    fe = WhisperFeatureExtractor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float32)
    enc = model.model.encoder.eval()
    del model.model.decoder, model.proj_out
    files = [l.strip() for l in open(a.list) if l.strip()]
    weightings = a.weightings.split(",")
    cur = [0]

    # embeddings: conv stack + positions, exactly as WhisperEncoder.forward
    hs, nsp = [], []
    with torch.inference_mode():
        for f in files:
            x, sr = sf.read(f, dtype="float32")
            assert sr == 16000, f
            feats = fe(x, sampling_rate=16000, return_tensors="pt").input_features
            h = torch.nn.functional.gelu(enc.conv1(feats))
            h = torch.nn.functional.gelu(enc.conv2(h)).permute(0, 2, 1)
            h = h + enc.embed_positions.weight[: h.shape[1]]
            hs.append(h[0].clone())
            nsp.append(min(h.shape[1], -(-len(x) // 320)))  # encoder frames covering the audio
    print(f"{len(hs)} clips embedded", flush=True)

    for li, layer in enumerate(enc.layers):
        t0 = time.time()
        stats = {}
        caps = {}
        hooks = []
        for name in LINEARS:
            mod = getattr(layer.self_attn, name) if name.endswith("proj") else getattr(layer, name)
            d = mod.out_features
            # [speech, pad] x [Gram, sum, count]
            stats[name] = [[torch.zeros(d, d, dtype=torch.float64), torch.zeros(d, dtype=torch.float64), 0]
                           for _ in range(2)]

            def hook(m, inp, out, name=name):
                y = out.reshape(-1, out.shape[-1]).float()
                for part, yy in ((0, y[:cur[0]]), (1, y[cur[0]:])):
                    if len(yy):
                        s = stats[name][part]
                        s[0] += (yy.T @ yy).double()
                        s[1] += yy.sum(0).double()
                        s[2] += yy.shape[0]
            hooks.append(mod.register_forward_hook(hook))
        with torch.inference_mode():
            for i in range(len(hs)):
                cur[0] = nsp[i]
                o = layer(hs[i][None], attention_mask=None)
                hs[i] = (o[0] if isinstance(o, tuple) else o)[0]
        for h in hooks:
            h.remove()
        for wname in weightings:
            out = {}
            for name, ((Gs, Ss, ns), (Gp, Sp, npad)) in stats.items():
                ws, wp = {"all": (1.0, 1.0), "speech": (1.0, 0.0),
                          "mix": (0.5 / ns, 0.5 / max(npad, 1))}[wname]
                n = ws * ns + wp * npad
                mu = (ws * Ss + wp * Sp) / n
                C = (ws * Gs + wp * Gp) / n - torch.outer(mu, mu)
                ev, V = torch.linalg.eigh(C)
                ev = ev.flip(0).clamp_min(0) * (ns + npad)  # = singular values^2 of the centered data ("all")
                V = V.flip(1).float().contiguous()
                out[name] = (ev, V, mu)
            d = a.out if len(weightings) == 1 else os.path.join(a.out, wname)
            os.makedirs(d, exist_ok=True)
            torch.save(out, os.path.join(d, f"layer{li:02d}.pt"))
        print(f"layer {li} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
