"""Apply LiteASR low-rank factorisation (from lite_calib.py stats) to whisper-large-v3-turbo and export to OpenVINO.

Rank rule = LiteASR src/compress.py (commit da5be85): for each encoder linear, k = smallest multiple of 16 such that
the top-k principal components of its output keep > thresh of the energy (thresh = attn:mlp); the layer is left
dense when k > 0.5*d_model (attention) or k > 0.8*d_model (MLP). W x + b  ->  (x W V_k) V_k^T + b'
with b' = mu + (b - mu) V_k V_k^T.

    python lite_build.py --model <HF turbo dir> --stats stats/ --thresh 0.99:0.999 --out ov_fp16/ [--dry]

--dry only prints the ranks and the encoder parameter count. Export: optimum-intel export_from_model (stateful
decoder, same layout as OpenVINO/whisper-large-v3-turbo-*-ov, WhisperPipeline compatible), FP16 weights.
Run under: flock $ARENA/heavy.lock
"""
import argparse
import json
import os
import shutil

import torch

LINEARS = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]


class LinearLowRank(torch.nn.Module):
    """(x @ w1) @ w2 + bias, as two nn.Linear so the exported IR has the usual MatMul(transpose_b=True) +
    weight [out, in] pattern (FullyConnected in the OV plugins, standard NNCF weight compression)."""

    def __init__(self, w1, w2, bias):
        super().__init__()
        self.down = torch.nn.Linear(w1.shape[0], w1.shape[1], bias=False)
        self.up = torch.nn.Linear(w2.shape[0], w2.shape[1], bias=True)
        self.down.weight = torch.nn.Parameter(w1.T.contiguous())
        self.up.weight = torch.nn.Parameter(w2.T.contiguous())
        self.up.bias = torch.nn.Parameter(bias)

    def forward(self, x):
        return self.up(self.down(x))


def pick_k(ev, thresh):
    tot = ev.sum()
    cs = torch.cumsum(ev, 0)
    for j in range(0, len(ev), 16):
        if j > 0 and cs[j - 1] / tot > thresh:
            return j
    return -1


def apply(model, stats_dir, thresh):
    ta, tm = (float(t) for t in thresh.split(":")) if ":" in thresh else (float(thresh),) * 2
    enc = model.model.encoder
    base = model.config.d_model
    cfg = []
    for li, layer in enumerate(enc.layers):
        st = torch.load(os.path.join(stats_dir, f"layer{li:02d}.pt"))
        lc = {}
        for i, name in enumerate(LINEARS):
            ev, V, mu = st[name]
            th = ta if i <= 3 else tm
            k = pick_k(ev, th)
            if k < 0 or k > (0.5 if i <= 3 else 0.8) * base:
                continue
            parent = layer.self_attn if i <= 3 else layer
            lin = getattr(parent, name)
            Vk = V[:, :k].double()
            W = lin.weight.double().T  # [in, out]
            mu = mu.double()
            b = lin.bias.double() if lin.bias is not None else torch.zeros_like(mu)
            # LiteASR: bias = mu - mu Vk Vk^T if no bias else mu + (b - mu) Vk Vk^T  (identical when b = 0)
            nb = mu + (b - mu) @ Vk @ Vk.T
            setattr(parent, name, LinearLowRank((W @ Vk).float(), Vk.T.float(), nb.float()))
            lc[name] = k
        cfg.append(lc)
    n = sum(p.numel() for p in enc.parameters())
    return cfg, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--thresh", required=True)
    ap.add_argument("--out")
    ap.add_argument("--tokenizers-from", help="dir with openvino_(de)tokenizer.xml/bin to copy (else converted)")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float32).eval()
    n0 = sum(p.numel() for p in model.model.encoder.parameters())
    with torch.no_grad():
        cfg, n = apply(model, a.stats, a.thresh)
    print(f"thresh {a.thresh}: encoder params {n0 / 1e6:.1f}M -> {n / 1e6:.1f}M")
    for li, lc in enumerate(cfg):
        print(li, lc)
    if a.dry:
        return

    from optimum.exporters.openvino import export_from_model
    proc = WhisperProcessor.from_pretrained(a.model)
    os.makedirs(a.out, exist_ok=True)
    export_from_model(model, a.out, task="automatic-speech-recognition-with-past", stateful=True,
                      preprocessors=[proc.tokenizer, proc.feature_extractor] if a.tokenizers_from is None else None)
    proc.save_pretrained(a.out)
    import openvino as ov
    for n in ("encoder", "decoder"):  # optimum saved FP32 weights: re-save as FP16 (halves disk, same graph)
        x = os.path.join(a.out, f"openvino_{n}_model.xml")
        m = ov.Core().read_model(x)
        tmp = x.replace(".xml", ".tmp.xml")
        ov.save_model(m, tmp, compress_to_fp16=True)
        del m
        os.replace(tmp, x)
        os.replace(tmp.replace(".xml", ".bin"), x.replace(".xml", ".bin"))
    if a.tokenizers_from:
        for f in ["openvino_tokenizer.xml", "openvino_tokenizer.bin", "openvino_detokenizer.xml",
                  "openvino_detokenizer.bin"]:
            shutil.copy(os.path.join(os.path.expanduser(a.tokenizers_from), f), a.out)
    with open(os.path.join(a.out, "lite_config.json"), "w") as f:
        json.dump({"thresh": a.thresh, "encoder_params": n, "low_rank_config": cfg}, f)


if __name__ == "__main__":
    main()
