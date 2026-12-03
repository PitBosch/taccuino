"""Build a .nemo for moondream/parakeet-ultra (HF transformers safetensors, CC-BY-4.0) from parakeet-tdt-0.6b-v3.nemo:
same config and tokenizer, weights replaced by ultra's, mapped with the inverse of transformers'
convert_nemo_to_hf.py key mapping (NEMO_TO_HF_WEIGHT_MAPPING + NEMO_TDT_WEIGHT_MAPPING). Ultra's extra VAD head is
dropped. The result can be fine-tuned with NeMo and converted to ggml with convert-parakeet-to-ggml.py.

    python ultra_to_nemo.py --nemo parakeet-tdt-0.6b-v3.nemo --ultra ultra/model.safetensors --out ultra.nemo
(heavy: ~5 GB RAM, run under flock $ARENA/heavy.lock)
"""
import argparse
import io
import re
import tarfile

import torch
from safetensors.torch import load_file

MAP = {
    r"encoder\.pre_encode\.conv\.": r"encoder.subsampling.layers.",
    r"encoder\.pre_encode\.out\.": r"encoder.subsampling.linear.",
    r"encoder\.pos_enc\.": r"encoder.encode_positions.",
    r"encoder\.layers\.(\d+)\.conv\.batch_norm\.": r"encoder.layers.\1.conv.norm.",
    r"decoder\.decoder_layers\.0\.(weight|bias)": r"ctc_head.\1",
    r"linear_([kv])": r"\1_proj",
    r"linear_out": r"o_proj",
    r"linear_q": r"q_proj",
    r"pos_bias_([uv])": r"bias_\1",
    r"linear_pos": r"relative_k_proj",
    r"decoder\.prediction\.embed\.": r"decoder.embedding.",
    r"decoder\.prediction\.dec_rnn\.lstm\.": r"decoder.lstm.",
    r"joint\.enc\.": r"encoder_projector.",
    r"joint\.pred\.": r"decoder.decoder_projector.",
    r"joint\.joint_net\.2\.": r"joint.head.",
}


def to_hf(key):
    for p, r in MAP.items():
        key = re.sub(p, r, key)
    return key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--ultra", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ultra = load_file(a.ultra)
    used = set()
    with tarfile.open(a.nemo, "r") as tin, tarfile.open(a.out, "w") as tout:
        for mem in tin.getmembers():
            f = tin.extractfile(mem) if mem.isfile() else None
            if mem.isfile() and mem.name.endswith("model_weights.ckpt"):
                sd = torch.load(f, map_location="cpu", weights_only=True)
                new, missing, shape_bad = {}, [], []
                for k, v in sd.items():
                    hk = to_hf(k)
                    cand = [hk, "model." + hk] if not hk.startswith("model.") else [hk]
                    hit = next((c for c in cand if c in ultra), None)
                    if hit is None:
                        missing.append(k)
                        new[k] = v
                        continue
                    u = ultra[hit]
                    if tuple(u.shape) != tuple(v.shape):
                        shape_bad.append((k, tuple(v.shape), tuple(u.shape)))
                        new[k] = v
                        continue
                    used.add(hit)
                    new[k] = u.to(v.dtype).contiguous()
                print(f"replaced {len(sd) - len(missing) - len(shape_bad)}/{len(sd)} tensors")
                print("kept from v3 (no ultra key):", missing[:20], "..." if len(missing) > 20 else "")
                print("shape mismatches:", shape_bad)
                print("ultra keys unused:", sorted(set(ultra) - used)[:30])
                buf = io.BytesIO()
                torch.save(new, buf)
                data = buf.getvalue()
                ti = tarfile.TarInfo(mem.name)
                ti.size = len(data)
                tout.addfile(ti, io.BytesIO(data))
            else:
                tout.addfile(mem, f)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
