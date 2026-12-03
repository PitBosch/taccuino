"""Debug: per-linear relative error of the low-rank replacement on one clip, and OV fp32 export vs torch."""
import copy
import os
import sys

import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lite_build import LINEARS, apply  # noqa: E402

turbo, stats, thresh, ovdir, wav = sys.argv[1:6]
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration  # noqa: E402

fe = WhisperFeatureExtractor.from_pretrained(turbo)
x, _ = sf.read(wav, dtype="float32")
feats = fe(x, sampling_rate=16000, return_tensors="pt").input_features
m0 = WhisperForConditionalGeneration.from_pretrained(turbo, torch_dtype=torch.float32).eval()
m1 = copy.deepcopy(m0)
with torch.no_grad():
    apply(m1, stats, thresh)
rel = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731

# capture inputs of every linear in the ORIGINAL model, feed them to both versions
caps = {}
hooks = []
for li, layer in enumerate(m0.model.encoder.layers):
    for n in LINEARS:
        mod = getattr(layer.self_attn, n) if n.endswith("proj") else getattr(layer, n)
        hooks.append(mod.register_forward_hook(lambda m, i, o, k=(li, n): caps.__setitem__(k, (i[0].detach(), o.detach()))))
with torch.no_grad():
    h0 = m0.model.encoder(feats).last_hidden_state
    for li in [0, 1, 8, 16, 24, 31]:
        row = []
        for n in LINEARS:
            l1 = m1.model.encoder.layers[li]
            mod = getattr(l1.self_attn, n) if n.endswith("proj") else getattr(l1, n)
            xi, yo = caps[(li, n)]
            row.append(f"{n}={rel(mod(xi), yo):.3f}")
        print("layer", li, " ".join(row))
    h1 = m1.model.encoder(feats).last_hidden_state
    print("full encoder lowrank vs orig", rel(h1, h0))
    if ovdir != "-":
        import openvino as ov
        c = ov.Core().compile_model(os.path.join(ovdir, "openvino_encoder_model.xml"), "CPU",
                                    {"INFERENCE_PRECISION_HINT": "f32"})
        h2 = torch.from_numpy(c(feats.numpy())[0])
        print("OV(f32) vs torch lowrank", rel(h2, h1))
