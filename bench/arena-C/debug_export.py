"""Debug: compare torch original / torch low-rank / OV encoder outputs on one calib clip (aggregate errors only)."""
import os
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lite_build import apply  # noqa: E402

turbo, stats, thresh, ovdir, wav = sys.argv[1:6]
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration  # noqa: E402
import openvino as ov  # noqa: E402

fe = WhisperFeatureExtractor.from_pretrained(turbo)
x, _ = sf.read(wav, dtype="float32")
feats = fe(x, sampling_rate=16000, return_tensors="pt").input_features
m = WhisperForConditionalGeneration.from_pretrained(turbo, torch_dtype=torch.float32).eval()
with torch.no_grad():
    h0 = m.model.encoder(feats).last_hidden_state
    apply(m, stats, thresh)
    h1 = m.model.encoder(feats).last_hidden_state
rel = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
print("lowrank vs orig rel err", rel(h1, h0))
for name in ["openvino_encoder_model.xml"]:
    c = ov.Core().compile_model(os.path.join(ovdir, name), "CPU")
    h2 = torch.from_numpy(c(feats.numpy())[0])
    print("OV vs lowrank rel err", rel(h2, h1), "OV vs orig", rel(h2, h0))
stock = os.path.expanduser("~/.local/share/taccuino/models/whisper-large-v3-turbo-int8-ov/openvino_encoder_model.xml")
c = ov.Core().compile_model(stock, "CPU")
h3 = torch.from_numpy(c(feats.numpy())[0])
print("stock int8 OV vs orig", rel(h3, h0))
