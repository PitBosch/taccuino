"""Challenger D export: mel filters + (optionally) the encoder requantized with a fixed zero point 128.

Source model: Hugging Face OpenVINO/whisper-large-v3-turbo-int8-ov, revision b568445dd5dc8c695bde596f8acbb4694fd6ba64
(the copy installed for Taccuino's xe profile is used read-only when present, otherwise it is downloaded).

    flock $ARENA/heavy.lock .venv/bin/python export.py OUT_DIR [--zp128]

Writes OUT_DIR/mel_filters.npy (128-bin Whisper filters, transformers' WhisperFeatureExtractor) and, with --zp128,
OUT_DIR/encoder_zp128/openvino_encoder_model.{xml,bin}: every encoder-layer int8 matrix requantized per row to
zero point 128, step max|W|/127 (W = s * (q - z) of the original). No calibration data is used.
"""
import argparse
import os
import sys

import numpy as np

REPO, REV = "OpenVINO/whisper-large-v3-turbo-int8-ov", "b568445dd5dc8c695bde596f8acbb4694fd6ba64"
LOCAL = os.path.expanduser("~/.local/share/taccuino/models/whisper-large-v3-turbo-int8-ov")


def source_dir() -> str:
    if os.path.exists(os.path.join(LOCAL, "openvino_encoder_model.bin")):
        return LOCAL
    from huggingface_hub import snapshot_download
    return snapshot_download(REPO, revision=REV)


def requant(q, z, s):
    w = s.astype(np.float32) * (q.astype(np.float32) - z.astype(np.float32))
    s2 = np.maximum(np.abs(w).max(axis=1, keepdims=True) / 127.0, 1e-8).astype(np.float16)
    q2 = np.clip(np.rint(w / s2.astype(np.float32)) + 128, 0, 255).astype(np.uint8)
    return q2, s2


def export_zp128(src: str, dst: str):
    import openvino as ov
    from openvino import opset13 as ops
    os.makedirs(dst, exist_ok=True)
    m = ov.Core().read_model(os.path.join(src, "openvino_encoder_model.xml"))
    n = 0
    for sub in [o for o in m.get_ordered_ops() if o.get_type_name() == "Subtract"
                and ".layers." in o.get_friendly_name() and "zero_point" in o.get_friendly_name()]:
        cq = sub.input_value(0).get_node().input_value(0).get_node()
        cz = sub.input_value(1).get_node().input_value(0).get_node()
        cs = next(iter(sub.output(0).get_target_inputs())).get_node().input_value(1).get_node()
        q2, s2 = requant(cq.get_data(), cz.get_data(), cs.get_data())
        for old, new in ((cq, q2), (cz, np.full_like(cz.get_data(), 128)), (cs, s2)):
            c = ops.constant(new)
            c.set_friendly_name(old.get_friendly_name())
            old.output(0).replace(c.output(0))
        n += 1
    ov.save_model(m, os.path.join(dst, "openvino_encoder_model.xml"), compress_to_fp16=False)
    print(f"requantized {n} matrices -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--zp128", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    src = source_dir()
    from transformers import WhisperFeatureExtractor
    fe = WhisperFeatureExtractor(feature_size=128)
    np.save(os.path.join(a.out, "mel_filters.npy"), fe.mel_filters.astype(np.float32))
    # check our numpy log-mel against transformers on synthetic audio
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dstream
    x = (np.random.default_rng(0).standard_normal(16000 * 7) * 0.05).astype(np.float32)
    ref = fe(x, sampling_rate=16000, return_tensors="np").input_features
    ours = dstream.log_mel(x, fe.mel_filters.astype(np.float32))
    print("log-mel max abs diff vs transformers:", float(np.abs(ref - ours).max()))
    if a.zp128:
        export_zp128(src, os.path.join(a.out, "encoder_zp128"))


if __name__ == "__main__":
    main()
