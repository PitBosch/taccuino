"""NNCF data-free weight compression of an exported Whisper OpenVINO dir (encoder and decoder separately).

    python quantize.py --src ov_fp16/ --dst model/ --enc int4_sym:128 --dec int8_asym
    spec = int8_asym | int8_sym | int4_sym:<gs> | int4_asym:<gs> | fp16 (copy)
    int4 specs take an optional :<ratio> (rest INT8_ASYM backup), e.g. int4_sym:64:0.8

Small int4 groups that do not divide a low-rank dimension are handled with group_size_fallback_mode=ADJUST.
Run under: flock $ARENA/heavy.lock
"""
import argparse
import os
import shutil

import nncf
import openvino as ov


def compress(src, dst, spec):
    core = ov.Core()
    m = core.read_model(src)
    parts = spec.split(":")
    mode = parts[0]
    if mode != "fp16":
        kw = {"mode": getattr(nncf.CompressWeightsMode, mode.upper())}
        if mode.startswith("int4"):
            kw["group_size"] = int(parts[1]) if len(parts) > 1 else 128
            kw["ratio"] = float(parts[2]) if len(parts) > 2 else 1.0
            kw["all_layers"] = True
            try:
                from nncf.quantization.advanced_parameters import (AdvancedCompressionParameters,
                                                                   GroupSizeFallbackMode)
                kw["advanced_parameters"] = AdvancedCompressionParameters(
                    group_size_fallback_mode=GroupSizeFallbackMode.ADJUST)
            except ImportError:
                pass
        m = nncf.compress_weights(m, **kw)
    ov.save_model(m, dst, compress_to_fp16=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--enc", required=True)
    ap.add_argument("--dec", required=True)
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    for f in os.listdir(a.src):
        p = os.path.join(a.src, f)
        if os.path.isfile(p) and not f.startswith(("openvino_encoder_model", "openvino_decoder_model")):
            shutil.copy(p, a.dst)
    compress(os.path.join(a.src, "openvino_encoder_model.xml"), os.path.join(a.dst, "openvino_encoder_model.xml"),
             a.enc)
    compress(os.path.join(a.src, "openvino_decoder_model.xml"), os.path.join(a.dst, "openvino_decoder_model.xml"),
             a.dec)
    with open(os.path.join(a.dst, "quant.txt"), "w") as f:
        f.write(f"enc={a.enc} dec={a.dec}\n")


if __name__ == "__main__":
    main()
