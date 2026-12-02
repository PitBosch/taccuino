"""Requantize the encoder layers of an OpenVINO Whisper int8 model with a FIXED zero point (128) per row.

Why (issue #2, step 2): the GPU plugin only uses its fast int8 kernel (FullyConnectedCompressed) with weights fed as
Parameters when the zero points and scales are Constants. With zp = 128 everywhere, the zero points are the same in
every layer; the per-row scale can then be applied after the MatMul (see ov_encoder_stream.py). This costs precision:
the asymmetric step s becomes s * max(z, 255 - z) / 127 (about 1.5-2x coarser on most rows). This script writes a full
model directory with that requantized encoder, so its accuracy can be measured with the stock WhisperPipeline.

    python scripts/ov_requant_fixed_zp.py SRC_MODEL_DIR DST_MODEL_DIR
"""
import os
import sys

import numpy as np


def requant(q: np.ndarray, z: np.ndarray, s: np.ndarray):
    """(q u8 [N,K], z u8 [N,1], s f16 [N,1]) -> (q' u8, s' f16) with W ~= s' * (q' - 128)."""
    w = s.astype(np.float32) * (q.astype(np.float32) - z.astype(np.float32))
    amax = np.abs(w).max(axis=1, keepdims=True)
    s2 = np.maximum(amax / 127.0, 1e-8).astype(np.float16)
    q2 = np.clip(np.rint(w / s2.astype(np.float32)) + 128, 0, 255).astype(np.uint8)
    return q2, s2


def main():
    import openvino as ov
    from openvino import opset13 as ops
    src, dst = sys.argv[1:3]
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if not f.startswith("openvino_encoder_model") and not os.path.exists(os.path.join(dst, f)):
            os.symlink(os.path.join(src, f), os.path.join(dst, f))
    core = ov.Core()
    m = core.read_model(os.path.join(src, "openvino_encoder_model.xml"))
    n, err = 0, []
    for sub in [o for o in m.get_ordered_ops() if o.get_type_name() == "Subtract"
                and ".layers." in o.get_friendly_name() and "zero_point" in o.get_friendly_name()]:
        # Subtract(Convert(q), Convert(z)) -> Multiply(., s)
        cq = sub.input_value(0).get_node().input_value(0).get_node()
        cz = sub.input_value(1).get_node().input_value(0).get_node()
        mul = next(iter(sub.output(0).get_target_inputs())).get_node()
        cs = mul.input_value(1).get_node()
        q, z, s = cq.get_data(), cz.get_data(), cs.get_data()
        q2, s2 = requant(q, z, s)
        w = s.astype(np.float32) * (q.astype(np.float32) - z.astype(np.float32))
        w2 = s2.astype(np.float32) * (q2.astype(np.float32) - 128)
        err.append(float(np.abs(w - w2).max() / (np.abs(w).max() + 1e-12)))
        for old, new in ((cq, q2), (cz, np.full_like(z, 128)), (cs, s2)):
            c = ops.constant(new)
            c.set_friendly_name(old.get_friendly_name())
            old.output(0).replace(c.output(0))
        n += 1
    ov.save_model(m, os.path.join(dst, "openvino_encoder_model.xml"), compress_to_fp16=False)
    print(f"requantized {n} matrices; max |dW| / max |W| per matrix: mean {np.mean(err):.4f} max {np.max(err):.4f}")


if __name__ == "__main__":
    main()
