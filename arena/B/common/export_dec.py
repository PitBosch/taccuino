"""Decoder variant with the token-embedding lookup moved out of the graph.

    flock $ARENA/heavy.lock python export_dec.py --src MODEL_DIR --dst OUT_DIR

Whisper ties embed_tokens and proj_out: in the int8 IR one u8 [51866,1280] constant (+ per-row scale/zero point)
feeds both the Gather (input embedding) and the proj_out MatMul. The CPU plugin keeps a repacked copy for the
MatMul and may materialise another one for the Gather. Here the Gather output is replaced by a new f32 input
`inputs_embeds` [batch, seq, 1280]; input_ids stays (the position embedding uses its shape). The u8 table, scale and
zero point are saved as embed_tokens_{q,scale,zp}.npy so that the runtime computes the few rows it needs from a
memory map (only the touched pages are ever resident). Output: openvino_decoder_model.xml/.bin in OUT_DIR.
"""
import argparse
import os

import numpy as np
import openvino as ov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    src = os.path.abspath(os.path.expanduser(a.src))
    dst = os.path.abspath(os.path.expanduser(a.dst))
    os.makedirs(dst, exist_ok=True)
    m = ov.Core().read_model(os.path.join(src, "openvino_decoder_model.xml"))
    ops = {op.get_friendly_name(): op for op in m.get_ops()}
    g = ops["__module.model.decoder.embed_tokens/aten::embedding/Gather"]
    q = ops["self.model.decoder.embed_tokens.weight"]
    sc = ops["self.model.decoder.embed_tokens.weight/scale"]
    zp = ops["self.model.decoder.embed_tokens.weight/zero_point"]
    np.save(os.path.join(dst, "embed_tokens_q.npy"), q.get_data().copy())
    np.save(os.path.join(dst, "embed_tokens_scale.npy"), sc.get_data().astype(np.float32).copy())
    np.save(os.path.join(dst, "embed_tokens_zp.npy"), zp.get_data().copy())
    p = ov.opset13.parameter(ov.PartialShape([-1, -1, 1280]), ov.Type.f32, name="inputs_embeds")
    p.output(0).set_names({"inputs_embeds"})
    out = g.output(0)
    if out.get_element_type() != ov.Type.f32:
        conv = ov.opset13.convert(p, out.get_element_type())
        new = conv.output(0)
    else:
        new = p.output(0)
    for t in list(out.get_target_inputs()):
        t.replace_source_output(new)
    m.add_parameters([p])
    m.validate_nodes_and_infer_types()
    ov.save_model(m, os.path.join(dst, "openvino_decoder_model.xml"), compress_to_fp16=False)
    print("inputs:", [i.get_any_name() for i in m.inputs])


if __name__ == "__main__":
    main()
