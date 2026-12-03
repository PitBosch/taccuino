"""(Copy of challenger B's B-common/export_split.py.) Split a Whisper OpenVINO encoder IR into N consecutive parts (layer ranges), each saved as its own IR, so that a
batch transcription can run the encoder part by part over all segments with only one part resident.

    flock $ARENA/heavy.lock python export_split.py --src MODEL_DIR --dst OUT_DIR --parts 4 [--copy-rest]

Part 0: input_features [?,128,3000] -> output of layer k0-1 (hidden [?,1500,1280] f32)
Part i: hidden (Parameter "hidden_in") -> output of layer k_i-1; the last part ends with the final layer norm
(the original Result). Weights are copied as they are (no requantization, compress_to_fp16=False), so running the
parts in sequence is numerically the same graph as the stock encoder (up to plugin fusion differences at the
cut points). --copy-rest copies the decoder, tokenizer and config files next to the parts.
"""
import argparse
import os
import shutil

import openvino as ov


def split(src_xml, dst, parts, n_layers=None):
    core = ov.Core()
    probe = core.read_model(src_xml)
    names = {op.get_friendly_name() for op in probe.get_ops()}
    if n_layers is None:
        n_layers = 0
        while f"__module.layers.{n_layers}/aten::add/Add_1" in names:
            n_layers += 1
    del probe
    bounds = [round(i * n_layers / parts) for i in range(parts + 1)]
    out = []
    for i in range(parts):
        start, end = bounds[i], bounds[i + 1]
        m = core.read_model(src_xml)
        ops = {op.get_friendly_name(): op for op in m.get_ops()}
        if start == 0:
            params = list(m.get_parameters())
        else:
            src = ops[f"__module.layers.{start - 1}/aten::add/Add_1"].output(0)
            p = ov.opset13.parameter(ov.PartialShape([-1, 1500, 1280]), ov.Type.f32, name="hidden_in")
            p.output(0).set_names({"hidden_in"})
            for t in list(src.get_target_inputs()):
                t.replace_source_output(p.output(0))
            params = [p]
        if end == n_layers:
            results = list(m.get_results())
        else:
            node = ops[f"__module.layers.{end - 1}/aten::add/Add_1"]
            r = ov.opset13.result(node.output(0))
            results = [r]
        sub = ov.Model(results, params, f"whisper_encoder_part{i}")
        path = os.path.join(dst, f"openvino_encoder_part{i}.xml")
        ov.save_model(sub, path, compress_to_fp16=False)
        out.append((path, start, end, os.path.getsize(path[:-4] + ".bin")))
        del sub, m, ops
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("--copy-rest", action="store_true")
    a = ap.parse_args()
    src = os.path.abspath(os.path.expanduser(a.src))
    dst = os.path.abspath(os.path.expanduser(a.dst))
    os.makedirs(dst, exist_ok=True)
    for path, s, e, size in split(os.path.join(src, "openvino_encoder_model.xml"), dst, a.parts):
        print(f"{os.path.basename(path)} layers {s}..{e - 1} {size / 2 ** 20:.0f} MiB")
    if a.copy_rest:
        for f in os.listdir(src):
            if f.startswith("openvino_encoder_model"):
                continue
            s, d = os.path.join(src, f), os.path.join(dst, f)
            if os.path.isfile(s) and not os.path.exists(d):
                shutil.copy2(s, d)
    with open(os.path.join(dst, "B_split.txt"), "w") as f:
        f.write(f"src={src}\nparts={a.parts}\n")


if __name__ == "__main__":
    main()
