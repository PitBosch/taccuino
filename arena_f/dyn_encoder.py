"""Make a Whisper OpenVINO encoder IR accept the real audio length (ACFT "dynamic audio_ctx").

The optimum IR has input_features [?,?,3000] and adds a [1,1500,1280] positional-embedding Constant after the conv
stem. We set the input to [?,128,?] (mel frames, even) and replace the Constant with Slice(pos, 0, T) where
T = the conv-stem output length (= frames/2), taken with ShapeOf at run time. Nothing else changes (weights are
shared with the source graph). Used by export.py and by the step-0 probes.
"""
import numpy as np
import openvino as ov
import openvino.opset13 as ops


def make_dynamic(model: ov.Model) -> ov.Model:
    add = next(o for o in model.get_ops() if o.get_friendly_name() == "aten::add/Add")
    pos_src = None
    for k in range(2):
        src = add.input_value(k)
        ps = src.get_partial_shape()
        # stock OpenVINO IR: Constant [1,1500,1280]; newer optimum: Constant [1500,1280] (+ Convert)
        if ps.is_static and list(ps.to_shape())[-2:] == [1500, 1280] and src.get_node().get_type_name() in ("Constant", "Convert"):
            pos_src, x_idx = src, 1 - k
    assert pos_src is not None, "positional-embedding constant not found"
    axis = len(pos_src.get_partial_shape()) - 2
    x = add.input_value(x_idx)                         # [B, T, 1280] after conv stem + transpose
    t = ops.gather(ops.shape_of(x, "i64"), ops.constant(np.array([1], np.int64)), ops.constant(np.int64(0)))
    sl = ops.slice(pos_src, ops.constant(np.array([0], np.int64)), t,
                   ops.constant(np.array([1], np.int64)), ops.constant(np.array([axis], np.int64)))
    add.input(1 - x_idx).replace_source_output(sl.output(0))
    # attention reshapes carry a literal 1500: (0,1500,1280) and (0,1500,20,64) -> -1
    n = 0
    for o in list(model.get_ops()):
        if o.get_type_name() != "Reshape":
            continue
        c = o.input_value(1).get_node()
        if c.get_type_name() != "Constant":
            continue
        v = c.get_data().copy()
        if v.size < 10 and 1500 in v.tolist() and -1 not in v.tolist():
            v[v == 1500] = -1
            o.input(1).replace_source_output(ops.constant(v.astype(c.get_data().dtype)).output(0))
            n += 1
    assert n > 0, "no 1500 reshapes found"
    p = model.get_parameters()[0]
    p.set_partial_shape(ov.PartialShape([-1, 128, -1]))
    model.validate_nodes_and_infer_types()
    return model


if __name__ == "__main__":
    import sys
    core = ov.Core()
    m = make_dynamic(core.read_model(sys.argv[1]))
    print("in", m.input(0).get_partial_shape(), "out", m.output(0).get_partial_shape())
    m.reshape({0: [1, 128, 1456]})
    print("reshaped out", m.output(0).get_partial_shape())


def split_dynamic(src_xml: str, dst: str, parts: int) -> list:
    """make_dynamic + cut into `parts` layer ranges (B's export_split.py cut points, but hidden_in is [?,?,1280]).
    Weights are kept as they are (no requantization). Returns [(path, first_layer, last_layer, bin_bytes)]."""
    import os
    core = ov.Core()
    probe = core.read_model(src_xml)
    names = {o.get_friendly_name() for o in probe.get_ops()}
    n_layers = 0
    while f"__module.layers.{n_layers}/aten::add/Add_1" in names:
        n_layers += 1
    del probe
    bounds = [round(i * n_layers / parts) for i in range(parts + 1)]
    out = []
    os.makedirs(dst, exist_ok=True)
    for i in range(parts):
        start, end = bounds[i], bounds[i + 1]
        m = make_dynamic(core.read_model(src_xml))
        opsd = {o.get_friendly_name(): o for o in m.get_ops()}
        if start == 0:
            params = list(m.get_parameters())
        else:
            src = opsd[f"__module.layers.{start - 1}/aten::add/Add_1"].output(0)
            p = ops.parameter(ov.PartialShape([-1, -1, 1280]), ov.Type.f32, name="hidden_in")
            p.output(0).set_names({"hidden_in"})
            for t in list(src.get_target_inputs()):
                t.replace_source_output(p.output(0))
            params = [p]
        if end == n_layers:
            results = list(m.get_results())
        else:
            results = [ops.result(opsd[f"__module.layers.{end - 1}/aten::add/Add_1"].output(0))]
        sub = ov.Model(results, params, f"whisper_encoder_part{i}")
        sub.validate_nodes_and_infer_types()
        path = os.path.join(dst, f"openvino_encoder_part{i}.xml")
        ov.save_model(sub, path, compress_to_fp16=False)
        out.append((path, start, end - 1, os.path.getsize(path[:-4] + ".bin")))
        del sub, m, opsd
    return out


def save_dynamic(src_xml: str, dst_xml: str) -> None:
    m = make_dynamic(ov.Core().read_model(src_xml))
    ov.save_model(m, dst_xml, compress_to_fp16=False)
