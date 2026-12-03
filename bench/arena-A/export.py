"""Challenger A export: NNCF weight compression of whisper-large-v3-turbo (OpenVINO IR) for WhisperPipeline.

Run under the arena lock:
    flock $ARENA/heavy.lock $ARENA/.venv/bin/python export.py --dst DIR [options]

Source: OpenVINO/whisper-large-v3-turbo-fp16-ov at a pinned revision (optimum-intel export of
openai/whisper-large-v3-turbo, fp16 IR), downloaded to $ARENA/models/A-src-fp16 if missing (~1.6 GB).
Encoder and decoder are compressed independently; tokenizer/detokenizer/config files are copied unchanged.
Data-aware options (--enc-awq, --enc-se, --enc-gptq, sensitivity-based --enc-ratio) calibrate the encoder on
log-mel features of bench/audio/calib only (never test/).
"""
import argparse
import os
import shutil
import sys

ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
SRC_REPO = "OpenVINO/whisper-large-v3-turbo-fp16-ov"
SRC_REV = "0250c28d68c7c10d6b5cb39707e876c0c66ab6f8"
SRC_DIR = os.path.join(ARENA, "models", "A-src-fp16")


def get_src():
    if not os.path.exists(os.path.join(SRC_DIR, "openvino_encoder_model.bin")):
        from huggingface_hub import snapshot_download
        snapshot_download(SRC_REPO, revision=SRC_REV, local_dir=SRC_DIR)
    return SRC_DIR


def calib_features(n, src):
    """Log-mel input_features of the first n calib clips, spread over the list (calib/ only)."""
    import numpy as np
    import soundfile as sf
    from transformers import WhisperFeatureExtractor
    fe = WhisperFeatureExtractor.from_pretrained(src)
    files = [l.strip() for l in open(os.path.join(ARENA, "bench/audio/calib.list")) if l.strip()]
    assert all("/calib/" in f for f in files)
    idx = np.linspace(0, len(files) - 1, min(n, len(files))).round().astype(int)
    feats = []
    for i in sorted(set(idx.tolist())):
        x, sr = sf.read(files[i], dtype="float32")
        assert sr == 16000
        feats.append({"input_features": fe(x, sampling_rate=16000, return_tensors="np").input_features})
    return feats


MODES = {"int8": "INT8_ASYM", "int8_sym": "INT8_SYM", "int4": "INT4_SYM", "int4_sym": "INT4_SYM",
         "int4_asym": "INT4_ASYM", "int3": "INT3_SYM", "int2": "INT2_SYM", "nf4": "NF4", "mxfp4": "MXFP4"}


def compress(model, mode, gs, ratio, all_layers, dataset, awq, se, gptq, backup, sens):
    import nncf
    kw = dict(mode=getattr(nncf.CompressWeightsMode, MODES[mode]))
    if not mode.startswith("int8"):
        kw.update(group_size=gs, ratio=ratio)
        if all_layers:
            kw["all_layers"] = True
        if backup:
            kw["backup_mode"] = getattr(nncf.BackupMode, backup.upper())
    if dataset is not None:
        kw.update(dataset=nncf.Dataset(dataset), subset_size=len(dataset))
        if awq:
            kw["awq"] = True
        if se:
            kw["scale_estimation"] = True
        if gptq:
            kw["gptq"] = True
        if sens and ratio < 1:
            kw["sensitivity_metric"] = getattr(nncf.SensitivityMetric, sens.upper())
    print("compress_weights", {k: v for k, v in kw.items() if k != "dataset"}, flush=True)
    return nncf.compress_weights(model, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", required=True)
    ap.add_argument("--src", default=None, help="fp16 IR dir (default: pinned HF revision)")
    for p in ("enc", "dec"):
        ap.add_argument(f"--{p}-mode", default="int4", choices=sorted(MODES))
        ap.add_argument(f"--{p}-gs", type=int, default=128)
        ap.add_argument(f"--{p}-ratio", type=float, default=1.0)
        ap.add_argument(f"--{p}-all-layers", action="store_true", help="also embeddings/last layer in low bits")
        ap.add_argument(f"--{p}-backup", default=None, help="int8_asym|int8_sym|none")
    ap.add_argument("--enc-awq", action="store_true")
    ap.add_argument("--enc-se", action="store_true", help="scale estimation")
    ap.add_argument("--enc-gptq", action="store_true")
    ap.add_argument("--enc-sens", default=None, help="sensitivity metric for ratio<1 (e.g. hessian_input_activation)")
    ap.add_argument("--calib", type=int, default=0, help="number of calib clips for data-aware encoder compression")
    a = ap.parse_args()

    import openvino as ov
    src = a.src or get_src()
    dst = os.path.abspath(a.dst)
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if os.path.isfile(os.path.join(src, f)) and not f.startswith(("openvino_encoder_model", "openvino_decoder_model")):
            shutil.copy(os.path.join(src, f), dst)
    core = ov.Core()
    for part in ("enc", "dec"):
        name = {"enc": "encoder", "dec": "decoder"}[part]
        g = lambda k: getattr(a, f"{part}_{k}")  # noqa: E731
        data = calib_features(a.calib, src) if part == "enc" and a.calib else None
        m = core.read_model(os.path.join(src, f"openvino_{name}_model.xml"))
        m = compress(m, g("mode"), g("gs"), g("ratio"), g("all_layers"), data,
                     a.enc_awq if part == "enc" else False, a.enc_se if part == "enc" else False,
                     a.enc_gptq if part == "enc" else False, g("backup"), a.enc_sens if part == "enc" else None)
        ov.save_model(m, os.path.join(dst, f"openvino_{name}_model.xml"), compress_to_fp16=False)
        del m
        print(name, os.path.getsize(os.path.join(dst, f"openvino_{name}_model.bin")) / 2**20, "MiB", flush=True)
    with open(os.path.join(dst, "A_export_args.txt"), "w") as f:
        f.write(" ".join(sys.argv[1:]) + f"\nsrc={SRC_REPO}@{SRC_REV}\n")


if __name__ == "__main__":
    main()
