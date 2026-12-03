"""Rebuild challenger F's models from public sources. Run under the heavy lock:

    flock $ARENA/heavy.lock $ARENA/.venv/bin/python export.py [--parts 8] [--skip-optimum]

1. MahmoudAshraf/acft-whisper-large-v3-turbo (Apache-2.0) at a pinned revision -> $ARENA/models/F-acft-src
2. optimum-intel export, task automatic-speech-recognition-with-past (stateful decoder), --weight-format int8
   (NNCF INT8_ASYM per-channel weight-only, the same scheme as OpenVINO/whisper-large-v3-turbo-int8-ov)
   -> $ARENA/models/F-acft-int8
3. generation_config.json from openai/whisper-large-v3-turbo (pinned; the ACFT repo ships none; same token ids)
4. dynamic-length encoder split in N layer ranges (dyn_encoder.split_dynamic) -> $ARENA/models/F-acft-int8-dyn<N>
   (the full encoder is made dynamic in memory at load time by infer.py --enc-mode full; no extra copy on disk)
"""
import argparse
import os
import shutil
import subprocess
import sys

ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
SRC_ID, SRC_REV = "MahmoudAshraf/acft-whisper-large-v3-turbo", "6f95623c4821f6fec36f280ebc7946cc6730854c"
GEN_ID, GEN_REV = "openai/whisper-large-v3-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=int, default=8)
    ap.add_argument("--skip-optimum", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download, snapshot_download
    src = os.path.join(ARENA, "models", "F-acft-src")
    dst = os.path.join(ARENA, "models", "F-acft-int8")
    snapshot_download(SRC_ID, revision=SRC_REV, local_dir=src)
    if not a.skip_optimum:
        subprocess.run([os.path.join(os.path.dirname(sys.executable), "optimum-cli"), "export", "openvino",
                        "-m", src, "--task", "automatic-speech-recognition-with-past",
                        "--weight-format", "int8", dst], check=True)
    shutil.copy(hf_hub_download(GEN_ID, "generation_config.json", revision=GEN_REV),
                os.path.join(dst, "generation_config.json"))
    for f in ("vocab.json", "added_tokens.json", "merges.txt", "normalizer.json", "special_tokens_map.json"):
        shutil.copy(os.path.join(src, f), os.path.join(dst, f))  # PyDetok reads vocab.json (optimum skips it)
    sys.path.insert(0, HERE)
    from dyn_encoder import split_dynamic
    pdir = os.path.join(ARENA, "models", f"F-acft-int8-dyn{a.parts}")
    for path, s, e, size in split_dynamic(os.path.join(dst, "openvino_encoder_model.xml"), pdir, a.parts):
        print(f"{os.path.basename(path)} layers {s}..{e} {size / 2 ** 20:.0f} MiB")


if __name__ == "__main__":
    main()
