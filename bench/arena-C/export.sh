#!/bin/bash
# Rebuild challenger C's LiteASR models from public sources + calib/ audio. Run the WHOLE script under the lock:
#   flock ~/.cache/taccuino-bench/arena/heavy.lock bash export.sh [THRESH] [NAME]
# Defaults: THRESH=0.9999:0.9999 NAME=C-lr9999-e8d8. ~55 min (calibration 50 min, 5.6 GB RAM peak), ~10 GB scratch.
# Sources: openai/whisper-large-v3-turbo @ 41f01f3fe87f28c78e2fbf8b568835947dd65ed9 (PyTorch fp16 safetensors);
# OpenVINO tokenizer/detokenizer IR copied from OpenVINO/whisper-large-v3-turbo-int8-ov (Taccuino's install).
# Algorithm: LiteASR (github.com/efeslab/LiteASR @ da5be85, src/compress.py) ported to HF/CPU, see lite_calib.py.
set -euo pipefail
ARENA=~/.cache/taccuino-bench/arena
PY=$ARENA/.venv/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
THRESH=${1:-0.9999:0.9999}
NAME=${2:-C-lr9999-e8d8}
WORK=$ARENA/candidates/C-work
TOK=~/.local/share/taccuino/models/whisper-large-v3-turbo-int8-ov
mkdir -p $WORK
TURBO=$($PY -I -c "from huggingface_hub import snapshot_download as s; print(s('openai/whisper-large-v3-turbo', revision='41f01f3fe87f28c78e2fbf8b568835947dd65ed9', allow_patterns=['*.json','*.txt','model.safetensors']))")
# 1. PCA statistics of every encoder linear output on calib/ (all 1500 frames per clip, as LiteASR)
[ -f $WORK/stats/layer31.pt ] || $PY -I $HERE/lite_calib.py --model $TURBO --list $ARENA/bench/audio/calib.list --out $WORK/stats
# 2. low-rank factorisation at THRESH (attn:mlp energy) + optimum-intel export (stateful decoder), FP16 IR
$PY -I $HERE/lite_build.py --model $TURBO --stats $WORK/stats --thresh $THRESH --out $WORK/ov_$THRESH --tokenizers-from $TOK
# 3. NNCF data-free INT8_ASYM per-channel weights, encoder and decoder
$PY -I $HERE/quantize.py --src $WORK/ov_$THRESH --dst $ARENA/models/$NAME --enc int8_asym --dec int8_asym
# 4. encoder split in 4 layer ranges for the phased variant (B's export_split.py)
$PY -I $HERE/export_split.py --src $ARENA/models/$NAME --dst $ARENA/models/$NAME-split4 --parts 4
