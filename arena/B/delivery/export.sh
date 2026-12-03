#!/usr/bin/env bash
# Rebuild the model of this candidate: stock OpenVINO/whisper-large-v3-turbo-int8-ov (pinned revision) with the
# encoder IR split into N layer-range IRs (no requantization, no calibration). Usage:
#     ./export.sh [PARTS] [DST]          (defaults: PARTS from ./PARTS, DST = $ARENA/models/B-int8-split$PARTS)
# The download (only if Taccuino's local copy is missing or differs) runs WITHOUT the lock; the split runs under
# flock $ARENA/heavy.lock (~10 s, ~400 MB RSS).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ARENA="${ARENA:-$HOME/.cache/taccuino-bench/arena}"
PY="${PY:-$ARENA/.venv/bin/python}"
PARTS="${1:-$(cat "$HERE/PARTS")}"
DST="${2:-$ARENA/models/B-int8-split$PARTS}"
REPO=OpenVINO/whisper-large-v3-turbo-int8-ov
REV=b568445dd5dc8c695bde596f8acbb4694fd6ba64
ENC_SHA=0590a8f35f96d57801c55990028d917821ac721026e34b7f3f59d7561fc908e6
SRC="$HOME/.local/share/taccuino/models/whisper-large-v3-turbo-int8-ov"   # Taccuino's copy (read-only)

if ! echo "$ENC_SHA  $SRC/openvino_encoder_model.bin" | sha256sum -c --status 2>/dev/null; then
    SRC="$ARENA/models/src-turbo-int8-$REV"
    if ! echo "$ENC_SHA  $SRC/openvino_encoder_model.bin" | sha256sum -c --status 2>/dev/null; then
        echo "downloading $REPO@$REV to $SRC (no lock)"
        "$PY" -c "from huggingface_hub import snapshot_download as s; s('$REPO', revision='$REV', local_dir='$SRC')"
    fi
fi
flock "$ARENA/heavy.lock" "$PY" "$HERE/export_split.py" --src "$SRC" --dst "$DST" --parts "$PARTS" --copy-rest
