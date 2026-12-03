#!/bin/sh
# Pilot chain (each heavy step takes the arena lock separately):
#   1. align: expected emission frame per token under the starting model (cached next to the activations)
#   2. banded pilot training (joint only on 2W+1 label positions per frame), val on calib clips every 100 steps
# Usage: setsid nohup sh run_pilot_band.sh > $ARENA/magutt/logs/chain_band.txt 2>&1 &
set -u
ARENA=$HOME/.cache/taccuino-bench/arena
M=$ARENA/magutt
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$M/venv/bin/python
NEMO=$M/models/v3/parakeet-tdt-0.6b-v3.nemo
cd "$M" || exit 1
echo "$(date) align start"
flock "$ARENA/heavy.lock" "$PY" "$HERE/ft_parakeet.py" align --nemo "$NEMO" --cache cache/v3_s16_train --split 16 \
  > logs/align_v3_s16.txt 2>&1 || { echo "align FAILED"; exit 1; }
echo "$(date) pilot start"
flock "$ARENA/heavy.lock" /usr/bin/time -v "$PY" "$HERE/ft_parakeet.py" train --nemo "$NEMO" \
  --cache cache/v3_s16_train --val-cache cache/v3_s16_val --split 16 --run runs/pilot_band_v3_s16 \
  --band 6 --lr 5e-5 --warmup 30 --max-steps 300 --max-frames 1200 --val-every 100 --log-every 5 \
  --max-minutes 150 > logs/pilot_band_v3_s16.txt 2>&1 || { echo "pilot FAILED"; exit 1; }
echo "$(date) chain done"
