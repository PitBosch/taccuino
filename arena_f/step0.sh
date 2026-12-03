#!/bin/sh
# Step-0 chain: each heavy step takes the lock separately (short holds).
A=~/.cache/taccuino-bench/arena; PY=$A/.venv/bin/python; F=~/.cache/taccuino-bench/taccuino-arena-F/arena_f
L=$A/results/F-local
cd $F
flock $A/heavy.lock $PY export.py --parts 8 --skip-optimum > $L/export2.log 2>&1
flock $A/heavy.lock $PY probe_roll.py $A/models/F-acft-int8-dyn8 --full $A/models/F-acft-int8/openvino_encoder_model.xml > $L/probe.log 2>&1
for v in acft-dyn-noseg acft-30 turbo-dyn; do
  flock $A/heavy.lock $PY frun.py $A/candidates/F-acft-roll $v >> $L/step0.log 2>&1
done
echo DONE >> $L/step0.log
