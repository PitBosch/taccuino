#!/bin/sh
# Rebuild the D models (mel filters, zp128 encoder). Run under: flock $ARENA/heavy.lock sh export.sh
set -e
cd "$(dirname "$0")/../D-common"
exec "${ARENA:-$HOME/.cache/taccuino-bench/arena}/.venv/bin/python" export.py models --zp128
