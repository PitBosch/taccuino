#!/bin/bash
# Rebuilds docs/assets/demo.gif and demo.png. Everything is fake: invented meeting, scratch HOME and TACCUINO_HOME.
# Needs in $TOOLS: vhs, ttyd, glow (charmbracelet releases), plus ffmpeg and google-chrome on the PATH.
set -e
export DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
export WORK="${WORK:-/tmp/taccuino-demo}"
export TOOLS
TOOLS="${TOOLS:-$WORK/tools}"
export PATH="$TOOLS:$TOOLS/vhs/vhs_2.0.0_Linux_x86_64:$PATH"
pkill -f fake_daemon.py || true      # only the demo's stand-in, never the real daemon
rm -rf "$WORK/data/meetings" "$WORK/data/state.json" "$WORK/home/Notes"
mkdir -p "$WORK/data" "$WORK/home/Notes/Northwind App/Standups" "$WORK/home/Notes/Hiring" "$WORK/home/Notes/Personal"
# llm=custom: the console's questions/recap/notes go through replay_llm.py, which serves answers recorded earlier
# from the real harness on the same fake transcript (gen_answers.py -> $WORK/answers.json)
python3 - "$WORK" "$DEMO_DIR" <<'PY'
import json, sys
work, demo = sys.argv[1:3]
json.dump({"output_dir": "~/Notes", "profile": "parakeet", "language": "en", "llm": "custom",
           "llm_command": ["python3", f"{demo}/replay_llm.py", f"{work}/answers.json"]},
          open(f"{work}/data/config.json", "w"))
PY
# `taccuino` wrapper that runs this checkout (set PYTHON to a venv with the project's dependencies)
REPO="$(cd "$DEMO_DIR/../../.." && pwd)"
mkdir -p "$WORK/bin"
printf '#!/bin/sh\nPYTHONPATH=%s exec %s -m taccuino.cli "$@"\n' "$REPO" "${PYTHON:-python3}" > "$WORK/bin/taccuino"
chmod +x "$WORK/bin/taccuino"
cd "$WORK"
vhs "$DEMO_DIR/demo.tape"
pkill -f fake_daemon.py || true

# ---- post-processing: terminal video + mock Markdown viewer scene, captions, GIF ----
cd "$WORK"
python3 "$DEMO_DIR/viewer.py" "$WORK/home/Notes" "$WORK/viewer.html"
google-chrome --headless --no-sandbox --disable-gpu --hide-scrollbars --window-size=1100,700 \
  --screenshot="$WORK/viewer.png" "file://$WORK/viewer.html" >/dev/null 2>&1
bash "$DEMO_DIR/compose.sh"
