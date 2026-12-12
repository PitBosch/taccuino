"""Optional: writes note.json (title, folder, notes) for the demo with the project's own summarize() on the FAKE
transcript (needs Claude Code logged in; fake text only). usage: gen_note.py <WORK dir>"""
import json
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).parent))
from meeting import LINES  # noqa: E402
from taccuino.config import load_settings  # noqa: E402
from taccuino.pipeline import Line, transcript_text  # noqa: E402
from taccuino.summarize import summarize  # noqa: E402

work = Path(sys.argv[1])
s = load_settings()
s.llm, s.llm_command = "claude", []
s.output_dir = str(work / "home" / "Notes")   # fake archive: the folders Haiku chooses from
ls = [Line(i * 10 + 1, i * 10 + 8, sp.replace("Call A", "Sam").replace("Call B", "Priya"), t)
      for i, (sp, t) in enumerate(LINES)]
t, f, n = summarize(s, transcript_text(ls), "", datetime(2026, 3, 2, 10, 0), 130, ["Teams"])
(work / "note.json").write_text(json.dumps({"title": t, "folder": f, "notes": n}, indent=1))
print(t, "|", f)
