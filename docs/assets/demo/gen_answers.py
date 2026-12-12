"""Records the REAL harness answers (Claude Code, Haiku) to what the demo types in the console, on the FAKE transcript.
Needs Claude Code logged in; fake text only. usage: gen_answers.py <WORK dir>   -> <WORK>/answers.json"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).parent))
from meeting import LINES, NOTE, QUESTION, SPEED, STEP, T_FIRST  # noqa: E402
from taccuino import llm  # noqa: E402
from taccuino.config import load_settings  # noqa: E402
from taccuino.pipeline import fmt_ts  # noqa: E402
from taccuino.secretary import PROMPT as SECRETARY  # noqa: E402
from taccuino.summarize import ASK_PROMPT, RECAP  # noqa: E402

work = Path(sys.argv[1])
s = load_settings()
s.llm, s.llm_command = "claude", []   # always the real harness here
names = {"Call A": "Sam", "Call B": "Priya"}


def transcript(n):  # the first n lines, as the console sends them (voice names applied)
    return "\n".join(f"[{fmt_ts((T_FIRST + i * STEP) * SPEED - 6)}] {names.get(sp, sp)}: {t}"
                     for i, (sp, t) in enumerate(LINES[:n]))


out = []
scope = "of the meeting in progress so far"
out.append({"needle": QUESTION, "answer": llm.run_llm(
    s, ASK_PROMPT.format(scope=scope, question=QUESTION, extra="") + transcript(6), timeout=300)})
out.append({"needle": RECAP[:30], "answer": llm.run_llm(
    s, ASK_PROMPT.format(scope="of the last 5 minutes of the ongoing meeting", question=RECAP, extra="") + transcript(8),
    timeout=300)})
out.append({"needle": f"«{NOTE}»", "answer": llm.run_llm(
    s, SECRETARY.format(today="Monday 02/03/2026", when="We are at minute 02:00 of the meeting.", vocab="-", note=NOTE,
                        ctx=transcript(9)), timeout=90)})
(work / "answers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for o in out:
    print("---", o["needle"], "\n", o["answer"])
