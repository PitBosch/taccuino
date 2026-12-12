"""Demo-only `llm=custom` harness: prompt on stdin, answer on stdout. It serves answers that were produced earlier by
the real harness (Claude Code, Haiku) on the same FAKE transcript (gen_answers.py), so the demo does not wait for a
live model. usage: replay_llm.py answers.json"""
import json
import sys
import time

prompt = sys.stdin.read()
for item in json.load(open(sys.argv[1], encoding="utf-8")):
    if item["needle"] in prompt:
        time.sleep(1.0)
        print(item["answer"])
        break
else:
    sys.exit("replay: no recorded answer for this prompt")
