"""Stand-in for the daemon + live worker, for the demo only. It never touches audio: it writes the same files the
real daemon writes (state.json, meetings/<dir>/live.jsonl, live.clean.json, live.names.json, live.draft,
live.driver, meta.json) so the REAL `taccuino` console and `taccuino status` have something to show.

usage: fake_daemon.py <data_dir> <notes_dir> <note.json>   (schedule in seconds since launch: see T_*)
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from meeting import LINES, NAMES  # noqa: E402

data, notes, note_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
T_CALL = float(os.environ.get("T_CALL", 2.4))     # Teams opens the microphone
T_FIRST = 1.2                                      # first line, seconds after the call starts
STEP = float(os.environ.get("STEP", 0.75))         # seconds between lines
SPEED = 10                                         # one real second = 10 s of meeting (compressed for the demo)
T_END = T_FIRST + STEP * len(LINES) + 0.8
T_PROC = 2.2                                       # "processing" duration
mdir = data / "meetings" / "2026-03-02_1000"
t0 = time.time()
pid = os.getpid()


def put(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def state(recording, since=None, processing=None):
    tmp = data / "state.tmp"
    tmp.write_text(json.dumps({
        "pid": pid, "updated": time.time(), "recording": recording,
        "meeting_dir": str(mdir) if recording else None, "manual": False if recording else None,
        "since": since, "apps": ["Teams"] if recording else [],
        "mic_users": ["Teams"] if recording else [], "processing": processing, "queue": 0}))
    tmp.replace(data / "state.json")


def words(text, k):
    w = text.split()
    return " ".join(w[:max(1, len(w) * k // 4)])


while time.time() - t0 < T_CALL:
    state(False)
    time.sleep(0.2)

call0 = time.time()
mdir.mkdir(parents=True, exist_ok=True)
since = lambda: call0 - (time.time() - call0) * SPEED  # noqa: E731  (virtual start of the recording)
put(mdir / "live.driver", f"{pid} {time.time():.1f}")  # a live worker is "running" from the first instant
live, clean, names = [], {}, {}
shown = 0
while True:
    el = time.time() - call0
    if shown < len(LINES):
        t_line = T_FIRST + shown * STEP
        # draft: the words appear before the line is committed
        k = int((el - (t_line - 0.75)) / 0.25) + 1
        sp, text = LINES[shown]
        if el >= t_line:
            vt = el * SPEED
            live.append({"start": round(vt - 6, 1), "end": round(vt, 1), "speaker": sp, "text": text})
            clean[str(shown)] = text
            if shown in NAMES:
                names.update(NAMES[shown])
                put(mdir / "live.names.json", json.dumps(names))
            put(mdir / "live.jsonl", "\n".join(json.dumps(x) for x in live) + "\n")
            put(mdir / "live.clean.json", json.dumps(clean))
            put(mdir / "live.draft", "")
            put(mdir / "live.cursor", str(vt))
            shown += 1
        elif 1 <= k <= 3:
            put(mdir / "live.draft", words(text, k))
    put(mdir / "live.driver", f"{pid} {time.time():.1f}")
    state(True, since())
    if el >= T_END:
        break
    time.sleep(0.1)

dur = (time.time() - call0) * SPEED
put(mdir / "live.draft", "")
t1 = time.time()
while time.time() - t1 < T_PROC:
    state(False, processing=mdir.name)
    time.sleep(0.2)

n = json.loads(note_json.read_text())
meta = {"title": n["title"], "folder": n["folder"], "apps": ["Teams"]}
out = notes / n["folder"]
out.mkdir(parents=True, exist_ok=True)
md = out / f"2026-03-02 10.00 - {n['title']}.md"
# trimmed for the demo: Summary, Decisions, Actions only (and the one action nobody owns)
body = "\n".join(l for l in n["notes"].splitlines() if "Unassigned" not in l)
keep = [s for s in ("## Summary", "## Decisions", "## Actions")]
secs = {}
cur = None
for line in body.splitlines():
    if line.startswith("## "):
        cur = line.strip()
        secs[cur] = [line]
    elif cur:
        secs[cur].append(line)
text = "\n".join("\n".join(secs[k]).strip() + "\n" for k in keep if k in secs)
md.write_text(f"# {n['title']}\n\n*02/03/2026 10:00 · {int(dur // 60):02d}:{int(dur % 60):02d} · Me, Priya, Sam*\n\n"
              + text, encoding="utf-8")
meta["output"] = str(md)
put(mdir / "meta.json", json.dumps(meta))
t1 = time.time()
while time.time() - t1 < 600:
    state(False)
    time.sleep(0.5)
