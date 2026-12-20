"""`taccuino send-diagnostic`: a small report on demand, shown in full and sent only after the user says yes.

What goes in: Taccuino and Python versions, OS, CPU/RAM, profile and model, harness name, the last crash (if any) and
the tail of the daemon log. What never goes in: audio, transcripts, notes, meeting titles. Home folder, user name,
notes/vault paths, e-mail addresses and quoted text are masked before the preview, so the user sees exactly what
would leave the machine.

The report goes to Sentry with a plain HTTP request (no SDK, no background process). Without a destination, or when
sending fails, it is saved as a zip to attach to a GitHub issue.
"""
from __future__ import annotations

import getpass
import json
import platform
import re
import sys
import time
import traceback
import urllib.request
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .config import DATA_DIR

# Sentry project of Taccuino. A DSN is public by design: it only allows sending events, never reading them.
PROJECT_DSN = "https://74f5420f5792f2fdd7a5494012253fab@o4512636156379136.ingest.de.sentry.io/4512636177350736"
CRASH_PATH = DATA_DIR / "last_crash.json"
OUT_DIR = DATA_DIR / "diagnostics"
ISSUES_URL = "https://github.com/PitBosch/taccuino/issues/new"
LOG_LINES = 200


# --- crash record (written by the daemon, offered by the console) ---------------------------------------------------

def record_crash(exc: BaseException) -> None:
    """Stores the traceback of an exception that is about to end the daemon. Never raises."""
    try:
        from .updates import current_version
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        CRASH_PATH.write_text(json.dumps({
            "time": time.time(), "version": current_version(),
            "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-8000:]}))
    except Exception:
        pass


def last_crash() -> dict | None:
    try:
        c = json.loads(CRASH_PATH.read_text())
    except (OSError, ValueError):
        return None
    ok = isinstance(c, dict) and isinstance(c.get("traceback"), str) and isinstance(c.get("time"), (int, float))
    return c if ok else None


def crash_notice() -> str | None:
    c = last_crash()
    if not c:
        return None
    when = datetime.fromtimestamp(c.get("time", 0)).strftime("%d/%m %H:%M")
    return f"The daemon crashed on {when}. To send the report: taccuino send-diagnostic"


# --- report --------------------------------------------------------------------------------------------------------

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_QUOTED = re.compile(r'"[^"\n]{1,200}"')
# what follows a notes/vault folder is a project folder and a meeting title ("written <notes>/ACME/… Kickoff.md")
_UNDER = re.compile(r"(<notes>|<vault>)[\\/][^\n]*")
_VAULT_LINE = re.compile(r"(\bvault )[^\n:]+:(?= \d+ candidate terms)")
# log lines that carry meeting content: the folder chosen for live notes, the LLM's reason for a split
_CONTENT = [re.compile(r"(live notes: [^\n]*?→ )[^\n]*"), re.compile(r"(split at [\d:]+: )[^\n]*")]


def redact(text: str, s=None) -> str:
    """Masks what could identify the user or the content of a meeting."""
    if not text:
        return text
    subs: list[tuple[str, str]] = []
    if s is not None:
        for attr, label in (("output_dir", "<notes>"), ("vault_path", "<vault>")):
            if v := getattr(s, attr, ""):
                subs.append((str(v), label))
        if not getattr(s, "vault_path", ""):  # the vault is usually found automatically: mask that one too
            try:
                from .vocab import find_vault
                if v := find_vault(s):
                    subs.append((str(v), "<vault>"))
            except Exception:
                pass
    subs.append((str(DATA_DIR), "<data>"))
    subs.append((str(Path.home()), "~"))
    for path, label in sorted(subs, key=lambda x: -len(x[0])):  # longest first: <notes> inside ~ wins
        if len(path) > 3:
            for variant in {path, path.replace("\\", "/"), path.replace("/", "\\")}:
                text = text.replace(variant, label)
    text = _VAULT_LINE.sub(r"\1<vault>:", text)  # "vault ~/name: N candidate terms", whatever path was logged
    text = _UNDER.sub(r"\1/…", text)
    for rx in _CONTENT:
        text = rx.sub(r"\1…", text)
    text = _EMAIL.sub("<email>", text)
    text = _QUOTED.sub('"…"', text)
    try:
        user = getpass.getuser()
    except Exception:
        user = ""
    # the journal prints the computer's name on every line
    for word, label in ((user, "<user>"), (platform.node().split(".")[0], "<host>")):
        if len(word) >= 3:
            text = re.sub(rf"(?<![\w]){re.escape(word)}(?![\w])", label, text, flags=re.IGNORECASE)
    return text


def collect(s, note: str = "") -> dict:
    from . import platforms
    from .cli import _state
    from .config import is_native
    from .updates import current_version
    model, device = s.asr
    r = {
        "taccuino": current_version(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "ram_gb": round(platforms.total_ram_gb(), 1),
        "cpu_simd": _safe(platforms.cpu_simd),
        "profile": s.profile,
        "asr_model": model.split("/")[-1],
        "asr_device": device,
        "llm": s.llm,
        "live_transcribe": s.live_transcribe,
        "live_speakers": s.live_speakers,
        "final_transcribe": s.final_transcribe,
        "daemon_running": bool(_state()),
    }
    if is_native(model):
        from .native import lib_status
        r["native_lib"] = _safe(lib_status) or "ok"
    if note:
        r["note"] = note
    crash = last_crash()
    r["crash"] = redact(crash["traceback"], s) if crash else ""
    r["crash_time"] = datetime.fromtimestamp(crash["time"]).isoformat(timespec="minutes") if crash else ""
    r["log_tail"] = redact(platforms.service_log(LOG_LINES), s)
    return {k: (redact(v, s) if isinstance(v, str) and k not in ("crash", "log_tail") else v) for k, v in r.items()}


def _safe(fn):
    try:
        return fn()
    except Exception as e:
        return f"error: {e}"


def render(r: dict) -> str:
    head = "\n".join(f"{k}: {v}" for k, v in r.items() if k not in ("crash", "log_tail") and v != "")
    out = [head]
    if r.get("crash"):
        out += ["", "--- last crash ---", r["crash"].rstrip()]
    out += ["", f"--- daemon log (last {LOG_LINES} lines) ---", (r.get("log_tail") or "(empty)").rstrip()]
    return "\n".join(out) + "\n"


# --- destinations --------------------------------------------------------------------------------------------------

def dsn(s) -> str:
    import os
    v = os.environ.get("TACCUINO_DIAGNOSTICS_DSN") or getattr(s, "diagnostics_dsn", "") or PROJECT_DSN
    return "" if v.strip().lower() == "off" else v.strip()


def _parse_dsn(d: str) -> tuple[str, str]:
    """https://KEY@HOST/PROJECT → (envelope URL, public key)."""
    m = re.match(r"^(https?)://([^@/]+)@([^/]+)/(?:(.*)/)?(\d+)$", d)
    if not m:
        raise ValueError("invalid DSN")
    scheme, key, host, path, project = m.groups()
    prefix = f"/{path}" if path else ""
    return f"{scheme}://{host}{prefix}/api/{project}/envelope/", key


def _exception(tb: str) -> dict | None:
    last = next((ln for ln in reversed(tb.strip().splitlines()) if ln and not ln.startswith(" ")), "")
    if not last:
        return None
    typ, _, val = last.partition(": ")
    return {"values": [{"type": typ.strip()[:100], "value": val.strip()[:300]}]}


def envelope(r: dict, text: str, d: str) -> tuple[bytes, str]:
    event_id = uuid.uuid4().hex
    now = datetime.now(timezone.utc).isoformat()
    event = {
        "event_id": event_id, "timestamp": now, "platform": "python", "logger": "taccuino.diagnostic",
        "level": "error" if r.get("crash") else "info",
        "release": f"taccuino@{r['taccuino']}",
        "message": {"formatted": r.get("note") or ("daemon crash" if r.get("crash") else "diagnostic report")},
        "tags": {"os": "windows" if r["os"].lower().startswith("windows") else "linux", "profile": r["profile"],
                 "asr_device": r["asr_device"], "llm": r["llm"], "crash": "yes" if r.get("crash") else "no"},
        "contexts": {"runtime": {"name": "CPython", "version": r["python"]},
                     "device": {"arch": r["machine"], "memory_size": int(r["ram_gb"] * 1024 ** 3)}},
        "extra": {k: v for k, v in r.items() if k not in ("log_tail", "crash")},
    }
    if r.get("crash") and (exc := _exception(r["crash"])):
        event["exception"] = exc
    att = text.encode("utf-8")
    lines = [json.dumps({"event_id": event_id, "dsn": d, "sent_at": now}).encode(),
             json.dumps({"type": "event"}).encode(), json.dumps(event).encode(),
             json.dumps({"type": "attachment", "length": len(att), "filename": "taccuino-diagnostic.txt",
                         "content_type": "text/plain"}).encode(), att]
    return b"\n".join(lines) + b"\n", event_id


def send(r: dict, text: str, d: str, timeout: float = 15.0) -> str:
    url, key = _parse_dsn(d)
    body, event_id = envelope(r, text, d)
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/x-sentry-envelope",
        "X-Sentry-Auth": f"Sentry sentry_version=7, sentry_key={key}, sentry_client=taccuino/{r['taccuino']}",
        "User-Agent": f"taccuino/{r['taccuino']}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status >= 300:
            raise OSError(f"HTTP {resp.status}")
    return event_id


def save_zip(text: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"taccuino-diagnostic-{datetime.now():%Y%m%d-%H%M%S}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("taccuino-diagnostic.txt", text)
    return path


# --- command -------------------------------------------------------------------------------------------------------

def run(s, note: str = "", yes: bool = False, save_only: bool = False) -> None:
    r = collect(s, note)
    text = render(r)
    print(text)
    target = "" if save_only else dsn(s)
    if not target:
        path = save_zip(text)
        print(f"Saved {path}\nNothing was sent. To report a problem, attach it to a new issue: {ISSUES_URL}")
        return
    print("This is everything that would be sent (masked: home folder, user name, notes paths, e-mails, quoted text).")
    if not yes:
        try:
            answer = input("Send it to the Taccuino developers? [y/N] ") if sys.stdin.isatty() else None
        except EOFError:
            answer = None
        if answer is None:
            sys.exit("No terminal to confirm: run `taccuino send-diagnostic --yes`, or --save to only save the zip.")
        if answer.strip().lower() not in ("y", "yes", "s", "si", "sì"):
            path = save_zip(text)
            print(f"Not sent. Saved {path} in case you want to attach it to an issue.")
            return
    try:
        event_id = send(r, text, target)
    except Exception as e:
        path = save_zip(text)
        print(f"Sending failed ({e}). Saved {path}: attach it to a new issue: {ISSUES_URL}")
        return
    try:  # not offered again (os.replace can fail on Windows if another process has the file open)
        CRASH_PATH.replace(CRASH_PATH.with_name("last_crash.sent.json"))
    except OSError:
        pass
    print(f"Sent, thank you. Report id: {event_id} (mention it if you open an issue).")
