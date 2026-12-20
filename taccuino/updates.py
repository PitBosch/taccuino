"""Update check and `taccuino update`.

The check is one anonymous GET to the GitHub releases API: nothing about the user or the machine is sent. The answer
is cached in `<data>/update_check.json` for a day, so the console never waits on the network: it reads the cache and,
when the cache is old, refreshes it in a background thread (the notice then shows the next time).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request

from .config import DATA_DIR

REPO = os.environ.get("TACCUINO_REPO", "PitBosch/taccuino")
CACHE_PATH = DATA_DIR / "update_check.json"
CHECK_EVERY = 24 * 3600
_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")  # app releases; the `native-…` releases are skipped


def current_version() -> str:
    try:
        from importlib.metadata import version
        return version("taccuino")
    except Exception:  # running from a checkout that was never installed
        return "0.0.0"


def parse(v: str) -> tuple[int, int, int] | None:
    m = _TAG.match(v if v.startswith("v") else "v" + v)
    return tuple(int(x) for x in m.groups()) if m else None


def newest_tag(releases: list[dict]) -> str | None:
    """The highest vX.Y.Z tag among published, non-prerelease releases."""
    tags = [r.get("tag_name", "") for r in releases if not r.get("draft") and not r.get("prerelease")]
    tags = [t for t in tags if parse(t)]
    return max(tags, key=parse) if tags else None


def fetch_latest(timeout: float = 4.0) -> str | None:
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/releases?per_page=30",
                                 headers={"Accept": "application/vnd.github+json",
                                          "User-Agent": f"taccuino/{current_version()}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return newest_tag(json.load(r))


def _read_cache() -> dict:
    try:
        c = json.loads(CACHE_PATH.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(c, dict) or not isinstance(c.get("checked", 0), (int, float)):
        return {}
    return c


def refresh() -> str | None:
    """Asks GitHub now and stores the answer; None (and nothing stored) on any error."""
    try:
        tag = fetch_latest()
    except Exception:
        return None
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps({"checked": time.time(), "latest": tag}))
    except OSError:
        pass
    return tag


def enabled(s) -> bool:
    return bool(getattr(s, "check_updates", True)) and not os.environ.get("TACCUINO_NO_UPDATE_CHECK")


_INSTALLED = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(.*)$")


def _installed(v: str) -> tuple[int, int, int, int] | None:
    """The installed version, pre-releases included: 0.2.0rc1 sorts below 0.2.0, so a release candidate is told
    when the final release is out."""
    m = _INSTALLED.match(v)
    if not m or m.groups()[:3] == ("0", "0", "0"):  # 0.0.0…: a checkout, not an install: stay quiet
        return None
    return (*(int(x) for x in m.groups()[:3]), 0 if m.group(4) else 1)


def available(latest: str | None, current: str | None = None) -> bool:
    cur, new = _installed(current or current_version()), parse(latest or "")
    return bool(cur and new and (*new, 1) > cur)


def notice(s, background: bool = True) -> str | None:
    """A one-line notice if a newer release is known, else None. Never blocks: a stale cache is refreshed in a
    daemon thread when `background` is True."""
    if not enabled(s):
        return None
    cache = _read_cache()
    if background and time.time() - cache.get("checked", 0) > CHECK_EVERY:
        threading.Thread(target=refresh, daemon=True).start()
    latest = cache.get("latest")
    if available(latest):
        return f"Taccuino {latest} is out (you have {current_version()}): run `taccuino update`"
    return None


def _installed_extras() -> dict:
    """Installer options that keep what this install already has."""
    import importlib.util
    from . import platforms
    env = {}
    if importlib.util.find_spec("openvino") is not None:
        env["TACCUINO_WHISPER"] = "1"  # otherwise the upgrade would drop OpenVINO
    if not platforms.service_installed():
        env["TACCUINO_NO_SERVICE"] = "1"  # otherwise the installer would start recording at every login
    return env


def _wait_daemon_exit(timeout: float = 60.0) -> bool:
    """The daemon deletes state.json as its very last step: wait for that (closing a recording takes a moment)."""
    from .config import STATE_PATH
    end = time.time() + timeout
    while time.time() < end:
        if not STATE_PATH.exists():
            return True
        time.sleep(0.5)
    return False


def update(yes: bool = False, ref: str = "") -> None:
    """`taccuino update`: finds the newest release and re-runs the installer at that tag."""
    import sys
    from . import platforms
    cur = current_version()
    if not ref:
        try:
            ref = fetch_latest(timeout=10)
        except Exception as e:
            sys.exit(f"Could not reach GitHub ({e}). Re-run the install command by hand to upgrade.")
        if not ref:
            sys.exit("No release found on GitHub.")
        if not available(ref, cur):
            if (c := _installed(cur)) and (*parse(ref), 1) < c:
                print(f"Taccuino {cur} is newer than the latest release ({ref}): nothing to upgrade.")
            else:
                print(f"Taccuino {cur} is up to date (latest release: {ref}).")
            return
    print(f"Taccuino {cur} → {ref}. The installer runs again; your settings, models, meetings and notes stay.")
    if not yes:
        try:
            answer = input("Upgrade now? [Y/n] ") if sys.stdin.isatty() else None
        except EOFError:
            answer = None
        if answer is None:
            sys.exit("No terminal to confirm: run `taccuino update --yes`.")
        if answer.strip().lower() not in ("", "y", "yes", "s", "si", "sì"):
            print("Nothing done.")
            return
    from .cli import _send, _state
    extras = _installed_extras()
    if _state():
        print("Stopping the daemon (a recording in progress is closed and kept) …")
        _send("quit")
        if not _wait_daemon_exit():
            sys.exit("The daemon did not stop within a minute: nothing was upgraded. Try again in a moment.")
    if platforms.run_installer(REPO, ref, extras):
        print("The installer is running in a new window: it waits until every Taccuino window (captions, console) is "
              "closed, so Windows can replace the program. Result in " + str(DATA_DIR / "update.log"))
    else:
        CACHE_PATH.unlink(missing_ok=True)
        print(f"Taccuino upgraded to {ref}.")


def startup_notices(s=None) -> list[str]:
    """Lines the console shows when it opens: a newer release, a daemon crash to report. Never raises."""
    out = []
    try:
        from .config import load_settings
        s = s or load_settings()
        if n := notice(s):
            out.append(n)
        from .diagnostics import crash_notice
        if n := crash_notice():
            out.append(n)
    except Exception:
        pass
    return out
