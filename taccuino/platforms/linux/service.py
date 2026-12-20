"""Linux: systemd user service that starts the daemon."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

UNIT = Path.home() / ".config/systemd/user/taccuino.service"

SERVICE = """[Unit]
Description=Taccuino - local meeting notes
After=pipewire.service pipewire-pulse.service
Wants=pipewire-pulse.service

[Service]
ExecStart={exe} daemon
Restart=on-failure
RestartSec=5
Environment=PATH={path}
Nice=5

[Install]
WantedBy=default.target
"""


def install_service() -> None:
    from ... import llm  # imported here: config imports platforms
    from ...config import load_settings
    s = load_settings()
    exe = shutil.which("taccuino") or str(Path(sys.argv[0]).resolve())
    UNIT.parent.mkdir(parents=True, exist_ok=True)
    path = ":".join(dict.fromkeys([str(Path(exe).parent), *llm.bin_dirs(s),
                                   str(Path.home() / ".local/bin"), "/usr/local/bin", "/usr/bin", "/bin"]))
    was_running = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "taccuino.service"]).returncode == 0
    UNIT.write_text(SERVICE.format(exe=exe, path=path))
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", "taccuino.service"], check=True)
    print(f"Installed {UNIT}\nLogs: journalctl --user -u taccuino -f")
    if was_running:  # re-running the installer upgrades the files, but `enable --now` leaves the old daemon running
        _restart_unless_recording()


def _restart_unless_recording() -> None:
    from ...cli import _state  # imported here: config imports platforms
    st = _state() or {}
    if st.get("recording"):
        print("A call is being recorded: the daemon keeps the old version until you restart it after the call\n"
              "  systemctl --user restart taccuino")
        return
    subprocess.run(["systemctl", "--user", "restart", "taccuino.service"], check=True)
    print("Daemon restarted on the new version")


def uninstall_service() -> None:
    subprocess.run(["systemctl", "--user", "disable", "--now", "taccuino.service"])
    UNIT.unlink(missing_ok=True)
    subprocess.run(["systemctl", "--user", "daemon-reload"])
    print("Service removed")


def service_log(lines: int = 200) -> str:
    """The last `lines` lines of the daemon's log (the systemd user journal)."""
    try:
        r = subprocess.run(["journalctl", "--user", "-u", "taccuino", "-n", str(lines), "--no-pager", "-o", "short-iso"],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout if r.returncode == 0 else ""


def service_installed() -> bool:
    """True if the systemd user unit exists (`taccuino update` keeps a no-service install without one)."""
    return UNIT.exists()


def run_installer(repo: str, ref: str, env: dict) -> bool:
    """Re-runs install.sh at `ref` in this terminal (files in use can be replaced on Linux). False = ran here.
    The script is downloaded first: with `curl … | sh` a failed download would look like a successful upgrade."""
    import os
    import tempfile
    url = f"https://raw.githubusercontent.com/{repo}/{ref}/install.sh"
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "install.sh"
        fetch = (["curl", "-LsSf", "-o", str(script), url] if shutil.which("curl")
                 else ["wget", "-qO", str(script), url])
        if subprocess.run(fetch).returncode or not script.exists() or not script.stat().st_size:
            sys.exit(f"could not download {url}")
        r = subprocess.run(["sh", str(script)], env={**os.environ, "TACCUINO_REF": ref, "TACCUINO_REPO": repo, **env})
    if r.returncode:
        sys.exit(f"the installer failed (exit {r.returncode})")
    return False
