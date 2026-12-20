"""Windows: Task Scheduler task that starts the daemon (windowless) at login."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

TASK = "Taccuino"


def install_service() -> None:
    from ...config import DATA_DIR  # imported here: config imports platforms
    exe = Path(sys.executable)
    pyw = exe.with_name("pythonw.exe")
    pyw = pyw if pyw.exists() else exe
    # Register-ScheduledTask first: it works without admin rights and, unlike `schtasks /Create`, lets us turn off
    # the defaults that break a laptop daemon (start only on AC power, stop when unplugged, stop after 72 h).
    ps = (f"$a=New-ScheduledTaskAction -Execute '{pyw}' -Argument '-X utf8 -m taccuino.cli daemon';"
          "$t=New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME;"
          "$s=New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries "
          "-ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1);"
          f"Register-ScheduledTask -TaskName '{TASK}' -Action $a -Trigger $t -Settings $s "
          "-User $env:USERNAME -RunLevel Limited -Force -ErrorAction Stop | Out-Null")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    if r.returncode:  # fallback (needs admin; keeps the AC-power defaults of schtasks)
        tr = f'"{pyw}" -X utf8 -m taccuino.cli daemon'
        r2 = subprocess.run(["schtasks", "/Create", "/SC", "ONLOGON", "/TN", TASK, "/TR", tr, "/RL", "LIMITED", "/F"],
                            capture_output=True, text=True)
        if r2.returncode:
            sys.exit("Register-ScheduledTask: " + r.stderr.strip() + "\nschtasks: " + (r2.stderr or r2.stdout).strip())
        print("Warning: task created with schtasks: Windows may not start it on battery power.")
    subprocess.run(["schtasks", "/Run", "/TN", TASK], capture_output=True)
    print(f"Task \"{TASK}\" created: it starts at every login.\nLog: {DATA_DIR / 'daemon.log'}")


def uninstall_service() -> None:
    subprocess.run(["schtasks", "/End", "/TN", TASK], capture_output=True)
    r = subprocess.run(["schtasks", "/Delete", "/TN", TASK, "/F"], capture_output=True, text=True)
    print("Task removed" if r.returncode == 0 else (r.stderr or r.stdout).strip())


def service_log(lines: int = 200) -> str:
    """The last `lines` lines of the daemon's log (pythonw writes it to daemon.log)."""
    from ...config import DATA_DIR  # imported here: config imports platforms
    path = DATA_DIR / "daemon.log"
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 256 * 1024))  # the tail is enough: the file can be large
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def run_installer(repo: str, ref: str, env: dict) -> bool:
    """Re-runs install.ps1 at `ref` in a new console window and returns at once (True = started in the background).
    It must not run inside this process: uv replaces taccuino.exe, which is locked while we are alive."""
    sets = "".join(f"$env:{k}='{v}';" for k, v in {"TACCUINO_REF": ref, "TACCUINO_REPO": repo, **env}.items())
    ps = (f"Start-Sleep -Seconds 3;{sets}"
          f"irm https://raw.githubusercontent.com/{repo}/{ref}/install.ps1 | iex;"
          "Read-Host 'Press Enter to close'")
    subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "ByPass", "-Command", ps],
                     creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0x10), close_fds=True)
    return True
