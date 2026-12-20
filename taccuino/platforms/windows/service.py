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


def service_installed() -> bool:
    """True if the scheduled task exists (`taccuino update` keeps a no-service install without one)."""
    try:
        return subprocess.run(["schtasks", "/Query", "/TN", TASK], capture_output=True).returncode == 0
    except OSError:
        return False


def _ps(v) -> str:
    """A PowerShell single-quoted literal (paths can hold an apostrophe: C:\\Users\\O'Brien)."""
    return "'" + str(v).replace("'", "''") + "'"


# Runs in its own console after `taccuino update` has exited. Windows cannot delete a program or library that is
# running, and uv deletes the tool's venv before writing the new one: if one is still in use the deletion stops
# halfway and leaves a broken install. So it first waits (at most 2 minutes) until nothing of the install runs (the
# daemon, the console, captions, a live worker), and gives up without touching it if that never happens. The test is
# opening every .exe/.dll/.pyd of the venv for writing, which fails while it is loaded: a process list is not enough
# (the venv's python.exe runs the base interpreter as a child), nor is renaming the folder (seen on windows-latest:
# allowed with a python.exe running inside). Progress and the result go to update.log (the last line is "ok <ref>"
# or "failed: …"); the window stays open so a failure can be read.
_UPDATE_PS = r"""
$venv = @VENV@; $log = @LOG@
function Note($m) { Write-Host $m; Add-Content -Path $log -Value $m -Encoding UTF8 }
function InUse {
    if (Get-Process -Name taccuino -ErrorAction SilentlyContinue) { return $true }
    if (-not (Test-Path -LiteralPath $venv)) { return $false }
    foreach ($f in Get-ChildItem -LiteralPath $venv -Recurse -File -Include *.exe, *.dll, *.pyd -ErrorAction SilentlyContinue) {
        try { [IO.File]::Open($f.FullName, 'Open', 'ReadWrite', 'None').Close() } catch {
            $e = $_.Exception; if ($e.InnerException) { $e = $e.InnerException }
            if ($e -is [IO.IOException]) { return $true } }
    }
    return $false
}
function Users { Get-CimInstance Win32_Process | Where-Object { "$($_.ExecutablePath) $($_.CommandLine)" -match 'taccuino' } |
    ForEach-Object { "$($_.ProcessId) $($_.ExecutablePath)" } }
Set-Content -Path $log -Value "upgrade to @REF@ started $(Get-Date -Format s)" -Encoding UTF8
try {
    $until = (Get-Date).AddMinutes(2)
    while (InUse) {
        if ((Get-Date) -ge $until) {
            Note "still in use: $((Users) -join '; ')"
            throw 'Taccuino is still running: close every Taccuino window, then run taccuino update again'
        }
        Write-Host 'Waiting for Taccuino to close (daemon, console, captions) ...'; Start-Sleep -Seconds 2
    }
    Note "nothing in use at $(Get-Date -Format o): running the installer"
@ENV@
    irm @URL@ | iex
    Note "ok $env:TACCUINO_REF"
} catch {
    Note "running: $((Users) -join '; ')"
    Note "failed: $($_.Exception.Message)"
    Write-Host 'The upgrade failed. Close every Taccuino window and run: taccuino update' -ForegroundColor Red
} finally {
    if (-not $env:TACCUINO_UPDATE_NO_PAUSE) { Read-Host 'Press Enter to close' }
}
"""


def update_script(repo: str, ref: str, env: dict, log) -> str:
    sets = "\n".join(f"$env:{k} = {_ps(v)}" for k, v in {"TACCUINO_REF": ref, "TACCUINO_REPO": repo, **env}.items())
    return (_UPDATE_PS.replace("@VENV@", _ps(sys.prefix)).replace("@LOG@", _ps(log)).replace("@ENV@", sets)
            .replace("@REF@", ref.replace("'", "").replace('"', "").replace("$", "").replace("`", ""))
            .replace("@URL@", _ps(f"https://raw.githubusercontent.com/{repo}/{ref}/install.ps1")))


def run_installer(repo: str, ref: str, env: dict) -> bool:
    """Re-runs install.ps1 at `ref` in a new console window and returns at once (True = started in the background).
    It must not run inside this process: uv replaces taccuino.exe and the venv, which are locked while we are alive."""
    from ...config import DATA_DIR  # imported here: config imports platforms
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log = DATA_DIR / "update.log"
    log.unlink(missing_ok=True)
    script = DATA_DIR / "update.ps1"
    script.write_text(update_script(repo, ref, env, log), encoding="utf-8-sig")  # BOM: PowerShell 5.1 reads UTF-8
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "ByPass", "-File", str(script)]
    new_console = getattr(subprocess, "CREATE_NEW_CONSOLE", 0x10)
    # out of the job of uv's taccuino.exe launcher, which may kill its children when it exits
    breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
    try:
        subprocess.Popen(cmd, creationflags=new_console | breakaway, close_fds=True)
    except OSError:  # the job does not allow breaking away
        subprocess.Popen(cmd, creationflags=new_console, close_fds=True)
    return True
