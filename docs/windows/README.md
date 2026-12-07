# Taccuino on Windows

Tested on Windows 11 with an Intel Core Ultra 7 155H (Arc iGPU + NPU), 15.5 GB of RAM: service at login, microphone +
system audio capture, live transcription with Parakeet on the CPU (the default) and with Whisper on the GPU (`xe`),
notes and titles with Haiku, folder choice. On real Teams calls Parakeet is as good as Whisper, faster, uses ~230 MB
of RAM and leaves the GPU to Teams.

## How it works here

- **Audio**: microphone + loopback of the default output via WASAPI (`soundcard` library). Same FLAC as on Linux:
  L = microphone, R = system audio. If the default microphone or output changes during the call, the capture reopens
  them by itself within ~5 s.
- **Meeting detection**: from the "microphone privacy" registry (the apps you see in Settings → Privacy → Microphone
  while they use it: Teams, Chrome, Zoom…).
- **Service**: a Task Scheduler task that starts the daemon at login, with no windows. It also works without
  administrator rights (it falls back to `Register-ScheduledTask` for the current user only).
- **Data**: `%LOCALAPPDATA%\taccuino` (models, meetings, `config.json`, `daemon.log`). Notes in `Documents\Taccuino`
  (also when Documents is on OneDrive).

Code: `taccuino/platforms/windows/`.

## Installation (PowerShell)

```powershell
winget install Python.Python.3.12        # or from python.org, with "tcl/tk" (needed by the captions)
winget install Gyan.FFmpeg               # ffmpeg in the PATH; reopen the terminal afterwards
winget install Git.Git
setx PYTHONUTF8 1                        # once: files and notes in UTF-8 (accents!)
# reopen the terminal, then:
git clone https://github.com/PitBosch/taccuino; cd taccuino
py -3.12 -m venv .venv
.venv\Scripts\pip install -e .
.venv\Scripts\taccuino doctor            # all ✓ except model, library and daemon (fixed by the next step)
.venv\Scripts\taccuino setup --download --service
.venv\Scripts\taccuino status
```

To use Whisper on the GPU instead: `.venv\Scripts\taccuino setup --profile xe --download` (no compiler needed).
The Parakeet library is downloaded prebuilt. To build it yourself (`taccuino parakeet-build`): `winget install
Kitware.CMake Microsoft.VisualStudio.2022.BuildTools` with the "Desktop development with C++" workload.
If `taccuino parakeet-build` says the file is in use, Taccuino still has the old library loaded: the new one is
installed anyway, restart with `taccuino quit` and `taccuino install-service`.

Requirements: see [Requirements](../../README.md#requirements) (in short: a logged-in Claude Code, `claude -p "hello"`
must answer; for Whisper, up-to-date Intel graphics drivers for the GPU and the Intel NPU driver for the NPU).

To have `taccuino` in any PowerShell, add to the profile (PowerShell 7: `$PROFILE`; Windows PowerShell 5.1 has a
different profile, `Documents\WindowsPowerShell\Microsoft.PowerShell_profile.ps1`):

```powershell
function taccuino { $env:PYTHONUTF8 = 1; & "C:\path\to\the\repo\.venv\Scripts\taccuino.exe" @args }
```

## Try it

1. `taccuino start "test"`, speak for 1-2 minutes, `taccuino stop` → after a few minutes the note is in `Documents\Taccuino`.
2. Open a Teams call: within ~5 s `taccuino status` must say "● recording … (MSTeams)".
3. During the call: `taccuino` (console) or `taccuino captions` (small window).
4. Log: `%LOCALAPPDATA%\taccuino\daemon.log`. To stop: `taccuino quit`. To remove the service: `taccuino uninstall-service`.

## Limits and things to know

- **NPU**: with the `npu` profile we saw `ZE_RESULT_ERROR_DEVICE_LOST` twice during Teams calls (cause not
  confirmed). On a device error Whisper reloads on the same device and retries (twice). `taccuino setup` never picks
  the NPU by itself.
- **RAM**: Parakeet ~230 MB. With Whisper large-v3-turbo int8 loaded the live worker process takes about 1-2 GB; on
  tighter machines `taccuino setup --profile xe` proposes `turbo-int4` or `small-int8` (heuristic thresholds, not
  measured: try with `scripts/bench_asr.py`). Only one model is in RAM at a time.
- **Teams with a device other than the Windows default**: the system audio is not recorded. Align Teams' device or
  set `system_source`.
- **PowerShell 5.1 and 7** have separate profiles. `schtasks /SC ONLOGON` needs administrator rights (there is the fallback).
- The simple console (`--plain`) has no command history; the TUI does.
- Never use `os.kill(pid, 0)` on Windows to see whether a process is alive: it terminates the process.

## If something goes wrong

`taccuino doctor` says what is missing. Then: `taccuino status`, `%LOCALAPPDATA%\taccuino\daemon.log`, and for a stuck
live worker `meetings\<folder>\live.driver` (last heartbeat) and `live.jsonl` (transcribed lines).
