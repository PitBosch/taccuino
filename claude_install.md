# Installing Taccuino with Claude Code

This file is a procedure for **Claude Code**. The user asked you to install Taccuino on this machine:
follow the steps in order, **verify each step before moving on to the next**, and do not say "done" until
the last check has passed. If a step fails twice, stop and explain to the user what you tried.

## Rules

- Speak to the user in their language. Work in the folder of this repo (the one with `pyproject.toml`).
- **Do not download what is not needed**: the ASR model yes; the diarization models only if the user wants them
  (`final_transcribe`). The Parakeet model is ~340 MB (Whisper turbo ~830 MB): say so before downloading on a slow
  connection.
- **Ask the user** (once, all together) before starting: where they want the notes (`output_dir`, it can be an
  Obsidian vault) and whether they want the service at login. You decide the rest.
- Do not change settings the user already has in `config.json`: `taccuino setup` does not, do not do it by hand.
- Do not `git push` or modify the repo: you are installing, not developing.
- Do not run browser tests. Do not record audio without telling the user (the final test needs it: ask).
- **Tell the user** (once, before step 4) that Taccuino records the other participants too, that they must inform them
  and follow local law and their employer's rules, and that the transcript text goes to Anthropic: see
  [Recording and consent](README.md#recording-and-consent).

## 1. Understand the machine

- **Windows** → PowerShell. **Linux** → bash. Nothing else is needed beforehand: the installer brings its own Python.
- On Linux `ffmpeg` (with `ffprobe`) and PipeWire with pipewire-pulse must exist: `ffmpeg -version`. If ffmpeg is
  missing the installer prints the exact `sudo` command for the distribution and stops: ask the user to run it (do not
  use sudo without asking). On Windows a portable ffmpeg is downloaded if there is none.
- In any case an **authenticated Claude Code** is needed (a Claude account; without it there are no notes, only the
  local transcript): `claude -p "hello"` must answer. If it does not, ask the user to log
  in (`! claude` in the prompt) and try again.

No compiler is needed: the Parakeet library is downloaded prebuilt. Only if `setup` says it has to build it (CPU without
AVX2, no internet access to GitHub) install git, cmake and a compiler (Linux: `git cmake g++`; Windows: `Git.Git`,
`Kitware.CMake` and Visual Studio Build Tools with the "Desktop development with C++" workload).

## 2. Install (one command, per user, no administrator rights)

```powershell
# Windows
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/PitBosch/taccuino/master/install.ps1 | iex"
```

```bash
# Linux
curl -LsSf https://raw.githubusercontent.com/PitBosch/taccuino/master/install.sh | sh
```

It installs uv, Taccuino (own Python 3.12), ffmpeg on Windows if missing, and runs
`taccuino setup --yes --download --service` itself. If the user does not want the service or the download now, set
`TACCUINO_NO_SERVICE=1` / `TACCUINO_NO_DOWNLOAD=1` (Linux also accepts `--no-service`, `--no-download`; for a branch or
tag `TACCUINO_REF`). It can take several minutes (the Parakeet model is ~340 MB). Open a new shell afterwards.

Check: `taccuino --help` prints the commands. If `taccuino` is not found, use `~/.local/bin/taccuino`
(Windows: `%USERPROFILE%\.local\bin\taccuino.exe`).

<details><summary>Developer install from a checkout (instead of the above)</summary>

```bash
# Windows                                  # Linux
py -3.12 -m venv .venv                     python3 -m venv .venv
.venv\Scripts\pip install -e .             .venv/bin/pip install -e .
```

Then `taccuino setup --yes --download --service` as in step 4. Whisper (OpenVINO) is an extra: `pip install -e ".[whisper]"`.
</details>

## 3. Diagnosis

```bash
taccuino doctor
```

(use the full path of the executable in the venv if `taccuino` is not in the PATH). Read every line:

| line | if ✗ |
|---|---|
| `ffmpeg` / `ffprobe` | install them (step 1) |
| `Claude Code` | log in (step 1) |
| `model …`, `Parakeet library` and `daemon` | normal now: fixed in step 4 |
| `OpenVINO` | only blocks with a Whisper profile (install the whisper extra, the line says how); with Parakeet it is informative (`·`) |

`·` are information, not problems. Do not move to step 4 with other ✗.

## 4. Configuration, model and service

The installer already ran `setup` with the defaults. To apply what the user chose (or if you installed from a checkout):

```bash
taccuino setup --yes --download --service --output-dir "<folder chosen by the user>"
```

Leave out `--output-dir` if the user accepts the default (`Documents/Taccuino`) and `--service` if they do not want it.
`setup` configures the `parakeet` profile and the meeting language (from the system; add `--language it|en` if the
user wants another), **downloads the Parakeet library** prebuilt for this CPU (if that fails it builds it: git + cmake +
compiler, a few minutes) and downloads the model; report what it prints to the user.

- If the build fails and cannot be fixed (missing compiler, unsupported CPU), Whisper is the alternative:
  `taccuino setup --yes --download --profile xe` (Intel GPU) or `--profile cpu` (they need the whisper extra, see step 3). The model is then picked from the RAM
  (heuristic thresholds, not measured: suggest `scripts/bench_asr.py` on tight machines).
- **The NPU is never picked automatically** (unstable in long calls). If the user wants it: `--profile npu`.

Check: `taccuino doctor` must now show ✓ on the model, on the Parakeet library and on `daemon: running` (if you
installed the service).

## 5. Test (ask for permission: it records audio)

1. `taccuino status` → "○ listening, no meeting".
2. `taccuino start "test"`; ask the user to speak for ~30 seconds (also with a video playing, for the system
   channel); then `taccuino stop`. Recordings < 60 s that are not manual are discarded: this one is manual, it is kept.
3. Wait for the note (1–3 minutes: Haiku): a `.md` must appear in `output_dir`. If it does not, read the daemon log
   (Windows: `%LOCALAPPDATA%\taccuino\daemon.log`; Linux: `journalctl --user -u taccuino`).
4. Optional: open a call (Teams/Meet) and check that `taccuino status` says "● recording".

## 6. Summary for the user

Write: detected system and hardware, chosen profile/model and why, where notes and data are, how to open the console
(`taccuino`), and **what you did not verify** (for example a real call, the NPU, the service after a reboot).

## Known problems

- **Windows**: `taccuino` not recognised in PowerShell → open a new one (the installer adds `%USERPROFILE%\.local\bin`
  to the user PATH) or use the full path of `taccuino.exe` there.
  `schtasks` denied without administrator → there is already an automatic fallback. Broken accents → `PYTHONUTF8`.
  `parakeet-build` says the file is in use → a Taccuino process has the old library loaded: the new one is installed
  anyway, restart Taccuino (`taccuino quit`, then `taccuino install-service`).
- **No system audio** (only the microphone in the note): Teams/Meet uses a device other than the default;
  see `taccuino devices` and `taccuino config system_source`.
- **High RAM**: only one model at a time is in memory; Parakeet ~200–300 MB, Whisper `turbo-int8` ~1–2 GB.
- **Linux**: audio/systemd integration is covered only partially by the tests (`docs/linux/README.md`): if a step
  fails, report the exact error to the user.
