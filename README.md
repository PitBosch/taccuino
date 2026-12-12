<p align="center">
  <img src="docs/assets/logo.svg" width="96" alt="Taccuino logo">
</p>

<h1 align="center">Taccuino</h1>

<p align="center"><a href="https://github.com/PitBosch/taccuino/actions/workflows/tests.yml"><img src="https://github.com/PitBosch/taccuino/actions/workflows/tests.yml/badge.svg" alt="tests"></a></p>

An **always-on** meeting recorder, inspired by Granola, with **no bots** joining the call.
It runs on **Windows** and **Linux** and transcribes locally with one of two engines:
- **Parakeet** on the CPU (whisper.cpp), the default: about 230 MB of RAM, faster than Whisper on the GPU, and on
  real calls its transcript is as good;
- **Whisper** large-v3-turbo on an Intel GPU (OpenVINO), the alternative: ~1–2 GB of RAM.

Haiku, through Claude Code by default (`claude -p --model haiku`; other harnesses: see [Harness](docs/reference.md#harness)), reviews the text with your vocabulary and writes the notes.

1. A service keeps listening. When an app (Teams, Meet, Zoom, Slack…) opens the microphone, it records
   **microphone + system audio** on two channels. When the app releases it, recording stops.
2. **During the call** it transcribes in streaming and, every 15 minutes, Haiku corrects the text and adds notes.
   Remote people are told apart by their voice ("Call A", "Call B", …) and Haiku names them when it becomes clear.
3. **At the end of the call** Haiku writes the final note (summary, decisions, actions, participants), picks the title
   and the **subfolder** by looking at what is already in the archive (and says why), and saves it as Markdown.

> Taccuino **never plays any sound**: it only records. The audio stays on the PC; only text goes to the cloud,
> sent to Claude through Claude Code.

Haiku writes the notes in the language spoken in the meeting; the program itself (commands, logs) is in English.

```
 microphone ─┐                         ┌─ L: you + people in the room ─┐
             ├─ audio.flac (stereo) ───┤                               ├─ Parakeet/Whisper ─▶ live.jsonl ─▶ Haiku ─▶ note .md
 system    ──┘    (during the call)    └─ R: remote participants     ─┘
```

## Requirements

| what | details |
|---|---|
| operating system | Windows 10/11 (tested on Windows 11), or Linux with PipeWire (and pipewire-pulse) |
| Python | ≥ 3.10 (3.12 recommended) |
| **A coding-agent harness** | Claude Code (default, Haiku), Codex CLI, Gemini CLI, opencode or a custom command, installed and **logged in** (`claude -p "hello"` must answer); see [Harness](docs/reference.md#harness). **Without one no notes, titles, folder choice or corrections are produced**: transcription still works, locally. Jira needs Claude Code |
| ffmpeg | `ffmpeg` and `ffprobe` in the PATH (external program, not bundled) |
| CPU (Parakeet, the default) | x86-64 with AVX2 (AVX512 is faster) |
| RAM and disk | Parakeet: ~230 MB of RAM live (peak ~370 MB on the final note), ~340 MB on disk. Whisper turbo int8: ~1–2 GB of RAM, ~830 MB on disk |
| compiler | **not needed**: the Parakeet library is downloaded prebuilt. Only if that is not possible (no AVX2, offline) `setup` builds it, and then it needs git, cmake and a C++ compiler (g++ on Linux, Visual Studio Build Tools on Windows) |
| optional, for Whisper | Intel GPU drivers (profile `xe`) or the Intel NPU driver (profile `npu`) |

Figures measured on an i5-1145G7, see [docs/reference.md](docs/reference.md#models). The installation guides for
[Windows](docs/windows/README.md) and [Linux](docs/linux/README.md) list the commands that install these.

## Where to start

| I want to… | go to |
|---|---|
| install it **on Windows** | [docs/windows/README.md](docs/windows/README.md) |
| install it **on Linux** | [docs/linux/README.md](docs/linux/README.md) |
| have **Claude Code** install it | open Claude Code in the repo folder and type: *"follow claude_install.md"* |
| understand commands, settings, vocabularies, models | [docs/reference.md](docs/reference.md) |
| work on the code | [CLAUDE.md](CLAUDE.md) |

## In short

```bash
# Windows (PowerShell, no administrator rights)
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/PitBosch/taccuino/master/install.ps1 | iex"
# Linux
curl -LsSf https://raw.githubusercontent.com/PitBosch/taccuino/master/install.sh | sh

taccuino doctor           # checks requirements: ffmpeg, Claude Code, RAM, model, audio
taccuino                  # console on the meeting in progress (or the last one)
```

The installer sets up Python, Taccuino, the Parakeet library and model and the service for your user; run it again to
upgrade. Manual (developer) install: `pip install -e .` in a venv, then `taccuino setup --download --service`.

`setup` takes the meeting language from the system (`--language it|en|…` to change it) and downloads the Parakeet
library prebuilt for your CPU from this repo's releases (built by GitHub Actions from whisper.cpp + our patch).
To use Whisper on an Intel GPU instead: `taccuino setup --profile xe --download`. Whisper on the CPU with the
encoder read from the SSD (accurate but slow): `taccuino setup --profile whisper-cpu --download`.
The measured comparison of the two engines is in [docs/reference.md](docs/reference.md#parakeet-profile-parakeet).

Daily use:

```bash
taccuino status                     # listening / recording / processing
taccuino start "1:1 with Alex"      # manual recording (in-person meeting)
taccuino split                      # back-to-back calls: closes this meeting and opens another
taccuino note "budget to review"    # note, interpreted by the secretary (Haiku)
taccuino stop
taccuino pause 1h                    # no automatic recording for an hour (resume: `taccuino resume`)
taccuino skip                       # this call must not be recorded: deletes it and ignores the mic until released
```

The notes go to `output_dir` (by default `Documents/Taccuino`; `taccuino setup --output-dir …` to change it).
The Italian command names of older versions (`riassumi`, `chiedi`, `sottotitoli`, `vocabolario`) still work.

## Recording and consent

Taccuino records **everyone in the call**, not only you. This is not legal advice, but keep in mind:

- in many jurisdictions recording a conversation requires the consent of all participants, or of some of them;
- in the EU the GDPR applies to recordings and transcripts of identifiable people;
- **you** are responsible for informing the participants and for complying with local law and your employer's
  policies. When a call must not be recorded: `taccuino skip` (or the tray menu on Windows) deletes it, `taccuino pause` holds automatic recording, `taccuino quit` stops the service, `taccuino config auto_detect false`
  turns off automatic recording.

What stays where: the **audio** stays on your PC (`<data>/meetings/`, deleted after `keep_audio_days`); the
**transcript text** (and your vocabulary, notes and questions) is sent to Anthropic through Claude Code to write
notes, titles and corrections, under your Claude account's terms. See [docs/reference.md](docs/reference.md#data).

## License

MIT, see [LICENSE](LICENSE). Third-party software and models (downloaded by you at setup time, not included in the
repo) keep their own licenses: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## How the repo is organised

```
taccuino/                 Python package (shared logic, the same on every OS)
  platforms/linux/        everything Linux-specific: audio capture (ffmpeg+PipeWire), mic detection, systemd
  platforms/windows/      everything Windows-specific: WASAPI capture, "microphone privacy" registry, Task Scheduler
native/                   whisper.cpp patch (Parakeet and Whisper weights read from disk layer by layer) and pinned commit
docs/
  windows/README.md       installation, requirements and limits on Windows
  linux/README.md         installation, requirements and limits on Linux
  reference.md            commands, settings, vocabularies, model choice, performance
tests/                    python -m unittest discover -s tests (run by GitHub Actions on Linux and Windows)
.github/workflows/        tests, and the prebuilt native library published in the releases
scripts/bench_asr.py      benchmark of the transcription models
claude_install.md         installation procedure for Claude Code
CLAUDE.md                 guide to the code for whoever (or whatever) changes it
```

To add an operating system, add a folder in `taccuino/platforms/` with the same interface
(described in `taccuino/platforms/__init__.py`).
