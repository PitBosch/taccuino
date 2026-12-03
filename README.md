<p align="center">
  <img src="docs/assets/logo.svg" width="96" alt="Taccuino logo">
</p>

<h1 align="center">Taccuino</h1>

An **always-on** meeting recorder, inspired by Granola, with **no bots** joining the call.
It runs on **Windows** and **Linux** and transcribes locally with one of two engines:
- **Whisper** large-v3-turbo on an Intel GPU (OpenVINO), the default when the PC has one;
- **Parakeet** on the CPU (whisper.cpp), for machines without an Intel GPU: about 230 MB of RAM, but on real calls
  its transcript is clearly worse than Whisper's.

Haiku, through Claude Code (`claude -p --model haiku`), reviews the text with your vocabulary and writes the notes.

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
pip install -e .          # in a venv, from the repo folder
taccuino doctor           # checks requirements: compiler, RAM, ffmpeg, Claude Code, model, audio
taccuino setup --download --service   # picks the profile (Whisper on the GPU if there is one), downloads the model, installs the service
taccuino                  # console on the meeting in progress (or the last one)
```

Without an Intel GPU `setup` picks Parakeet and builds its library from whisper.cpp with our patch (git, cmake
and a C++ compiler needed). To force it: `taccuino setup --profile parakeet --download`. Whisper on the CPU with the
encoder read from the SSD (accurate but slow): `taccuino setup --profile whisper-cpu --download`.
The measured comparison of the two engines is in [docs/reference.md](docs/reference.md#parakeet-profile-parakeet).

Daily use:

```bash
taccuino status                     # listening / recording / processing
taccuino start "1:1 with Alex"      # manual recording (in-person meeting)
taccuino split                      # back-to-back calls: closes this meeting and opens another
taccuino note "budget to review"    # note, interpreted by the secretary (Haiku)
taccuino stop
```

The notes go to `output_dir` (by default `Documents/Taccuino`; `taccuino setup --output-dir …` to change it).
The Italian command names of older versions (`riassumi`, `chiedi`, `sottotitoli`, `vocabolario`) still work.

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
tests/                    python -m unittest discover -s tests
scripts/bench_asr.py      benchmark of the transcription models
claude_install.md         installation procedure for Claude Code
CLAUDE.md                 guide to the code for whoever (or whatever) changes it
```

To add an operating system, add a folder in `taccuino/platforms/` with the same interface
(described in `taccuino/platforms/__init__.py`).
