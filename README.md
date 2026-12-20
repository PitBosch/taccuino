<p align="center">
  <img src="docs/assets/logo.svg" width="96" alt="Taccuino logo">
</p>

<h1 align="center">Taccuino</h1>

<p align="center"><b>The meeting recorder for the laptop IT gave you.</b><br>
Always on, no bot in the call, live transcript on the CPU in under 300 MB of RAM,<br>
Markdown notes written by the coding agent you already use.</p>

<p align="center">
<a href="https://github.com/PitBosch/taccuino/actions/workflows/tests.yml"><img src="https://github.com/PitBosch/taccuino/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
<a href="https://github.com/PitBosch/taccuino/actions/workflows/install.yml"><img src="https://github.com/PitBosch/taccuino/actions/workflows/install.yml/badge.svg" alt="installers"></a>
<img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-informational" alt="Windows | Linux">
<img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
</p>

<p align="center"><img src="docs/assets/demo.gif" width="900" alt="Taccuino demo: a Teams call starts, the live transcript streams in the console, questions and notes are typed in the bar, the Markdown note is filed into the right folder"></p>

**Teams is open? It's recording.** Taccuino is a tiny background service: when any app (Teams, Meet, Zoom, Slack…)
opens the microphone, it records **your mic and the call audio**, transcribes it **live on the CPU**, and when the
call ends your coding agent (**Claude Code, Codex, Gemini CLI, opencode** or any command) writes a Markdown note
(summary, decisions, action items) and files it in the right folder of your **Obsidian** vault or any notes folder.

**No Electron. No bundled Chromium. No account, no telemetry.** Your meeting recorder shouldn't need more RAM than
the meeting app it's recording.

> *Taccuino* (ta-KWEE-no) is Italian for "notebook".

## Install

```powershell
# Windows: PowerShell, no administrator rights, no Python or compiler needed
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/PitBosch/taccuino/master/install.ps1 | iex"
```

```bash
# Linux (PipeWire)
curl -LsSf https://raw.githubusercontent.com/PitBosch/taccuino/master/install.sh | sh
```

The script ([install.ps1](install.ps1), [install.sh](install.sh): read it first if you like) installs
[uv](https://github.com/astral-sh/uv) and a private Python for your user, Taccuino, the transcription model and its
prebuilt library, ffmpeg if missing (portable copy on Windows), and a service that starts at login. Run it again to
upgrade (or `taccuino update`; the console tells you when a new release is out); `-Uninstall` / `--uninstall` removes it and keeps your notes. On Windows you can also download
`Install-Taccuino.cmd` from the [latest release](https://github.com/PitBosch/taccuino/releases/latest) and
double-click it. Details:
[Windows](docs/windows/README.md) · [Linux](docs/linux/README.md) · have your agent do it: open Claude Code in the repo
and say *"follow claude_install.md"*.

Then: `taccuino doctor` checks everything, `taccuino` opens the console on the meeting in progress.

## Built for weak work laptops

The typical corporate laptop: an integrated GPU, 16 GB of RAM already eaten by Teams, Outlook, Chrome and the
antivirus, no admin rights. Taccuino is designed for that machine.

**Measured** (i5-1145G7, Iris Xe, 16 GB; sum of all Taccuino processes, PSS sampled every 0.5 s):

| what Taccuino is doing | RAM |
|---|---|
| waiting for a call (all day) | **25 MB** |
| live transcription during the call | **~190 MB** typical, **305 MB** peak |
| writing the note at the end (your harness runs for a few seconds) | ~130 MB, then gone |

No GPU needed: it stays free for Teams, which uses it for video.

### Compared with an Electron app with a local LLM

[Yogurt](https://github.com/FrigadeHQ/yogurt) is a nice open-source, Electron-based Granola alternative that runs
everything locally, including the LLM for the notes. Its README asks for **at least 8 GB of memory** and says that
on a computer too slow to transcribe live, it transcribes after the meeting ends. Rough RAM for that kind of stack
(**an estimate, not a measurement of Yogurt**):

| | Taccuino (measured) | Electron + local LLM (estimate) |
|---|---|---|
| app shell | none (a 25 MB service) | Electron: ~200–400 MB (Chromium + Node processes) |
| live transcription (same model: Parakeet TDT 0.6B v3 on whisper.cpp) | **~190–305 MB**: weights read from disk | **~590 MB**: whole model in RAM (we measured Parakeet q4 loaded the stock way: 587 MB) |
| notes | your coding agent, ~130 MB for a few seconds | a 3B model in 4-bit: ~2 GB of weights + ~0.3–0.5 GB of context ≈ **2.5 GB** |
| **total, during the call** | **≈ 0.2–0.3 GB** | **≈ 0.8–1 GB** |
| **total, while writing notes** | **≈ 0.3 GB** | **≈ 3.3–3.5 GB** |

The trade-off is real: Yogurt keeps the notes 100% local, Taccuino sends the transcript text to the model behind
your coding agent. If your laptop has RAM to spare and you want no cloud at all, use Yogurt. If it doesn't, or you
already live in Claude Code / Codex and Obsidian, Taccuino is for you.

### How it stays under 300 MB

- **Encoder weights streamed from disk.** Our patch to whisper.cpp ([`native/`](native/)) keeps the large matrices of
  the encoder on the SSD and reads them layer by layer, while the previous layer is being computed: only two layer
  slots (~14 MB each) are in RAM, and the reads hide behind the computation. Same model, same 30 s of audio:
  **587 MB → 305 MB**.
- **Parakeet TDT 0.6B v3**, 4-bit (NVIDIA, 25 European languages): faster than Whisper on the GPU (live latency
  1.6 s vs 2.3 s) and, on real Teams calls, about as accurate (median WER 11.9% vs 10.6% on clean recordings).
- **One model in RAM at a time**, nothing else resident: no browser engine, no local LLM.
- **Prebuilt library** for AVX2 and AVX512 CPUs, built by GitHub Actions from whisper.cpp + the patch, SHA-256
  checked: no compiler on your machine.

We got there by benchmarking every option we could think of against a target of "Whisper-like quality, live, under
500 MB" (Italian real calls, i5-1145G7):

| approach | peak RAM | live? | outcome |
|---|---|---|---|
| Whisper large-v3-turbo int8, Intel GPU (OpenVINO): where we started | 1609 MB | yes | accurate, but RAM-hungry and competes with Teams for the GPU |
| Whisper turbo, int4 / dropped int8 weights | 949–1198 MB | yes | lost accuracy, still too big |
| Whisper turbo, encoder split in 8 slices loaded one at a time | 392 MB | no | fits, but only after the call |
| Whisper turbo on whisper.cpp with our layer streaming | ~500 MB | no | 17–60 s per 30 s window on a laptop CPU |
| Parakeet q4, whole model in RAM | 587 MB | yes | good, still over target |
| **Parakeet q4 with our layer streaming** | **305 MB** | **yes** | **the default** |

Full numbers and methodology: [docs/reference.md](docs/reference.md#models).

### Does squeezing it cost accuracy?

Not measurably on clean English. Our build (4-bit, weights streamed from disk, exactly as Taccuino runs it on the
CPU) against NVIDIA's published numbers for the full-precision model:

| English test set (200 random utterances each) | Taccuino's Parakeet | full precision (NVIDIA) |
|---|---|---|
| LibriSpeech test-clean | **1.81%** WER | 1.93% |
| LibriSpeech test-other | **3.74%** WER | 3.59% |
| FLEURS en_us | 6.61% WER | 4.85% |

0.8 s per utterance on a laptop CPU (RTF 0.08–0.13), peak RSS 300–335 MB. With ~4k words per set the differences on
LibriSpeech are within noise (±0.3 points). The FLEURS gap is partly the test: its references often miss words that
are audibly spoken, which count as errors; the rest are mostly proper nouns (that is what `Vocabulary.md` is for).
Published numbers: [model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), full test sets.

## What it does

1. **Always on.** A service notices when an app opens the microphone and records mic + system audio on two channels;
   it stops when the app lets go. Manual recording for in-person meetings: `taccuino start`.
2. **Live transcript** in the console, with remote voices told apart ("Call A", "Call B") and named when it becomes
   clear who is who. Every 15 minutes the agent cleans up the text with your vocabulary and adds notes.
3. **Type in the bar during the call**: ask a question (*"what did Sam say about the crashes?"*), `r` for a recap of
   the last minutes, `n` + a note for the secretary.
4. **At the end**, the agent writes the note (summary, decisions, actions, participants), picks the title and the
   **folder** by looking at what is already in your archive, and saves it as Markdown.
5. **Your vocabulary**: names, projects and jargon from a `Vocabulary.md` in your vault boost both the transcription
   and the notes.
6. **Pause and skip**: `taccuino pause 1h`, `taccuino skip` (deletes the current recording and ignores this call). On
   Windows and on Linux desktops a tray icon shows the state (green listening, red recording, amber paused) with the
   same actions.
7. **Wake words**: `taccuino wake YourName "your project"` and you get a silent notification when someone in the call
   says one of them while you are not talking (a tray balloon on Windows, a desktop notification on Linux; it says
   "Wake: " and the word heard, nothing from the call).

Taccuino **never plays any sound**. Notes are written in the language spoken in the meeting.

## Your harness, your model

The notes are written by a coding-agent CLI run headless, read-only (no shell, no file writes, no web).

> **Already have Claude Code, Codex, Gemini CLI or opencode installed and logged in? There is nothing to do.** The
> installer runs `taccuino setup`, which finds it and uses it (Claude Code first if you have several).
> `taccuino doctor` shows which one and its version.

No harness yet? Install and log in to one, then let Taccuino pick it up:

```bash
taccuino setup          # detects the installed harnesses and picks one
```

To choose a specific one:

```bash
taccuino setup --llm claude     # Claude Code, Haiku (the default)
taccuino setup --llm codex      # OpenAI Codex CLI, the model configured in Codex
taccuino setup --llm gemini     # Google Gemini CLI, flash
taccuino setup --llm opencode   # opencode, the model configured in opencode

taccuino config llm_model <model>   # optional: another model for that harness
```

Or **100% local**, with any command that reads the prompt on stdin and prints the answer, e.g. a small model in
[Ollama](https://ollama.com) (it needs RAM and is slow on a laptop CPU, so it suits machines with memory to spare):

```bash
taccuino config llm custom
taccuino config llm_command '["ollama", "run", "--nowordwrap", "--hidethinking", "llama3.2:3b"]'
```

| `llm` | runs | default model |
|---|---|---|
| `claude` (default) | `claude -p`, no shell/write/web tools | Haiku |
| `codex` | `codex exec --sandbox read-only` | the one configured in Codex |
| `gemini` | `gemini -p --approval-mode plan` | flash |
| `opencode` | `opencode run --agent plan`, edit/bash/web denied | the one configured in opencode |
| `custom` | any command: prompt on stdin, answer on stdout | yours |

Without any harness transcription still works, there are just no notes. Only Claude Code can look inside your notes
archive to choose the folder (the others get the list of folders) and file Jira tasks. Details:
[docs/reference.md](docs/reference.md#harness). Your notes are plain Markdown files, so your agent can already read
and search them: no MCP server needed.

## Daily use

```bash
taccuino status                     # listening / recording / paused
taccuino                            # console: live transcript, questions, recap, notes
taccuino start "1:1 with Alex"      # manual recording (in-person meeting)
taccuino split                      # back-to-back calls: close this meeting, open a new one
taccuino pause 1h | resume | skip   # see above
taccuino process call.mp4           # notes from an existing audio/video file
```

Notes go to `output_dir` (default `Documents/Taccuino`; your Obsidian vault works great). All commands and settings:
[docs/reference.md](docs/reference.md).

## FAQ

**I already have Python. Will it mess with it?** No. The installer gives Taccuino its own isolated environment (it
reuses a Python 3.12 if you have one, otherwise uv downloads a private one that is not put on your PATH). Your Python,
your packages, venvs and conda are untouched; only the `taccuino` command is added to `~/.local/bin`.

**Does it work offline?** Recording and transcription do, once the model is downloaded (setup does it). The notes
need your harness, so they need its model: online for Claude/Codex/Gemini, offline with a local `custom` command.

**Can the notes be 100% local?** Yes, with `llm = custom` and a local model (example in
[Your harness, your model](#your-harness-your-model)). It costs the RAM that Taccuino otherwise saves you.

**Teams uses my headset, not the default device. Does it still record?** Taccuino records the **default** microphone
and the **default** output, and follows them if they change during the call (checked every few seconds). If Teams is
set to a different device, make that device the system default (or set Teams to "default").

**Does it join the call, or tell the others?** No bot joins: it records your own audio, so nobody is notified. That is
exactly why you must tell them yourself (see below).

**Mac?** Not yet, the platform layer is ready for it: [help wanted](https://github.com/PitBosch/taccuino/issues/3).

## Recording, consent and work computers

Taccuino records **everyone in the call**, automatically. This is not legal advice, but:

- in many places recording a conversation requires the consent of all participants (or some of them), and in the EU
  the GDPR applies to recordings and transcripts of identifiable people;
- **you** are responsible for telling the participants and for following the law and your **employer's policies**:
  an always-on recorder may not be allowed on your work laptop, and some corporate security tools may flag a
  background service that captures the microphone. Ask first;
- when a call must not be recorded: `taccuino skip`, `taccuino pause`, or `taccuino config auto_detect false`.

What stays where: the **audio** never leaves your PC (`<data>/meetings/`, deleted after `keep_audio_days`); the
**transcript text** (with your vocabulary and questions) goes to the model behind your harness (Anthropic, OpenAI,
Google… under your account's terms, or nowhere with a local `custom` command). Taccuino downloads models from Hugging
Face and its library and ffmpeg from GitHub, and nothing else. See [docs/reference.md](docs/reference.md#data) and
[SECURITY.md](SECURITY.md).

## Requirements

Windows 10/11 or Linux with PipeWire · x86-64 CPU with AVX2 · under 1 GB of disk (Python, model, library) · a harness logged in for the notes
(without one, transcription still works). Optional: Whisper on an Intel GPU/NPU (`taccuino setup --profile xe`,
installs OpenVINO). macOS: [help wanted](https://github.com/PitBosch/taccuino/issues/3).

## Contributing

Issues and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). OS-specific code lives in
`taccuino/platforms/` behind one interface, so a new platform is one new folder. [CLAUDE.md](CLAUDE.md) is the guide
to the code for humans and agents alike.

## License

MIT, see [LICENSE](LICENSE). Third-party software and models keep their own licenses:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
