# Changelog

## [Unreleased]

- Windows: the microphone is also detected from the active WASAPI capture sessions, so a call is recorded
  even when the microphone privacy registry does not report the app (seen with the new Teams on a managed
  Windows 11 machine: `taccuino status` showed "nobody" during a call). The probe runs on its own thread with a
  1-second timeout, so a hung audio service leaves the registry check working.
- Wake words: `taccuino wake YourName "your project"` gives a silent notification (tray balloon on Windows,
  `notify-send` on Linux) when a remote participant says one of them during a call while you are not talking. The
  notification only says "Wake": no text from the call, safe when the screen is shared.
- Update notice: once a day the console asks GitHub for the latest release (anonymous read, can be turned off with
  `check_updates`); `taccuino update` re-runs the installer at that release. `taccuino version [--check]`.
- `taccuino send-diagnostic` (also `taccuino send diagnostic`): a short, masked report (versions, hardware, last
  crash, log tail; never audio or transcripts), shown in full and sent to the developers only after you confirm;
  `--save` keeps it as a zip for a GitHub issue.
- The daemon remembers an unexpected crash and the console offers to report it; `daemon.log` on Windows is rotated.

## [0.1.0] - 2026-12-12

First public release.

- Always-on recording on Windows and Linux: starts when an app (Teams, Meet, Zoom, Slack…) opens the microphone,
  records microphone + system audio on two channels, stops when the app releases it.
- Live transcription on the CPU with Parakeet TDT 0.6B v3 (whisper.cpp with encoder weights streamed from disk:
  ~200–300 MB of RAM); Whisper large-v3-turbo on an Intel GPU/NPU (OpenVINO) as an optional extra.
- Remote voices told apart live ("Call A", "Call B"…) and named when it becomes clear.
- Notes, titles, folder choice and live corrections by a coding-agent harness run headless: Claude Code (default),
  Codex CLI, Gemini CLI, opencode or any command. Markdown notes filed into your Obsidian vault or notes folder.
- Personal vocabulary from the vault (`Vocabulary.md`) for names and jargon.
- One-line installers for Windows (per-user, no admin, portable ffmpeg; or double-click `Install-Taccuino.cmd`) and
  Linux; prebuilt native library for
  AVX2/AVX512 CPUs, no compiler needed.
