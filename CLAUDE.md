# Taccuino — guide for whoever changes the code

Always-on meeting recorder (Windows and Linux): daemon + live worker + console/TUI + pipeline. Transcribes with
Parakeet (whisper.cpp on the CPU, `native/`, the default: ~200–300 MB of RAM, as good as Whisper on real calls) or
Whisper (OpenVINO GenAI, Intel GPU/NPU/CPU, the alternative); notes,
titles, folder choice and corrections are done by a coding-agent harness run headless (default Claude Code, Haiku, `claude -p`; also codex, gemini, opencode or a custom command: `llm.py`). For installation see `claude_install.md`;
for usage `README.md` and `docs/`.

## Golden rule: OS-dependent code lives only in `taccuino/platforms/`

- `platforms/linux/` and `platforms/windows/` expose **the same interface** (listed in `platforms/__init__.py`):
  audio capture (`Recorder`), `mic_users`, service, `try_lock`, paths, RAM, native library name and build hint.
- The rest of the package imports only from `taccuino.platforms` (or the `compat.py`/`detect.py` facades). No
  `sys.platform`, `msvcrt`, `fcntl`, `pw-dump`, `schtasks` outside of it. `tests/test_platforms.py` checks that the two
  folders have the same interface.
- Imports of `config` inside `platforms/*` go **inside the functions** (config imports platforms: cycle).
- New operating system = new folder with the same interface.

## Map

| module | what it does |
|---|---|
| `daemon.py` | main loop: detects the mic, starts/stops recording, processing queue, commands (`control`) |
| `live.py`, `live_worker.py` | streaming transcription (`LiveTranscript`), Haiku corrections (`Cleaner`, voice names too), live notes (`LiveNotes`) |
| `speakers.py` | "Call A/B…" voices in the live transcript: lightweight wespeaker embedding + online clustering (`live.speakers.json`) |
| `pipeline.py` | `process_meeting`: final note; `resummarize` |
| `llm.py` | `run_llm`: harness presets (claude, codex, gemini, opencode, custom), detection |
| `summarize.py` | note prompt, `choose_folder`, `existing_folders` |
| `split.py` | splitting recordings that hold several meetings (Haiku, manual, live) |
| `engines.py` | `make_asr` → `ASR` (OpenVINO, retry on lost device), `ParakeetASR` or `WhisperCppASR` (whisper.cpp); `Diarizer` |
| `native.py`, `native/` | `install()`: prebuilt library from the release `native-<source_id>` (`.github/workflows/native.yml`), else `taccuino parakeet-build`: whisper.cpp at the pinned commit + `whisper.cpp-taccuino.patch` (weight streaming for Parakeet and Whisper in `src/tq-weight-stream.h`, `taccuino-asr` library with `tq_version`; bump `LIB_VERSION` with it; Parakeet language restriction and vocabulary bonus in the decoder) |
| `vocab.py` | vocabulary from the vault + per-project `Vocabulary.md` (`prompt_text`) |
| `setup_wizard.py` | `taccuino doctor` and `taccuino setup` |
| `config.py` | `Settings`, profiles and model catalogue (`ASR_PROFILES`, `ASR_MODELS`) |
| `console.py`, `tui.py`, `captions.py` | simple console, TUI (prompt_toolkit), captions |
| `secretary.py`, `jira.py` | interpreted notes and Jira tasks |

User data (not in the repo): `<data>/config.json`, `state.json`, `meetings/<date>/…` (see `docs/reference.md`).

## Development

```bash
python -m unittest discover -s tests          # no dependencies beyond the project's venv; must stay green
python -m taccuino.cli doctor                 # diagnosis of the machine
```

- On the development machine the daemon may be running: **do not touch `<data>/state.json` or `config.json` in
  tests**; use `TACCUINO_HOME=<temporary folder>` (fake data and config) or `mock.patch` of the paths as in the tests.
- Windows: start Python with `PYTHONUTF8=1`. In heredocs/shell avoid `\n` inside Python strings passed on the command
  line (they break): write a file.
- Browser tests: only at the end of a session and only if needed.
- The whisper.cpp patch is developed in a whisper.cpp checkout at the commit in `native/whisper.cpp.commit` and exported
  with `git diff --binary` (including `examples/taccuino-asr/`, added with `git add -N`).

## Conventions

- **Language**: code, comments, logs, user-facing text, prompts, docs and commit messages in English. Haiku writes the
  notes and corrections in the language of the meeting (usually Italian). Keep accepting the Italian names of older
  versions (commands, "Io" label, `Vocabolario.md`, Haiku keywords such as `TITOLO`/`CARTELLA`, saved Jira proposals):
  `tests/test_compat.py`. Files always in UTF-8.
- **Privacy**: no client data, person names or personal paths in the repo, tests or examples. The `Vocabulary.md`
  files live in the user's KB, **never** in the repo. Only text goes to the cloud, through the configured harness.
- **No sounds**: Taccuino only records, it never plays audio.
- **One ASR model in RAM**. On a device error (`DEVICE_LOST`) Whisper reloads on the same device and retries (max 2);
  **no automatic fallback to another device** (deliberate choice). Parakeet is the default profile; the NPU is never
  picked automatically.
- Bug fixes start from a real case with a test that reproduces it (see `tests/`).
- Do not claim "it works" without having run it; tell facts, hypotheses and unverified things apart in messages and docs.

## Pitfalls already met

- Windows: `os.kill(pid, 0)` **terminates** the process, never use it to check whether it is alive. `os.replace` can
  fail if another process has the file open. `schtasks /SC ONLOGON` needs administrator rights (fallback
  `Register-ScheduledTask`).
- `state.json` is rewritten by the daemon: always read it tolerantly (`cli._state`).
- WASAPI loopback sends nothing when nothing is playing: the capture fills in silence to stay aligned.
- `find_vault`: a folder like `Desktop` can have a `.obsidian` with a `.venv` inside: the innermost vault is taken and
  `.venv`/`site-packages` are ignored (regression test in `tests/test_vocab.py`).
- Between back-to-back calls there is often **no silence**: do not use pauses to separate meetings (see `split.py`).
- Whisper with `initial_prompt` can repeat the prompt on silence: `ASR._transcribe` drops those cases.
- Parakeet streaming: the streamed slots must use the loader's buffer type (CPU_REPACK) and be filled with
  `ggml_backend_tensor_set`, otherwise the AVX512 repack is lost and the encoder is 2× slower.

## Git

- Work on a branch; **do not publish to `master`** unless the user asks. Small commits, with a message that says why.
  Do not commit `config.json`, project vocabularies, audio, or files with credentials.
- Commit messages and PRs end with the attribution lines required by the environment.
