# Reference

## Speaker labels

- **Me**: the speaker with the most speech on the microphone channel. **In room N**: other voices on the microphone
  (in-person meetings).
- **Speaker N**: remote participants (system channel). Claude tries to infer the names from context ("Alex (Speaker 2)").
- During the call the live lines are **Me** (microphone) and, for the system channel, **Call A**, **Call B**, …
  (distinct voices, see below) or **Call** if the voice is not recognised or the feature is off. No full diarization.
- Meetings recorded by older versions use **Io** and **In sala N**: they are still read correctly.

### Call voices in the live transcript

With `live_speakers` (default on) every committed "Call" line gets a voice embedding (wespeaker with sherpa-onnx, CPU,
1 thread, at most the first 3 s of speech) compared with the voices heard so far: cosine similarity ≥
`speaker_threshold` → same voice, otherwise a new voice (max 8). Lines with less than 1 s of speech create no voices
(they stay "Call" if they resemble none). The state is in `live.speakers.json`, so the labels stay the same if the
worker restarts. When Haiku corrects the text (same call, no extra cost) it proposes a name for a voice only if the
text makes it clear (they introduce themselves, they are called by name): `live.names.json`. Console, captions,
notes and the final note show the name when there is one, otherwise "Call A".
You can also tell Claude in the console who a voice is ("Call A is Marco", or "from minute 12 on, Call A is Marco"):
the answer carries a `NAME|Call A|Marco[|12:30]` line that the program applies (`live.names.json`, or
`live.renames.json` for "from a point onward"); on a meeting already processed `transcript.json` and the note's
transcript are rewritten (run `taccuino summarize <dir>` to regenerate the notes' text). Needs the live transcript
(not `final_transcribe`); "Me" cannot be renamed.

- Measured cost (i5-1145G7): ~85 ms of CPU per line (≤ 3 s of speech), ~0.2 s to load the model at the first
  Call line, ~100 MB more RAM in the live worker. The model must already be downloaded (`taccuino download` or
  `taccuino setup --download --with-diarization`); if it is missing, or sherpa-onnx is missing, lines stay "Call".
- **Calibrating `speaker_threshold`** (0.55 is a starting value chosen on test audio, not on real calls with several
  people): if the same person ends up split into several voices, lower it (e.g. 0.5); if different people end up in
  the same voice, raise it (e.g. 0.6). The voices already created in a meeting stay.
- With speakers instead of headphones, lines duplicated by the echo are dropped by similarity. Headphones are better.

## During the call

For the whole call the daemon runs a **live worker** (a separate process, with the ASR model loaded only then):

- it transcribes in streaming the FLAC being written; every `live_clean_seconds` (15 min, during a pause) Haiku
  corrects the accumulated sentences in one go, with your vocabulary (the invented "Grazie." are already removed by a
  deterministic filter);
- every `live_notes_minutes` (15) Haiku adds **focused notes** (decisions, actions, numbers, dates) to the note,
  already in the subfolder it picks at the first pass by looking at the archive (it may open a few documents), and
  writes the reason in the note; `exclude_folders` excludes service folders;
- at the end of the call Haiku writes the final note **from the live transcript** (a few seconds, no GPU), with the
  final title and the section "Claude's notes during the meeting". To also get separate speakers (diarization + a
  second ASR pass): `taccuino config final_transcribe true`.

`taccuino config live_transcribe false` turns all this off. Console and captions read the worker's files.

### Wake words

`taccuino wake Anna "budget review"` sets the words (comma-separated also works; `taccuino wake` shows them,
`taccuino wake off` clears them). During the call the live worker checks every sentence committed to the live
transcript, about once a second: when a **remote participant** says one of the words you get a **silent**
notification that only says "Wake". It never shows the sentence, the speaker or the word, so it is harmless if your
screen is shared and leaves nothing from the call in the system's notification history. Your own lines ("Me") never
trigger it, and neither does a remote line said while you are talking (your line overlaps it or ended less than 3 s
before): you are already in the conversation.

- Matching ignores case, accents and punctuation; a word matches only whole (`Anna` does not match "Annalisa"); a
  phrase matches as a sequence of words.
- The same word notifies again only after `wake_cooldown_seconds` (120).
- Windows: a balloon from the tray icon (so `tray` must be on); Focus / Do not disturb can hide it. Linux:
  `notify-send` (package `libnotify-bin`), normal urgency (Do not disturb hides it), sound suppressed.
- Screen sharing is not detected (Windows and Linux offer no reliable signal for it); the notification carries no
  content, and turning on Do not disturb while presenting hides it.
- It works on the raw live transcript, so a name the ASR gets wrong is missed: put it in your vocabulary. A sentence
  is committed at the first pause or after 12 s, so the notification comes a few seconds after the word.
- Events, with the sentence and who said it, are kept in the meeting folder (`wake.jsonl`), next to the transcript;
  `<data>/wake.json` (read by the tray) holds only the time and the words.
- Changes made with `taccuino wake` during a call apply at once. Nothing happens outside a recording (the live
  worker runs only then), nor with `live_transcribe false`.

## Back-to-back calls in the same recording

If the microphone is never released between two calls, the recording is a single one. Three ways to split it:

- **Automatic** (`auto_split`, default on): at the end of the recording, if it lasts more than `split_min_minutes` (40),
  Haiku reads the transcript and, only when sure, says where each following meeting starts. Each part becomes a note
  with its own folder and title; the note states the reason for the cut. Silence is not a reliable signal
  (in the real recording used to design this, the longest pause was 25 s, inside the same call).
- **Live**: `/split [title]` in the console, or `taccuino split`: closes the meeting and opens another right away.
- **Afterwards**: `taccuino split <folder> [MM:SS]` cuts where you say (without a time, Haiku decides).
  The folders are in `meetings/`; the audio is kept for `keep_audio_days` days.

## The secretary (notes and Jira)

`n text` (or `taccuino note "text"`) does not just save the note: Haiku interprets it with the call's context and puts
it in the meeting note, section "My notes". If the note is an action it prepares a Jira task: **explicitly requested**
("n create task: …") it is created right away, **otherwise** it is proposed (`jira`, `jira ok 2` / `jira ok all`,
`jira no 1`). Jira goes through the **Atlassian connector already connected to Claude Code** (no tokens in Taccuino;
check with `claude mcp list`). Jira is **Claude Code only**: with any other `llm` harness the Jira tasks stay among
the proposals and Taccuino says so. Options: `jira_project`, `jira_issue_type`.

## Vocabularies

Two sources, used by Whisper (short prompt), by Parakeet (bonus in the decoder, see below), by Haiku's corrections
(live and final), by the secretary and by the final notes:

1. **From the Obsidian vault** (global): `taccuino vocabulary` has Haiku compile people, projects, companies, acronyms
   and jargon from the vault, found automatically (or `vault_path`; if the notes already go into a vault, that is the
   one). Locally only the *candidates* are extracted (titles, links, aliases, tags, proper nouns, acronyms): the text
   of the notes is not sent. The daemon rebuilds it every `vocab_refresh_days` (7; 0 = never).
   `taccuino vocabulary --show` shows it.
2. **Per project** (in the KB): a `Vocabulary.md` file in a folder of the archive, one entry per line
   (`Vocabolario.md`, the name used by older versions, is read too):

   ```
   - Quasar — data acquisition system (also transcribed as "Quasi")
   - Orion — project code name
   ```

   It applies to the meetings filed in that folder and below; while the folder is not chosen yet, the terms of all
   projects apply, one term per file in turn. Whisper gets only the terms (max ~450 characters, the first ones count
   most); Haiku also reads the notes, including the typical errors. **These files contain client data: they stay in
   the KB, never in the repo.**

The terms in `taccuino config vocabulary "…"` are added first.

## Pause and skip

For a call that must not be recorded.

| command | what it does |
|---|---|
| `taccuino pause [DURATION]` | no automatic recording for `30m`, `2h`, `1h30m`, `90` (minutes), `until-tomorrow` (next local midnight), `until-15:30` (next 15:30); no argument = until `taccuino resume` |
| `taccuino resume` | automatic recording on again |
| `taccuino skip` | **this call is not recorded**: the recording in progress is stopped and **deleted** (audio, live transcript, folder; nothing is processed), and the microphone is ignored until the app releases it, so the same call does not restart |

Choices, on purpose:

- `pause` **stops and keeps** a recording in progress (it is processed as usual): deleting data is never a side effect of a
  command that sounds like "wait". Deleting is explicit and only `skip` does it.
- The pause deadline is saved in `<data>/pause.json`: restarting the daemon or the PC keeps it. An expired file is ignored.
- A call that was already going on when the pause ends (or when you `resume`) is **not** picked up: it is treated as
  skipped until the microphone is released. Use `taccuino start` to record it anyway. The next call is recorded normally.
- A manual `taccuino start` is never blocked by a pause.
- `taccuino status` and the console status bar show `⏸ paused until 15:30` or `○ skipping this call`. `state.json` has
  `paused`, `pause_until` and `skipping`.

### Tray icon

The daemon starts `taccuino tray` (its own small process, so a bug there cannot touch the recording) when the `tray`
setting is true (the default; `taccuino config tray false` turns it off). A coloured dot: green listening, red
recording, amber paused or skipping, grey daemon not running. Menu (click): Pause 1 hour, Skip this call, Resume, Open
notes folder, Quit Taccuino. The tray only reads `state.json` and writes the same control file as the CLI. It exits
when the daemon is gone.

- **Windows**: plain `ctypes` (Shell_NotifyIcon), no pystray/Pillow: no extra dependency.
- **Linux**: a StatusNotifierItem on the session D-Bus (through `jeepney`, pure Python, no GTK). KDE, XFCE, LXQt and
  Cinnamon show it; GNOME needs the AppIndicator extension (on by default on Ubuntu). Without a desktop session bus
  the daemon does not start it. A `config.json` saved before this version may hold `"tray": false` (the old Linux
  default): `taccuino config tray true` turns it on.

## Console

`taccuino` opens a Claude Code-style interface on the meeting in progress (or the last one).

| command | what it does |
|---|---|
| `r [min]` · `/recap` | recap of the last N minutes (default 5) |
| `t [min]` · `/transcript` | transcript of the last N minutes |
| `n text` · `/note` | note for the secretary, with timestamp |
| `/jira [ok N\|no N]` | the secretary's Jira proposals |
| `/start [title]` · `/stop` | manual recording |
| `/pause [30m\|2h\|until-tomorrow]` · `/resume` · `/skip` | see [Pause and skip](#pause-and-skip) |
| `/split [title]` | back-to-back calls: closes this meeting and opens another |
| `/live` · `/status` · `/help` · `/quit` | |
| any sentence | question to Claude Haiku about the meeting |

`/` shows the menu (Tab completes, ↑↓ chooses); Esc cancels an incoming answer; Ctrl-D quits. Without a terminal or with
`taccuino console --plain` the simple console starts. From scripts too: `taccuino recap 5`, `taccuino ask "…"`.
The Italian names of older versions (`/riassumi`, `/nota`, `/esci`, `taccuino riassumi`, …) still work.

## Commands

```
taccuino doctor                    checks the requirements (read-only)
taccuino setup [--yes] [--model parakeet-q4|turbo-q8-cpu|turbo-int8|turbo-int4|small-int8|small-int4|base-int8]
               [--profile parakeet|whisper-cpu|xe|npu|cpu]
               [--language it|en|…|auto] [--output-dir DIR] [--download] [--with-diarization] [--service]
taccuino status | start [title] | stop | pause [DURATION] | resume | skip | split [DIR [MM:SS]] | note "text" | list
taccuino wake [WORDS…|off]         silent notification when someone in the call says one of WORDS
taccuino recap [MIN] | ask "question" | captions | vocabulary [--show]
taccuino process FILE|DIR          processes an audio/video file or a meeting folder
taccuino summarize DIR             regenerates only Claude's notes
taccuino export MEETING --srt|--vtt  exports committed live subtitles
taccuino download                  downloads the models and, if missing, the native library (prebuilt)
taccuino parakeet-build [--portable avx2|avx512]   builds the native library from source (git, cmake, a C++ compiler)
taccuino install-service | uninstall-service | quit
taccuino config [KEY [VALUE]]      shows or changes the settings
taccuino version [--check] | update [--yes] [--ref TAG]
taccuino send-diagnostic ["note"] [--yes|--save]   (also: taccuino send diagnostic)
```

Use a meeting folder path or its ID with `taccuino export`. The subtitle file is written next to the meeting's
Markdown note, or as `transcript.srt`/`transcript.vtt` in the meeting folder if no note is available.
Export uses the saved `live.jsonl` without transcribing audio, and will not overwrite an existing subtitle file.
Cues carry Haiku's corrections and the voice names, as in the console. With `final_transcribe` on, the note comes
from the re-transcription, so the subtitles (from the live transcript) may differ from it.

## Settings

`taccuino config` shows them all, `taccuino config KEY VALUE` changes them (the daemon reloads them).

| key | default | notes |
|---|---|---|
| `profile` | `parakeet` | `parakeet` (CPU, ~200–300 MB of RAM; what setup picks), `xe` (Whisper on the Intel GPU, ~1–2 GB), `whisper-cpu` (Whisper turbo on whisper.cpp, CPU, slow), `npu`, `cpu` (Whisper small on OpenVINO, CPU) |
| `asr_model` | — | replaces the profile's model (OpenVINO repo on Hugging Face) |
| `language` | `it` (setup proposes the system's) | Whisper: `en`, or `auto` (not recommended: Whisper hallucinates in English on silence). Parakeet: the language plus English are allowed (`it` → `it,en`); `auto` = no restriction |
| `live_transcribe` | true | false = no live transcript during the call (see `whisper-cpu`) |
| `output_dir` | `Documents/Taccuino` | where the notes go (an Obsidian vault is fine) |
| `exclude_folders` | `[]` | subfolders where the LLM never files anything |
| `vocabulary`, `vault_path`, `vocab_refresh_days` | — / auto / 7 | see Vocabularies |
| `llm` | `claude` | harness that writes notes, titles, folders and corrections: `claude`, `codex`, `gemini`, `opencode`, `custom` (see [Harness](#harness)) |
| `llm_command` | `[]` | with `llm = custom`: the command as a JSON list; the prompt goes on stdin, the answer is read from stdout |
| `llm_model` | — | overrides the model (default: Haiku for Claude, `flash` for Gemini, the harness's own configured model otherwise) |
| `llm_bin` | — | path of the `codex`/`gemini`/`opencode` executable (default: found on PATH) |
| `claude_bin` | found on PATH | path of the `claude` executable |
| `llm_extra_prompt` | — | extra instructions for the notes (`claude_extra_prompt`, its older name, is still read) |
| `auto_detect` / `tray` | true / true | automatic recording; tray icon on Windows and Linux desktops (see [Tray icon](#tray-icon)) |
| `ignore_apps` | ffmpeg, obs… | apps that open the microphone without being meetings |
| `start_delay` / `stop_delay` | 5 s / 20 s | detection hysteresis |
| `min_meeting_seconds` | 60 | below this duration the recording is discarded |
| `auto_split` / `split_min_minutes` | true / 40 | automatic split of back-to-back calls |
| `final_transcribe` | false | true = at the end of the call transcribes everything again with diarization (slower) |
| `num_speakers` / `cluster_threshold` | -1 / 0.6 | only with `final_transcribe` |
| `live_clean_seconds` / `live_notes_minutes` | 900 / 15 | correction and notes during the call (0 = only at the end / never) |
| `live_speakers` / `speaker_threshold` | true / 0.55 | distinct "Call A/B…" voices in the live transcript; similarity threshold (higher = more voices) |
| `wake_words` / `wake_cooldown_seconds` | `[]` / 120 | see [Wake words](#wake-words); set them with `taccuino wake` |
| `keep_audio_days` | 14 | 0 = deletes the audio right after processing |
| `check_updates` | true | once a day the console asks GitHub for the latest release (see [Updates and diagnostics](#updates-and-diagnostics)) |
| `diagnostics_dsn` | — | where `send-diagnostic` sends the report (default: the project's Sentry, `PROJECT_DSN` in `diagnostics.py`; while that is empty the report is only saved as a zip); `off` = only save the zip |

## Updates and diagnostics

**Updates.** When the console (or `taccuino status`) opens, Taccuino reads `<data>/update_check.json`; if it is older
than a day it asks the GitHub releases API for the newest `vX.Y.Z` release in the background. This is an anonymous
read: no identifier, no usage data, nothing about the machine is sent. If a newer release exists, the console shows a
one-line notice. `taccuino update` stops the daemon and runs the installer again at that tag: settings, models,
meetings and notes stay, OpenVINO is kept if it was installed, and an install without the start-at-login service
stays without it. On Windows the installer opens in a new window (the running program cannot replace itself): it
waits until every Taccuino window (console, captions) is closed, then writes the result to `<data>/update.log`.
Turn the check off with `taccuino config check_updates false` or
`TACCUINO_NO_UPDATE_CHECK=1`.

**Logs.** On Windows the daemon writes `<data>/daemon.log` (rotated at 5 MB, one previous file kept); on Linux use
`journalctl --user -u taccuino`. If the daemon stops on an unexpected error, its traceback is kept in
`<data>/last_crash.json` and the console suggests sending a report.

**`taccuino send-diagnostic`.** Prints a short report: Taccuino/Python/OS versions, RAM and CPU level, profile and
model, harness name, the last crash and the last 200 lines of the daemon log. Home folder, user name, notes and vault
paths and what follows them (project folders, note titles), the computer's name, e-mail addresses and quoted text
(such as meeting titles) are masked; audio, transcripts and notes are never
included. Nothing is sent until you answer `y`; then the report goes to the project's Sentry and you get a report id.
With `--save` (or `diagnostics_dsn = off`, or if sending fails) it is saved as a zip in `<data>/diagnostics/` to attach
to a [GitHub issue](https://github.com/PitBosch/taccuino/issues/new). Nothing is ever sent automatically.

## Harness

Notes, titles, folder choice and live corrections are written by a coding-agent CLI run headless (`taccuino setup`
installs nothing: it picks Claude Code if it is on PATH, else the first of codex, gemini, opencode; override with
`taccuino setup --llm NAME` or `taccuino config llm NAME`; `taccuino doctor` shows the harness and its version). Without
any harness transcription still works, there are no notes. The prompt always goes on stdin. Presets run read-only
(no shell, no file writes, no web):

| `llm` | command | default model |
|---|---|---|
| `claude` | `claude -p --output-format text --no-session-persistence --disallowedTools Bash Edit Write WebFetch WebSearch NotebookEdit --model haiku` | Haiku |
| `codex` | `codex exec --sandbox read-only --skip-git-repo-check --ephemeral -c web_search="disabled" [--model M] -` | the one configured in Codex |
| `gemini` | `gemini --approval-mode plan --output-format text --model flash -p "<short instruction>"` | `flash` |
| `opencode` | `opencode run --agent plan --format default [--model provider/model]`, env `OPENCODE_PERMISSION={"edit":"deny","bash":"deny","webfetch":"deny"}` | the one configured in opencode |

Claude Code is used and verified end to end. The other presets were checked against the real CLIs (Codex 0.177.3,
Gemini CLI 0.73.0, opencode 1.19.6: `--help`, config validation) but not run with a logged-in account: if a preset
does not fit your version, use `llm = custom`.

Folder choice: with Claude Code the model may read (Read/Glob/Grep only) inside the notes archive to see what each
folder holds. The other harnesses cannot be confined to one folder, so they get no file access: Taccuino puts the list
of folders in the prompt instead. Jira needs Claude Code's MCP connectors and is Claude only.

Custom example (any program that reads the prompt on stdin and prints the answer):

```
taccuino config llm custom
taccuino config llm_command '["/usr/local/bin/my-llm", "--quiet", "--model", "small"]'
```

## Models

### Parakeet (profile `parakeet`)

Parakeet TDT 0.6B v3 (NVIDIA, 25 European languages, language detected automatically) on whisper.cpp on the **CPU**,
with our own patch (`native/`): the large encoder matrices do not stay in RAM but are read from the file layer by
layer, while the previous layer is being computed (2 slots of ~14 MB).

The model has no language input and no prompt: it guesses the language of every sentence, and in Italian speech it
sometimes writes Portuguese or Swedish words ("Não creio"). Two changes in the decoder of our patch (not in upstream
whisper.cpp) compensate for it, both applied to the logits of every frame:

- **Languages**: the tokens that need letters of other languages (ã, õ, å, ö, ñ, ç…) are excluded; only the meeting's
  `language` and English are allowed. English words without accents are *not* excluded, so English-looking mistakes
  remain (Haiku's correction handles them). Supported: `it`, `en`; other languages: no restriction.
- **Vocabulary**: the terms (project ones first, then the vault's, as for Whisper) are tokenised and their tokens get
  a bonus (`HOTWORD_BOOST` = 1.5 logits, double for the continuation of a term being matched). Measured on one call
  of 20 min (38 segments checked by eye, no reference transcript): at 1.5 "salts org" became "sales org", "selva
  organization" became "sales organization", "sall" became "SAL"; no clear regression, only a few noise or English-garble segments turned into other garble.
  At 3.0 the decoder
  invented words from the vocabulary ("Dynami", "COM."). A term is only reached if the model already hears something
  close: "UPN" written as "UP" was not recovered.

After changing the patch bump `LIB_VERSION` and run `taccuino parakeet-build` (an older library is refused, with that hint).

```
taccuino config profile parakeet      # the default
taccuino download                     # ggml q4_0 model (~340 MB on disk) and the prebuilt library for this CPU
```

The prebuilt library comes from the release `native-<source_id>` (a hash of the pinned commit and the patch, so a
checkout only takes a library built from its own sources), in an AVX2 and an AVX512 build per OS, with a SHA-256
check. `.github/workflows/native.yml` publishes it when `native/` changes. To build it yourself (`taccuino
parakeet-build`): Linux `sudo apt install git cmake g++`; Windows Git, CMake and Visual Studio Build Tools (C++). Measured on i5-1145G7, 120 Italian FLEURS sentences and 60 live clips of 1–12 s:

| | WER | mean live latency | RAM (whole process) |
|---|---|---|---|
| Whisper turbo int8, GPU (`xe`) | 2.63% | 2.25 s | ~1.6 GB (process + GPU buffers) |
| **Parakeet q4 streaming, CPU** | 3.72% | 0.51 s | ~190 MB typical, 305 MB peak live (all processes, PSS); peak ~370 MB on the final note |

Long audio: 5 min in 21 s (turns longer than 30 s are cut at the quietest point).

On real calls (Teams, Windows, December 2026; 31 min of Italian clips against an offline reference transcript)
Parakeet and `xe` are close on clean recordings (median WER 11.9% vs 10.6%) and in a blind comparison (Parakeet preferred 5 times, Whisper 4, 3 ties). Parakeet's live latency is lower (1.6 s vs 2.3 s) and it
does not use the GPU, which Teams uses. An earlier verdict that Parakeet was much worse came from a Windows capture
bug that punched ~50 ms holes into the call channel (fixed): on those choppy recordings Parakeet's WER doubled while
Whisper's barely moved.

### Whisper on the CPU with weights from disk (profile `whisper-cpu`)

Whisper large-v3-turbo q8_0 on whisper.cpp, with the same patch as Parakeet: the large matrices of the 32 encoder
layers stay on the SSD and are read layer by layer while the previous layer is computed (2 slots of ~21 MB). The
reads are hidden by the computation (≈1 s of I/O per call, the encoder waited ≤ 30 ms). No vocabulary prompt (with
the prompt Whisper skipped the first sentence of a real clip): Haiku uses the vocabulary when it reviews the text.

```
taccuino setup --profile whisper-cpu --download   # builds the library if needed, downloads ggml-large-v3-turbo-q8_0 (~870 MB)
```

Measured on i5-1145G7 (4 cores, 4 threads), one live clip:

| | weights in RAM | peak RSS | encoder per call |
|---|---|---|---|
| q8_0, everything in RAM (stock whisper.cpp) | 874 MB | 1.11 GB | 17–50 s |
| **q8_0 with streaming (`whisper-cpu`)** | 205 MB + 2×21 MB | 0.46–0.50 GB | 17–60 s |

The low figure is with a cold CPU, the high one after a few minutes of work (laptop throttling). Every call encodes
a full 30 s window, even for a 2 s sentence: on this laptop the live transcript falls behind, so with this profile
turn it off and transcribe at the end (`live_transcribe false`, `final_transcribe true`; about 1.5–2× the meeting
length on this CPU). Use it where Whisper's accuracy matters more than speed, or on a faster desktop CPU; it has not
been measured on other CPUs. WER on Italian FLEURS for Whisper turbo: 2.6–2.9% (Parakeet 3.7%).

### Whisper (profiles `xe`, `npu`, `cpu`)

Models that run with `openvino_genai` 2026.4 (repos `OpenVINO/…` on Hugging Face; `taccuino setup --model` picks one):

| model | notes |
|---|---|
| **whisper-large-v3-turbo-int8** | best Whisper on an iGPU; ~830 MB on disk, ~1–2 GB of RAM when loaded (measured) |
| whisper-large-v3-turbo-int4 | lighter: **to be verified** (RAM and quality not measured) |
| whisper-small-int8 / int4, base-int8 | for machines with little RAM: lower quality, not measured here |
| distil-whisper large-v3 | **English only**: excluded |

On Iris Xe (2-minute Italian clip, `scripts/bench_asr.py`): Whisper turbo int8 RTF 0.13; WER on 120 Italian FLEURS
sentences 2.91%. With `--profile xe|cpu` and no `--model`, `taccuino setup` picks the model from the RAM: GPU + ≥ 12 GB
→ `turbo-int8`; 8–12 GB → `turbo-int4`; less → `small-int8`; no GPU → `cpu` + `small-int8` (heuristic thresholds).

**NPU**: `taccuino config profile npu` runs Whisper on the NPU (needs OpenVINO ≥ 2026.4 and the Intel NPU driver).
On a Core Ultra 7 155H we saw `DEVICE_LOST` in long calls: it is not a recommended profile and it is never picked
automatically.

### Diarization

sherpa-onnx (~35 MB, offline, CPU). Needed with `final_transcribe true` (only the embedding model is needed for the
call voices in the live transcript); downloaded with `taccuino download` or `taccuino setup --download --with-diarization`.

## Measured performance (i5-1145G7, Iris Xe 80 EU, 16 GB)

| step | device | speed |
|---|---|---|
| Parakeet q4 streaming | CPU | 5 min of audio in 21 s; ~0.5 s per live sentence |
| Whisper large-v3-turbo int8 | Iris Xe GPU | RTF ~0.2–0.28 (2 min of audio in 24–33 s) |
| Diarization sherpa-onnx | CPU, 4 threads | RTF ~0.075 |
| Notes with Claude Haiku | cloud | ~15 s |

## Data

- `<data>/meetings/<date>/`: `audio.flac` (L=mic, R=system), `live.jsonl` (live lines), `live.clean.json` (corrections),
  `live.speakers.json` (call voices), `live.names.json` (voice names),
  `transcript.json`, `notes.txt`, `meta.json` (title, folder and reason, apps, split).
  `<data>` = `%LOCALAPPDATA%\taccuino` on Windows, `~/.local/share/taccuino` on Linux (or `TACCUINO_HOME`).
- `<output_dir>/…/*.md`: final notes.
- Only the transcript text goes to the cloud, sent to the provider of your harness (Anthropic with Claude Code, the default). The audio stays on the PC.
- Recording other people may need their consent (and the GDPR applies in the EU): see
  [Recording and consent](../README.md#recording-and-consent).
