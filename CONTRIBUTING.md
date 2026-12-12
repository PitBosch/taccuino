# Contributing to Taccuino

Thanks for helping! Taccuino is small on purpose: it must keep running on weak corporate laptops with little free
RAM, no admin rights and no GPU. Keep that in mind before adding a dependency or a background thread.

## Setup

```bash
git clone https://github.com/PitBosch/taccuino && cd taccuino
python -m venv .venv && .venv/bin/pip install -e ".[whisper]"   # Windows: .venv\Scripts\pip
.venv/bin/python -m unittest discover -s tests                   # must stay green (CI runs it on Linux and Windows)
```

Run your experiments with `TACCUINO_HOME=/some/temp/folder` so they never touch your real data, config or a running
daemon.

## Rules of the codebase

[CLAUDE.md](CLAUDE.md) is the guide for anyone, human or agent, who changes the code. In short:

- **OS-specific code lives only in `taccuino/platforms/`**: `linux/` and `windows/` expose the same interface, checked
  by `tests/test_platforms.py`. A new OS (macOS: see the open issue) is a new folder with that interface.
- **Privacy**: no meeting content, personal names or real paths in code, tests, examples or issues.
- **No sounds**: Taccuino only records, it never plays audio.
- **One ASR model in RAM** at a time.
- Bug fixes come with a test that reproduces the bug.
- Code, comments, docs and commit messages in English.

## Pull requests

Small and focused, with what you ran to test it (and on which OS). If you change the whisper.cpp patch in `native/`,
bump `LIB_VERSION` in `taccuino/native.py`: the release workflow rebuilds the prebuilt library automatically when it
is merged.
