# Taccuino on Linux

> **Status**: the Linux code is the one of Taccuino's first version (developed and used on Linux with Intel Iris Xe),
> moved to `taccuino/platforms/linux/` without changing its behaviour. The automated tests cover the interface and
> microphone detection, not audio capture or systemd. Parakeet (build, streaming, daemon, live transcript) has been
> run on Linux; real calls with Parakeet were tested on Windows. If something does not work, report it.

## How it works here

- **Audio**: ffmpeg reads two PipeWire/PulseAudio sources (microphone and output monitor) and writes a 16 kHz stereo
  FLAC: L = microphone, R = system audio.
- **Meeting detection**: PipeWire (`pw-dump`): audio input streams that are neither the monitor nor Taccuino itself.
- **Service**: systemd user unit (`~/.config/systemd/user/taccuino.service`).
- **Data**: `~/.local/share/taccuino` (models, meetings, `config.json`). Notes in `~/Documents/Taccuino`.

Code: `taccuino/platforms/linux/`.

## Installation

```bash
curl -LsSf https://raw.githubusercontent.com/PitBosch/taccuino/master/install.sh | sh
```

Per user: no sudo, git or compiler. It installs [uv](https://docs.astral.sh/uv/) if missing, then Taccuino with
`uv tool install` from a GitHub source archive with its own Python 3.12, and runs
`taccuino setup --yes --download --service` (Parakeet library and model, systemd user service).
`ffmpeg` is the one thing it cannot install without sudo: if it is missing the script prints the command for your
distribution (`sudo apt install ffmpeg`, `sudo dnf install ffmpeg-free`, `sudo pacman -S ffmpeg`) and stops; run it and
run the installer again. It also warns if PipeWire tools (`pw-dump`, `pactl`) are missing. Running it again upgrades.

Options, as flags (`... | sh -s -- --no-service`) or environment variables: `--ref REF` / `TACCUINO_REF` (branch, tag,
commit), `--no-service` / `TACCUINO_NO_SERVICE=1`, `--no-download` / `TACCUINO_NO_DOWNLOAD=1`, `--whisper` /
`TACCUINO_WHISPER=1` (adds OpenVINO, several hundred MB, only for Whisper on an Intel GPU/NPU). To remove it (data and
notes are kept): `curl -LsSf https://raw.githubusercontent.com/PitBosch/taccuino/master/install.sh | sh -s -- --uninstall`.

Check with `taccuino doctor`; log: `journalctl --user -u taccuino -f`.

### Manual / developer install

```bash
sudo apt install git ffmpeg python3-venv        # (cmake and g++ only to build the Parakeet library yourself)
git clone https://github.com/PitBosch/taccuino && cd taccuino
python3 -m venv .venv && .venv/bin/pip install -e .      # add ".[whisper]" for Whisper (OpenVINO)
.venv/bin/taccuino doctor                       # what is missing
.venv/bin/taccuino setup --download --service   # Parakeet: downloads library and model, systemd service
```

Requirements: see [Requirements](../../README.md#requirements) (in short: PipeWire with pipewire-pulse, ffmpeg, a
logged-in Claude Code, a CPU with AVX2). For Whisper on the GPU instead (`setup --profile xe`): the Intel GPU drivers
(if `taccuino devices` does not see it: `sudo usermod -aG render $USER` and log in again). For the NPU:
[intel/linux-npu-driver](https://github.com/intel/linux-npu-driver) and OpenVINO ≥ 2026.4.

## Try it

1. `taccuino start "test"`, speak for 1-2 minutes, `taccuino stop` → after a few minutes the note is in `~/Documents/Taccuino`.
2. Open a call: within ~5 s `taccuino status` must say "● recording".
3. To stop: `taccuino quit`. To remove the service: `taccuino uninstall-service`.

## Limits and things to know

- **RAM**: Parakeet ~200–300 MB in the live worker (measured on this platform); Whisper turbo int8 ~1–2 GB.
- **NPU**: on the Core Ultra 7 155H (Windows) the NPU gave `DEVICE_LOST` in long calls; not measured on Linux.
- With speakers the microphone also picks up the call: the duplicated lines are dropped by similarity.
  Headphones are better.
