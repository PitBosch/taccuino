# Taccuino Whisper low-RAM arena

Goal: the Whisper configuration with the lowest peak RAM (target <= 500 MB, counting GPU buffers) with Italian
quality close to whisper-large-v3-turbo. OpenVINO runtime, language forced to "it", no fine-tuning by us.

```
ARENA=~/.cache/taccuino-bench/arena
$ARENA/.venv/              shared venv (pinned, see bench/ENV.md) - do not pip install into it
$ARENA/bench/              harness (run.py, normalize.py, ...), audio/, refs/  (PRIVATE data)
$ARENA/candidates/<name>/  deliveries (see CHALLENGERS.md)
$ARENA/results/            measurements (PRIVATE: contain transcripts)
$ARENA/LEADERBOARD.md      official results (referee only)
$ARENA/heavy.lock          the lock below
$ARENA/data/               the 39 source meetings (PRIVATE)
```

## THE LOCK RULE (mandatory for everyone)

Every heavy job - model download+export, quantization, NNCF calibration, any measurement, anything that uses the
GPU or more than 1 GB of RAM - runs under the lock:

```bash
flock $ARENA/heavy.lock <command>
```

Plain downloads (network only) do not need it. Never hold the lock while idle. `bench/run.py` takes the lock
itself (non-blocking: it refuses to start if someone else holds it; `--wait` waits) - do NOT wrap run.py in flock,
and an inference script must never take the lock itself.

## Privacy

The audio is real work meetings. Audio, references, transcripts and anything quoting them stay inside $ARENA.
Never commit them, paste them into issues/PRs, or send them to any service. Only code and aggregate numbers leave.

## Other rules

- Official measurements are made only by the referee, one at a time, on an idle machine.
- The Taccuino daemon runs here: never stop it; do not measure while it records or processes
  (`~/taccuino/.venv/bin/taccuino status`). run.py checks this.
- Never play audio. Never `pkill -f` with a pattern that can match someone else's command.
- Ask before downloading more than 10 GB in total.
