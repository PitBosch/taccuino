# For challengers

Read `README.md` (lock rule, privacy) first. ARENA=~/.cache/taccuino-bench/arena.

## What wins

Lowest **peak total memory = peak over time of (RSS of your process tree + GPU memory)**, with Italian WER/CER
close to the benchmark. Target: <= 500 MB.

**The benchmark is whisper-large-v3-turbo as Taccuino runs it today** (profile `xe`:
OpenVINO/whisper-large-v3-turbo-int8-ov, GPU, greedy, language it; row `baseline-xe-turbo-int8`). The test
references (`bench/refs/<id>.txt`) are its output (except 1 segment where turbo looped: transcript.json text
there), plus hand corrections by the user where it was wrong. So WER
here = distance from turbo (the baseline scores near 0 by construction, more as corrections land); "WER vs silver"
(against the Haiku-corrected live transcript) is shown as a second, informative number.

**GPU memory counts.** On this Iris Xe iGPU, OpenVINO GPU buffers live in system RAM but are NOT counted in the
process RSS: the stock pipeline (turbo int8 on GPU) shows ~500-650 MB RSS but ~1.0-1.2 GB of GPU buffers. run.py
samples them every 50 ms from `/proc/<pid>/fdinfo` of the DRM file descriptors (`drm-resident-system0`, i915) and
adds them to RSS. Pure RSS, GPU memory and the compile/load peak (RSS during model load/compile, which can be far
above the steady state) are reported as separate columns, but the ranking uses the total.

**Gate (phase 2, confirmed by the user): plain WER <= 7.7% on test (turbo int8 on CPU 6.68% + 1 point) and
RTF < 1. Rank: lowest peak total among candidates passing the gate; within 30 MB the better WER wins.**
The leaderboard also shows "WER excl. catastrophic" (segments with > 100 errors dropped), informative only.
Background: WER vs turbo has a noise floor. Measured floor: the SAME turbo int8 model on CPU instead of GPU scores 6.7% WER / 6.0% CER against the
GPU references (errors spread thin over many segments), so any numeric change costs a few percent without a
real quality loss; compare with the `baseline-xe-turbo-int8-cpu` row, and look at "WER vs silver" too
(GPU 25.1%, CPU 22.3%; the GPU figure includes one 216-word repetition loop). Report your own estimate on
calib/ in log.md.

## Inference interface

`candidates/<name>/candidate.json`:

```json
{"name": "a-int4-gs64", "author": "A",
 "notes": "one line shown in the leaderboard",
 "python": "/abs/path/python",                 // optional, default $ARENA/.venv/bin/python
 "cmd": ["infer.py", "--device", "GPU"],       // run with cwd = the candidate dir
 "model_paths": ["model", "ov_cache"],         // every file you read at load time (evicted for the cold run)
 "cache_paths": ["ov_cache"],                  // regenerable compile caches: DELETED before the first-start run
 "mode": "live",                               // live (model resident, segment by segment) or batch (phased)
 "variants": {"cpu": {"cmd": ["infer.py", "--device", "CPU"], "notes": "..."}}}
```

run.py appends `--audio-list LIST --out OUT.jsonl` to `cmd`. Your script must:

1. load the model, then print `PHASE ready` on stderr (mandatory: load time = launch -> ready);
2. for each path in LIST (16 kHz mono WAV, 2-25 s, one Whisper window), in order: optionally print
   `PHASE encoder` before the encoder and `PHASE decoder` when decoding starts, then append
   `{"id": "<file stem>", "text": "<transcript>"}` as one JSON line to OUT.jsonl (flush), optionally `PHASE idle`;
3. force language Italian (`<|it|>`), task transcribe; no prompt, no reference text, no access to refs/;
4. exit 0. One process, or children if you want - the whole tree is measured.

Optional: `GPUMEM <MiB>` lines on stderr (e.g. the sum of `GPU_MEMORY_STATISTICS` of your ov.Core) are logged as
a cross-check; they do not replace the harness measurement. All stderr/stdout lines are logged with timestamps.
Reference implementation: `bench/whisper_ov_infer.py` (WhisperPipeline; the streamer's first callback gives the
decoder marker).

## Local orientation runs

```bash
$ARENA/.venv/bin/python $ARENA/bench/run.py $ARENA/candidates/<name> --set calib --limit 20
$ARENA/.venv/bin/python $ARENA/bench/run.py $ARENA/candidates/<name> --variant cpu --set calib
```

Use `--set calib` for your own tuning: **calib/ is the only audio you may use for calibration, tuning and
choices** (`bench/audio/calib/`, list `bench/audio/calib.list`, ~20 min, 6 sessions). Do not use test/ for any
decision. With `--set calib`, WER/CER are computed against `bench/refs/calib/` (the turbo int8 xe output,
not hand-reviewed): i.e. distance from turbo, exactly what the official metric measures. run.py
takes the lock and refuses to run if someone holds it or the Taccuino daemon is busy (`--wait` to wait). Your
local numbers are not official (another job may have been running); only `--official` runs by the referee count.
Results: `$ARENA/results/<name>/<stamp>/` (result.json, hyps.jsonl, per_segment.tsv, logs, memory samples CSV).

Runs of one measurement: (1) first-start: the `cache_paths` dirs are deleted and every file in `model_paths` is
dropped from the page cache, 1 file (compile time + compile peak: it can be far above the steady state);
(2) cold: caches present, files dropped from the page cache with `posix_fadvise(DONTNEED)` (no root; residency
checked with `mincore`, reported in result.json), 3 files; (3) warm: the whole set. Ranking memory peaks = max
over the cold and warm runs; the first-start (compile) peak is a column of its own. If your candidate has no compile cache, the first-start
run is skipped and the cold run includes your compile.

## Delivery: `$ARENA/candidates/<name>/`

- `candidate.json` (above)
- `export.sh` or `export.py`: rebuilds the model from public sources (Hugging Face ids, pinned revisions, NNCF
  parameters, calibration on calib/ only). Must run under `flock $ARENA/heavy.lock`.
- `infer.py` (or whatever `cmd` runs)
- the exported model (inside the dir, or a path listed in `model_paths`)
- `README.md`: what it is, how to rebuild, expected memory/quality, known limits
- `log.md`: what you tried, measured numbers (facts) vs hypotheses, including failures

Tell the referee when a candidate is ready; it is then measured officially with
`run.py <dir> --official` (and `--variant` for each variant you want ranked).
