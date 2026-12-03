# D-gpu-exact log (local, not official)

Full calib (122 files, 20.8 min), drun.py (= bench/run.py's run_once/evict/score under a blocking flock), 2026-12-03.

| metric | value |
|---|---|
| peak total MB | 1061 (warm); cold run 1335 = first compile (empty cache) |
| peak RSS MB | 540 |
| peak GPU MB | 613 |
| load/compile peak total MB | 875 |
| WER vs turbo refs: all / excluding the 2 calib refs that are turbo loops | 29.10% / 3.56% |
| CER (all) | 20.6% |
| RTF (warm) | 0.397 |
| per-segment latency s (encoder start -> text) | 4.02 mean / 3.95 median / 5.95 max |



Facts vs hypotheses and the whole history: ../D-common/log.md.
Hypothesis: on test/ (looped turbo segment replaced by the transcript text) the guard should help, not hurt.
