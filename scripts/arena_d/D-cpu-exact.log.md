# D-cpu-exact log (local, not official)

Full calib (122 files, 20.8 min), drun.py (= bench/run.py's run_once/evict/score under a blocking flock), 2026-12-03.

| metric | value |
|---|---|
| peak total MB | 697 (warm) / 675 (cold, 3 files) |
| peak RSS MB | 697 |
| peak GPU MB | 0 |
| load/compile peak total MB | 344 |
| WER vs turbo refs: all / excluding the 2 calib refs that are turbo loops | 29.06% / 3.41% |
| CER (all) | 21.0% |
| RTF (warm) | 0.818 |
| per-segment latency s (encoder start -> text) | 8.28 mean / 8.25 median / 8.86 max |

Without the guard (earlier run, same code otherwise): WER 8.87% total, 12.13% excluding the 2 looped refs (it loops on one other clip: 195 of 249 errors). Variant `noguard` = plain greedy.

Facts vs hypotheses and the whole history: ../D-common/log.md.
Hypothesis: on test/ (looped turbo segment replaced by the transcript text) the guard should help, not hurt.
