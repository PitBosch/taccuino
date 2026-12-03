# D-gpu-zp128 log (local, not official)

Full calib (122 files, 20.8 min), drun.py (= bench/run.py's run_once/evict/score under a blocking flock), 2026-12-03.

| metric | value |
|---|---|
| peak total MB | 990 (warm) / 1004 (cold) |
| peak RSS MB | 542 / 514 |
| peak GPU MB | 536 |
| load/compile peak total MB | 760 (cold 849) |
| WER vs turbo refs: all / excluding the 2 calib refs that are turbo loops | 29.95% / 4.63% |
| CER (all) | 21.6% |
| RTF (warm) | 0.271 |
| per-segment latency s (encoder start -> text) | 2.74 mean / 2.68 median / 4.59 max |

zp128 requantization alone (stock WhisperPipeline, 120 FLEURS-it sentences): WER 2.67% vs 2.63% (reference transcripts, not turbo).

Facts vs hypotheses and the whole history: ../D-common/log.md.
Hypothesis: on test/ (looped turbo segment replaced by the transcript text) the guard should help, not hurt.
