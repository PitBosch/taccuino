# F-acft-roll log (challenger F, 2026-12-03)

All runs local, calib only, with bench/run.py's run_once()/score() under a blocking flock (frun.py). WER vs turbo
= vs bench/refs/calib; "excl" = segments with > 100 errors dropped (2 turbo loop refs in calib). "Silver" = vs the
calib transcript.json text (built privately by make_calib_silver.py into results/F-local/silver_calib).

**Timing caveat (fact):** during every run below the CPU was at 1.1-1.5 GHz (governor powersave; the static stock
encoder took 9.7 s per 30 s window here vs 3.9-4.2 s in the official runs). Absolute latencies/RTF are ~2.4x too
slow; ratios between configs measured in the same session are usable.

## Step 0 (a): Italian quality (facts)

| config (all CPU, int8, greedy, loop guard) | n | WER vs turbo | excl (n) | CER | silver WER | silver excl | not-Italian segs |
|---|---|---|---|---|---|---|---|
| stock turbo, 30 s (B's loop, B-dev-s8py-cpu run, rescored) | 122 | 29.56% | **4.24%** (2) | 21.1% | 32.3% | 23.2% | - |
| stock turbo, WhisperPipeline 30 s (A-int8-drop calib run, rescored) | 122 | 9.44% | 2.52% (1) | 10.1% | 71.8% | 22.1% | - |
| turbo GPU refs themselves vs silver | 122 | 0 | 0 | 0 | 62.9% | 22.1% (3) | - |
| ACFT, 30 s window | 122 | 40.0% | **18.3%** (2) | 30.1% | 34.9% | 25.8% | 7 |
| ACFT, real length + 128 frames | 122 | 39.5% | **17.6%** (2) | 28.8% | 33.4% | 24.3% | 5 |
| stock turbo cut to real length + 128 (control) | 122 | 43.1% | **22.6%** (2) | 32.3% | 38.0% | 29.2% | - |
| ACFT encoder + stock decoder, 30 s | 40 | 22.4% | 22.4% (0) | 16.7% | 23.2% | - | - |
| ACFT encoder (real length) + stock decoder | 40 | 19.5% | 19.5% (0) | 14.1% | 28.2% | - | - |
| same 40 clips: stock 30 s / ACFT 30 s / ACFT dyn / turbo dyn | 40 | 3.0% / 20.0% / 19.8% / 25.4% | | | | | |
| export check, first 30 clips: PyTorch fp32 ACFT (transformers generate) vs OV int8 ACFT | 30 | 20.1% vs 19.7% (stock CPU 1.3%) | | | | | |

Error pattern (aggregate): ACFT is dominated by deletions (975 del vs 99 sub, 50 ins at 30 s); 14-18 of 120
segments emit < 70% of the reference words (stock: 3); 5-7 segments flagged not-Italian.

Reading (facts -> conclusion):
- Dynamic length works mechanically: ACFT at real length (17.6%) = ACFT at 30 s (18.3%); stock turbo at real
  length degrades (22.6% vs 4.2%), as the ACFT card says for English.
- But the ACFT checkpoint is ~14 points worse than stock turbo on Italian at ANY window. The export is faithful
  (PyTorch fp32 = OV int8 on the same clips). The encoder carries the damage (hybrid with the stock decoder is as
  bad). Hypothesis: the fine-tune data was English only (FUTO's public recipe trains on FLEURS en_us only; the
  turbo card does not state its data), which shifted the encoder away from Italian.
- Silver moves less (+1 to +3 points) than turbo-WER, but the deletions are real content loss.
- **Stop rule hit** (> 2-3 points vs turbo at 30 s). Fallback = redo ACFT for Italian on public audio on a cloud
  GPU: needs the user's approval; not started. No meeting audio would be uploaded.

## Step 0 (b): compile/import per encoder part (facts, ACFT int8, 8 parts of 4 layers, slow-CPU session)

| part | no cache | CACHE_DIR create | CACHE_DIR import |
|---|---|---|---|
| part1 (4 layers, 75 MB) | 200 ms | 202 ms | 37 ms |
| part0 (conv stem + 4 layers, 87 MB) | 232 ms | 247 ms | 36 ms |

Compile is far below one part's infer at 12 s (433 ms at T=728 for 4 layers, slow CPU), so a loader thread
would hide it (hypothesis: rolling adds ~0 latency with 2 slots; not measured end-to-end). With cache import the
mapped blob pages must still be dropped (FileDropper covers ov_cache).

## Step 0 (c): activation memory vs length (facts)

One 4-layer part, RSS after infer (steady, includes the weights repacked at first infer): T=228 193 MB,
378 203, 728 227, 878 239, 1378 279, 1500 289 MB (process base ~110 MB after OV import). So activations of a
4-layer part grow ~0.07 MB per frame: ~35 MB at 12 s, ~90 MB at 30 s; the transient peak over steady is only 2-8 MB.
Full dynamic encoder resident: steady 832 MB at 2 s -> 921 MB at 30 s.
Encoder time (full, dynamic, slow CPU): 2 s 0.96 s, 5 s 1.76 s, 12 s 3.75 s, 15 s 4.76 s, 25 s 8.3 s, 30 s 9.3 s;
static stock-shape 9.7 s / 30 s window. Dynamic shapes cost nothing vs a static graph of the same T
(reshaped-static T=728 4.03 s vs dynamic 4.08 s). So the encoder cost scales ~linearly with length:
a 12 s line costs ~40% of a 30 s window (~1.6 s at full clock [est from the 2.4x clock ratio]).

## Measured full-encoder live configs (slow CPU, calib 122)

| config | peak total = RSS | load | seg latency median/p95 | RTF | WER vs turbo excl | silver excl |
|---|---|---|---|---|---|---|
| ACFT full encoder resident, dynamic, no cap | 1454 MB | 3.9 s | 4.49 / 7.49 s | 0.474 | 17.6% | 24.3% |
| ACFT full encoder resident, 30 s | 1211 MB | 12.8 s | 10.34 / 10.89 s | 1.025 | 18.3% | 25.8% |
| stock turbo full, dynamic | 1447 MB | 3.7 s | 4.28 / 5.00 s | 0.401 | 22.6% | 29.2% |

(The dynamic full-encoder peak is higher than the 30 s one: hypothesis: the CPU plugin keeps per-shape buffers
for several input shapes; not investigated.) The rolling variant (main cmd) and `full` with --max-seg 15 were not
run because of the stop rule.

## Not done / hypotheses
- Rolling end-to-end peak and latency: [est] decoder-phase floor ~386 MB (B) - ~31 MB cross-KV at 12 s + 2 parts
  x 75 MB slots + ~35 MB activations ≈ 465-500 MB with 4-layer parts; with 2-layer parts (16-way split) ≈ 430 MB.
- To get Italian quality back: ACFT redone with Italian (and ideally multilingual) public audio, self-distilled
  from stock turbo at full context (needs the user's approval for cloud GPU use).
