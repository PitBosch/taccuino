# Challenger D log (facts = measured on this machine, i5-1145G7 / Iris Xe; hypotheses marked)

All local numbers are orientation only (other challengers' jobs may have run in between; the lock was held for
each measurement). "WER" = distance from the turbo int8 xe references on calib/ (bench/normalize.py via run.py's
`score()`).

## Before the arena (issue #2, see docs/ov-encoder-stream.md on branch ov-encoder-stream)

- Stock xe pipeline: RSS ~0.47-0.52 GB + GPU buffers 0.85-1.0 GB. The GPU plugin already frees the host copy of the
  weights; mmap on/off and weightless caching change nothing at runtime.
- Streamed encoder on GPU (encoder only): exact 3.8-4.0 s/call (2x stock 1.85-1.93 s), 693-716 MB total;
  zp128 + post-scale 2.43-2.47 s/call (1.27x), 630 MB total (stock encoder alone 1093 MB).
- zp128 requantization accuracy with the stock WhisperPipeline on 120 FLEURS-it sentences: WER 2.67% vs 2.63%.

## Arena runs

### Runtime floor (single 1280x1280 MatMul model, RSS after compile + 1 inference)

| device | RSS | note |
|---|---|---|
| CPU | 158 MB | |
| GPU | 375-380 MB (+ GPU buffers) | same with a warm compile cache (IGC/compute runtime libraries) |

=> a GPU candidate cannot get under ~400 MB RSS before any weights: the 500 MB target is out of reach on the GPU.

### Calib, first 10 files (run.py / drun.py)

| config | peak total | peak RSS | peak GPU | WER | CER | RTF | notes |
|---|---|---|---|---|---|---|---|
| D-gpu-zp128 (run.py) | 1068 | 534 | 536 | 2.70% | 1.35% | 0.266 | before page dropping / untie |
| D-cpu-exact (run.py) | 904 | 904 | 0 | 1.62% | 1.35% | 0.732 | before page dropping |
| D-cpu-exact (drun.py) | 693 | 693 | 0 | 1.62% | 1.35% | 0.73 | + drop mmap-ed decoder/encoder .bin pages |

### Full calib (122 files, 20.8 min), drun.py with 3-file cold run, repetition guard on

| config | peak total (warm / cold) | peak RSS | peak GPU | load peak | WER all | WER excl. 2 looped refs | CER | RTF | segment latency mean/max s |
|---|---|---|---|---|---|---|---|---|---|
| D-cpu-exact | 697 / 675 | 697 | 0 | 344 | 29.06% | 3.41% | 21.0% | 0.818 | 8.28 / 8.86 |
| D-gpu-zp128 | 990 / 1004 | 542 | 536 | 760 (cold 849) | 29.95% | 4.63% | 21.6% | 0.271 | 2.74 / 4.59 |
| D-gpu-exact | 1061 / 1335* | 540 | 613 | 875 | 29.10% | 3.56% | 20.6% | 0.397 | 4.02 / 5.95 |
| D-cpu-exact, no guard (earlier code) | 708 / 667 | 708 | 0 | 347 | 8.87% | 12.13% | 9.7% | 0.83 | - |

\* the cold run was the first start ever (empty compile cache): compile peak.

Two calib references (turbo output) are themselves repetition loops (440 and 316 words in <= 25 s clips): plain
greedy reproduces them exactly (0 errors there) but loops on another clip (224 words for 29: 195 of its 249
errors). The guard (stop when >= 40 tokens are >= 3 copies of the same <= 40-token chunk, keep one copy; at most
10 tokens/s of audio + 16) removes all loops, which costs ~750 "errors" against those two looped refs. On test/
the looped turbo segment is replaced by the transcript text (README), so the guard should help there
(hypothesis). Variant `D-cpu-exact:noguard` keeps plain greedy.

Baseline for comparison (LEADERBOARD, official, test/): turbo int8 xe 1609 MB total, RTF 0.244.

### What moved the CPU number (facts)

- CPU decoder alone (stock stateful IR): RSS 528 MB after the first token: the plugin repacks the int8 weights
  (anon) while the mmap-ed `.bin` pages it read stay in RSS (+165 MB file-backed). `madvise(MADV_DONTNEED)` on
  that mapping after the first decode: 528 -> 365 MB, the pages do not come back on later decodes, same tokens.
  During the first decode a thread drops them every 20 ms (`PageDropper`), so the peak does not see both copies.
- `ENABLE_MMAP=False` for the decoder: same peak (the anon copy stays referenced by the compiled model).
- `KV_CACHE_PRECISION=u8` on the CPU decoder: no change (cross-attention states stay f32, 8 x 1500 x 1280).
- Untying the embedding (the int8 token embedding is shared by Gather and lm_head through one decompression chain):
  the CPU already uses FullyConnectedCompressed + GatherCompressed; no memory change on CPU or GPU (kept, harmless).
- Encoder build on CPU: dropping the encoder `.bin` pages touched while slicing the graph: 258 -> 163 MB.
- CPU encoder call adds ~250 MB of activations + f32-decompressed weights (stays allocated between calls).
  Splitting the layer into attention and MLP models: +29 MB, no saving (off).
- One infer request on CPU instead of 2 (ping-pong): no change.
- zp128 on CPU: no speed change (7.8-7.9 s/call): the CPU never uses its compressed kernel with weight Parameters.
- CPU streamed encoder: 7.6-7.8 s per 30 s window vs 3.9 s for the stock CPU encoder (MatMul brgemm f32 with
  weights as inputs: 171 ms/layer vs FullyConnectedCompressed 72 ms/layer).
- GPU: remaining per-layer overhead `reorder_weights_opt__u8` ~6.4 ms/layer (~200 ms/call); no API to feed the
  weights in the kernel's layout. q/k/v fusion not tried (stock fused FC is ~7 ms vs 3 x 2.4 ms: little to gain).

### Cold SSD (fact)

Reading the 192 streamed encoder matrices (612 MB) with the page cache evicted: 0.81 s (751 MB/s, single thread,
one preadv per tensor); warm: 0.07 s. The reader thread runs ahead of the device by one layer, so on the GPU
(~60-75 ms per layer vs ~25 ms of cold I/O per layer) and on the CPU the reads stay hidden (hypothesis for the GPU
cold case: not timed end to end).

### Harness note

`bench/run.py --wait` polls the lock with LOCK_NB every 30 s, so it never wins against processes queued in a blocking
`flock`: my run.py waited > 40 min while others ran. For orientation I used `drun.py` (imports run.py's
run_once/evict/score, started under a blocking flock); its results are in `results/<name>/D-<stamp>/`.
