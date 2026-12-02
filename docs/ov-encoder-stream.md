# Whisper turbo on the iGPU with the encoder weights streamed from disk (issue #2): results

Machine: i5-1145G7, Iris Xe (80 EU, shared memory), 15 GB RAM, OpenVINO 2026.4.1 / openvino_genai 2026.4.1.
Model: `whisper-large-v3-turbo-int8-ov` (profile `xe`). All numbers are measured unless marked as a hypothesis.
Scripts: `scripts/ov_memory_probe.py`, `scripts/ov_encoder_stream.py`, `scripts/ov_requant_fixed_zp.py`,
`scripts/ov_wer.py`.

Memory columns: `RSS` = VmRSS, `peak` = VmHWM, `GPU` = `drm-resident-system0` in `/proc/self/fdinfo`. On an iGPU,
GPU buffers are system RAM but **they are not counted in VmRSS**. `total` = RSS + GPU.

## Step 1: measuring (stock WhisperPipeline, 6 live clips)

| variant | load | RSS loaded | peak RSS | GPU loaded | GPU after calls | total steady | mean latency (calls 2-6) |
|---|---|---|---|---|---|---|---|
| default, no cache | 2.7 s | 477 MB | 854 MB | 848 MB | 1011 MB | 1515 MB | 2.52 s |
| `ENABLE_MMAP=False` | 2.8 s | 579 MB | 1318 MB | 848 MB | 1011 MB | 1517 MB | 2.52 s |
| CACHE_DIR, cold | 3.2 s | 497 MB | 858 MB | 848 MB | 1011 MB | 1527 MB | 2.52 s |
| CACHE_DIR, warm (like `engines.ASR`) | 1.1 s | 413 MB | 609 MB | 848 MB | 1011 MB | 1476 MB | 2.36 s |
| weightless cache (OPTIMIZE_SIZE), cold | 2.7 s | 496 MB | 857 MB | 848 MB | 1011 MB | 1528 MB | 2.34 s |
| weightless cache, warm | 2.6 s | 423 MB | 886 MB | 848 MB | 1011 MB | 1486 MB | 2.35 s |

Cache size: full 868 MB, weightless 267 MB.

Encoder alone (`ov.Core().compile_model` on GPU, 30 s window):

| point | RSS | of which file-backed | GPU (USM device per `GPU_MEMORY_STATISTICS`) |
|---|---|---|---|
| after `read_model` (mmap) | 183 MB | 106 MB | 0 |
| after `compile_model` | 533 MB (peak 805) | 313 MB | 619 MB (usm_device 600) |
| after `del model` | 379 MB | 158 MB | 619 MB |
| after 4 inferences | 397 MB | 161 MB | 696 MB (usm_device 672) |

Stock encoder: 1.85-1.93 s per call once warm (first call 3.7-4.2 s).

**Facts:**
- The GPU plugin already drops the host copy of the weights: after compile the RSS is ~400 MB, less than the 645 MB
  `.bin`, and deleting the `ov.Model` frees only file-backed mmap pages (313 → 158 MB, clean page cache that the
  kernel can reclaim anyway).
- The weights live in **GPU buffers (USM device = system RAM on the iGPU)**: ~600 MB for the encoder, ~850 MB for
  the whole pipeline once loaded, ~1 GB after a few calls. mmap on/off and weightless caching do not change them.
- So freeing the host copy is not the solution: step 1 ends with "go to step 2".

## Step 2: prototype (one layer compiled with the weights as Parameters, run 32 times)

`scripts/ov_encoder_stream.py`: stem (convs + positions) and final layer norm are small resident models; one layer
model is compiled with the per-layer constants as Parameters; each layer's weights (18.8 MB) are read with
`preadv` from the `.bin` into 2 USM host buffers by a thread while the GPU computes the previous layer. The hidden
state stays on the GPU (2 infer requests in ping-pong). Reads: 120-270 ms per call, wait for I/O ≤ 1 ms (file in the
page cache; cold SSD not measured).

| encoder variant | ms per call (median, warm) | RSS | GPU | total | output vs stock encoder |
|---|---|---|---|---|---|
| stock, everything resident | 1850-1930 | 397 MB | 696 MB | 1093 MB | - |
| streamed, all per-layer constants as Parameters (exact) | 3760-4050 (~2.0-2.1x) | 428-461 MB | 255-265 MB | 693-716 MB | max abs diff 0.129 (max value 10.9), mean 0.0057 |
| streamed, fixed zero point + scale after the MatMul (`--post-scale`) | 2430-2470 (~1.27x) | 441 MB | 189 MB | 630 MB | vs stock encoder of the same requantized model: max 0.184, mean 0.0059 |

Why the exact version is 2x slower (GPU profiling, `PERF_COUNT`): with zero points or scales as Parameters the
plugin does not build `FullyConnectedCompressed` (int8 kernel); it decompresses the weights to f16 every call and
runs the f16 FC (layer 112-142 ms vs ~60-68 ms; fc1 37 ms vs 10 ms). Tried: zero points as Constants only, scales
as Constants only, biases/layer norm as Constants only: all still slow; only with **both** zero points and scales
Constant the int8 kernel is used (u8 weights as Parameters are fine; biases and layer-norm Parameters are fine).

Fixed zero point: `scripts/ov_requant_fixed_zp.py` requantizes the 192 encoder layer matrices to zero point 128
(per-row symmetric, step = max|W|/127), so the zero points are equal in all layers; the per-row scale becomes a
Constant (min over layers) inside the decompression and a small resident Parameter (s / c) multiplies the MatMul
output. Accuracy of that requantization measured with the stock WhisperPipeline on 120 Italian FLEURS sentences:

| model | WER | mean s per sentence | hypotheses that differ from stock |
|---|---|---|---|
| stock int8 | 2.63% | 2.89 | - |
| requantized, zero point 128 | 2.67% | 2.91 | 5 / 120 |

## Where it stopped and why

Stopped at step 2 (the work was cut short by another benchmark on the same machine). Step 3 requires both speed
and RAM to be better: RAM is better, speed is not.

- Encoder RAM (measured, encoder only): 1093 → 630 MB total (-463 MB), mostly GPU buffers.
- Encoder speed (measured): +0.5-0.6 s per call (1.27x) with the requantized model; 2x with the exact model.
- **Hypotheses, not measured:** whole profile ≈ 1.5 GB → ~1.0-1.05 GB (stock pipeline minus ~460 MB); live latency
  ≈ 2.3-2.5 s → ~2.9-3.0 s; WER of the streamed pipeline ≈ the 2.67% of the requantized model (the streamed encoder
  matches its stock encoder within f16 rounding, but no end-to-end transcript was produced with the streamed
  encoder).

## Open points

- `WhisperPipeline` does not accept encoder states: an end-to-end test needs a custom loop with
  `openvino_decoder_model` (stateful: inputs `input_ids`, `encoder_hidden_states`, `beam_idx`; 16 state variables)
  plus our own log-mel features (no transformers/librosa in the venv) and Whisper's token suppression. Not written.
- Remaining per-layer overhead: `reorder_weights_opt__u8` ~6.4 ms per layer (~200 ms per call), the weights are
  reordered to the kernel layout on each call; q/k/v are not fused into one FC as in the stock graph.
- I/O with a cold page cache (first call after boot or under memory pressure) not measured; 645 MB per call from
  the SSD.
- The page cache holds the streamed file while there is free RAM: it is reclaimable, not process memory.
