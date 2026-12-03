# Challenger C log - Canary-1B-v2 exhibition (E-canary-1b-v2-*)

Local orientation runs on calib/ (122 clips, mean 10.1 s), crun.py (run.py's run_once under a blocking flock).
Not official. Timing caveat: the laptop ran on battery at 1.2 GHz 13:04-15:30, so runs from that window are
discarded. The Q8_0 run (17:40) overlapped with other CPU jobs that don't hold the lock (load average ~5), so its
timings are not reliable.

## Runtime choice (facts)
- transcribe.cpp (MIT) @ 9284cbb runs the published GGUF directly. Built here: CPU, GGML_NATIVE, shared lib.
  It is driven through its pure-Python ctypes binding.
  - Source inspected first: no network/subprocess calls in the binding, no FetchContent in the build.
- No NeMo, no conversion and no ONNX were needed.
  - With mmap (the default), weights are served from the GGUF file (`CPU_Mapped`) with no repack.
  - Exception: the 64 conformer pointwise-conv weights (F16, 192 MiB) are promoted to F32 in anonymous memory
    at load (384 MiB). This is hard-coded for the CPU backend, with no switch.
- GGUF breakdown (gguf_sizes.py):

| quant | encoder layers | decoder | per encoder layer |
|---|---|---|---|
| Q4_K_M | 592 MiB | 107 MiB | 18.6 MiB, incl. 6 MiB F16 pw convs |
| Q8_0 | 912 MiB | 175 MiB | 28.6 MiB |

## The 112% WER of the first smoke run (fact, not a binding bug)
- The first 5 calib clips are English speech: turbo's forced-`<|it|>` reference and the silver text are both
  English.
- With `language="it"`, Canary **translates** them into fluent Italian. That gives near-100% WER on those clips.
- Over calib, 6 segments are English speech. Canary output Italian for 5 of them. Turbo keeps them in English.
- A second issue was a crash: transcribe.cpp raises `OutputRepetition` when its loop guard fires. infer.py now
  keeps the partial text (1 such segment in the Q4_K_M run).

## Quality (calib; turbo = turbo int8 GPU refs; silver = transcript.json text of the same segments)
"Italian-speech segs" excludes the 6 English-speech segments and the 2 turbo-loop segments (n=114).

| system | WER vs turbo, all | WER vs turbo, no loops | WER vs turbo, Italian-speech segs | WER vs silver, all | WER vs silver, Italian-speech segs | CER vs silver, Italian-speech segs | translated | empty |
|---|---|---|---|---|---|---|---|---|
| turbo int8 GPU (the refs) | 0 | 0 | 0 | 62.9% | **31.9%** | 29.9% | 0/6 | 0 |
| turbo int8 CPU (A ref-int8-cpu) | 9.4% | 12.9% | 13.8% | 71.8% | 41.5% | 39.6% | 0/6 | 0 |
| **Canary Q4_K_M** | 52.7% | 35.6% | 30.6% | 43.7% | **39.4%** | 34.5% | 5/6 | 1 |
| Canary Q8_0 | 51.3% | 33.7% | 28.3% | 43.7% | 39.2% | 33.8% | 5/6 | 1 |

- Against silver, Canary on Italian speech is 7.5 points worse than turbo on GPU, but no worse than the same
  turbo int8 weights run on the CPU.
- The silver text comes from the live ASR (turbo, or Parakeet in later sessions) corrected by Haiku. It is biased
  toward Whisper's style (hypothesis).
- Q8_0 brings no quality gain over Q4_K_M.

## Memory and latency (Q4_K_M, full calib)

| variant | peak total | load peak | idle RSS | mean / p50 / p90 / max per segment | RTF |
|---|---|---|---|---|---|
| mmap (main) | 1482 MB (cold 1333) | 1135 | - | 0.93 / 0.98 / 1.16 / 1.91 s | 0.093 |
| drop: madvise(DONTNEED) on the GGUF mapping every 20 ms | **868 MB** | 488 | 472 | 2.02 / 2.11 / 2.44 / 4.06 s | 0.20 |
| Q8_0 mmap (timing unreliable, see caveat) | 1869 MB | 1513 | - | 3.0 s mean | 0.30 |

- The drop variant gives identical transcripts (same WER).
- Compute buffer (`sched buffer`): 14-304 MB per segment, typically 150-170 MB for ~10 s.
- Decoder KV cache: ~36 MB.
- With all weight pages dropped, idle RSS (472 MB) ≈ 384 MiB of promoted F32 pw-conv weights + ~90 MB of
  runtime (Python, numpy, libs).

## Encoder-streaming estimate (hypothesis, Q4_K_M)
Resident parts after a Taccuino-style 2-slot port:
- decoder 107 MiB (mmapped, all of it touched per token);
- 2 slots of one encoder layer: about 2 × 25 MiB with the pw convs kept F32 in the slot, or 2 × 19 MiB with F16
  pw convs;
- small per-layer tensors: about 6 MiB;
- KV cache: 36 MB;
- runtime: about 90 MB in Python, or about 40 MB from C;
- compute buffer: 150-170 MB for 10 s segments, up to 300 MB for 25 s.

**Total: about 440-470 MB for a typical 10 s segment, about 590 MB for the longest 25 s segment.** To stay under
500 MB for every segment you would also need to cap the encoder compute buffer, for example with
flash/chunked attention or by limiting segments to about 15 s. Latency would stay close to the mmap figure
(about 1 s per 10 s segment) if reads overlap compute, as in Taccuino's Parakeet streaming.

## Porting Taccuino's streaming to transcribe.cpp (assessment)
- Same ggml substrate: the encoder is one `ggml_backend_sched` graph, built by the conformer code that canary,
  parakeet and cohere share (`src/conformer/conformer.cpp`), and computed at `arch/canary/model.cpp:903`.
- Taccuino's patch (`native/whisper.cpp-parakeet-stream.patch`, about 450 added lines) already does the same
  thing for whisper.cpp's parakeet:
  - two layer slots;
  - a pread thread with POSIX_FADV_DONTNEED;
  - an eval callback triggered by per-layer named nodes.
- Work needed:
  1. In the canary loader, exclude the encoder layer matrices from the mmap mapping and allocate 2 slot buffers.
  2. Name the per-layer residual nodes in conformer.cpp and register `ggml_backend_sched_set_eval_callback`
     around the encoder compute.
  3. Decide how to handle the pw-conv F16→F32 promotion (stream as F32, or keep F16 at some speed cost).
  4. Keep it as a patch on a fast-moving upstream (commit dated today).
- Estimate: **medium, about 1-2 days** including validation. Doing it in conformer.cpp would also give
  parakeet-ultra and cohere streaming. Not started, as instructed.

## Downloads
- canary-1b-v2 Q4_K_M (735 MB) and Q8_0 (1.14 GB) GGUF, plus README/LICENSE/NOTICE.
- transcribe.cpp source tarball (about 74 MB unpacked).
- Total for this task: about 1.9 GB. Cumulative for challenger C: about 3.5 GB.
