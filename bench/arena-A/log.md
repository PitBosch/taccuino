# Challenger A log: extreme quantization, standard WhisperPipeline

All numbers are local orientation measurements on calib/ (122 clips, 2808 ref words), taken while other challengers
were running jobs. Nothing here is official. WER is the distance from the turbo int8 GPU output (bench/refs/calib).
Two calib references are turbo repetition loops (`..._0105_R` 316 words, `..._0203_L` 440 words in < 25 s), so every
WER is also given without catastrophic segments (`robust_wer.py --cut 100`: drops segments with > 100 errors, on
either side). Transcripts were never printed or copied out of $ARENA.

Source for every export: OpenVINO/whisper-large-v3-turbo-fp16-ov @ 0250c28d (already on disk, hard-linked; 0 bytes
downloaded). Total downloaded by A: 0 GB.

## 1. Where the memory goes (facts, CPU, int4 model, 5 calib clips)

| stage | VmRSS | RssAnon | RssFile |
|---|---|---|---|
| python + openvino_genai imported | 85 | 28 | 56 |
| WhisperPipeline constructed (CPU) | 328 | 196 | 132 |
| after the 1st inference, stock | 1360 | 809 | 546 |
| after the 1st inference, with FileDropper | 929 | 809 | 120 |

- Compilation on CPU is lazy for the weights: the CPU plugin repacks every FullyConnected weight into its own
  anonymous buffers at the first inference, while OpenVINO keeps the original .bin mmapped (MAP_SHARED, read-only),
  so the weights sit in RSS twice. CACHE_DIR (compiled blob) and ENABLE_MMAP=0 do not avoid this (measured: same
  ~1360 MB; with mmap off the copy is anonymous instead of file-backed).
- `infer.py --drop-period 0.02`: a thread calls madvise(MADV_DONTNEED) on the read-only mappings of the model files
  every 20 ms. The page cache keeps the data (not counted in RSS), a later access re-faults it. Output identical
  byte for byte (5 clips, and the full calib for int8: WER identical to the stock CPU run). Peak 1360 -> 966 MB
  for int4; turbo int8 exact: official stock CPU 2029 MB -> 1193 MB (local, drun.py).
- Steady state with weights W (int4 enc + int8 dec = 486 MiB): smaps heap 713 + anon 116 + libs 75-81 MB. So the
  non-weight part is ~350-430 MB (runtime buffers for the encoder's 1500-frame activations, cross-attention KV,
  oneDNN primitives, glibc arenas, tokenizer/detokenizer, python). Peak = steady + ~20-50 MB transient.
- Which part dominates: encoder weights (int8 611 MiB / int4 322 MiB) > fixed runtime (~350 MB) > decoder weights
  (int8 164 MiB / int4 116 MiB, embedding+proj_out shared 51866x1280 kept int8 by NNCF).
- Knobs (5 clips, int4 enc/int8 dec): mallopt(M_ARENA_MAX=1)+malloc_trim: -10..-15 MB steady; INFERENCE_NUM_THREADS
  4 or 2: no memory gain (2 threads: 1.6x slower); CPU_RUNTIME_CACHE_CAPACITY=0: +514 MB (worse!);
  DYNAMIC_QUANTIZATION_GROUP_SIZE=0: same memory, 1.7x slower, different text (quality: see section 3).
- GPU is not a way down: D measured the GPU plugin alone at ~375-380 MB RSS before any weights, and the earlier
  int4 GPU probe (pre-arena) was ~1.5 GB total.

## 2. Quantization screens (calib, CPU + FileDropper)

| model | enc MiB | dec MiB | maxRSS MB | WER | CER | catastrophic segs | WER excl. catastrophic |
|---|---|---|---|---|---|---|---|
| turbo int8 (Taccuino model) = reference numerics | 611 | 164 | 1201 | 9.44% | 10.13% | 1 (turbo-int8-CPU loops, 195 ins) | 2.52% |
| enc INT4_SYM gs128 data-free / dec INT4 data-free (A-int4-gs128) | 322 | 116 | 919 (run.py) | 52.88% | 37.22% | 3 | 14.68% |
| enc INT4 data-free / dec INT8 | 322 | 164 | 980 | 22.65% | 18.59% | 1 | 12.96% |
| enc INT8 / dec INT4 data-free | 611 | 116 | 1195 | 33.51% | 24.84% | 2 (stops before the 2 looped refs) | 9.55% |
| enc INT4 gs128 AWQ+SE (32 calib clips) / dec INT8 | 322 | 164 | 946 | 11.18% | 9.52% | 0 | 11.18% |
| enc 70% INT4 / 30% INT8 (hessian), AWQ+SE / dec INT8 | 412 | 164 | 1031 | 32.09% | 27.24% | 2 | 10.21% |
| enc INT4 gs64 AWQ+SE / dec INT8 | 331 | 164 | 1023 | 22.29% | 17.73% | 1 | 12.68% |
| enc INT3_SYM data-free / dec INT8 (5 clips only) | 248 | 164 | 5618 | - | - | - | garbage |

- INT3/INT2: NNCF 3.4 writes u3 weights, but the OpenVINO 2026.4 CPU plugin has no u3 FullyConnected kernel: it
  decompresses to f32 at compile (RSS 5.6 GB) and the data-free int3 output is garbage. Dead end on this runtime.
- Every INT4 encoder variant costs ~8-10 points of "robust" WER vs int8 (2.5%), with AWQ+SE the best (no loops on
  calib, 11.2% total). Mixed 70/30 and gs64 did not help (hypothesis: the error is spread over all layers, and/or
  the CPU dynamic int8 quantization of activations used with int4 weights adds error; tested in section 3).
- INT4 decoder (data-free) truncates/derails long outputs; decoder INT8 costs only +48 MiB.

## 3. Is it the CPU's dynamic activation quantization? No.

- enc INT4 AWQ+SE / dec INT8 with DYNAMIC_QUANTIZATION_GROUP_SIZE=0 (full calib): WER 22.12%, 1 catastrophic
  (loop ref 0105_R), 12.40% without it; maxRSS 967 MB; RTF 0.80 (1.8x slower). Not better than with dynamic
  quantization (11.18% / no catastrophic). So the loss comes from the INT4 weights themselves. Note how fragile the
  raw WER is: the same weights "pass" or "fail" the looped reference depending on tiny numeric differences.

## 4. Conclusions

- Fact: on this runtime the floor of the standard WhisperPipeline on CPU is ~350 MB of non-weight memory + the
  weights (once, with the dropper). turbo can't get near 500 MB this way: best INT4-encoder point ~920-950 MB.
- Fact: INT4 encoder (data-free, AWQ+SE, gs64, 70/30 mixed) costs 8-10 points of robust WER on calib; the
  provisional gate (7.7%) is very likely failed by all of them. INT3/INT2 are unusable on the CPU plugin.
- Fact: the dropper alone takes the exact turbo int8 from 2029 MB (official, stock CPU) to 1193 MB (local),
  same transcripts. This is the A candidate most likely to pass the gate (A-int8-drop).
- Hypothesis: the dropper also helps other challengers' CPU pipelines (any mmapped OpenVINO model whose weights the
  CPU plugin repacks), and an INT4 AWQ encoder combined with D's/B's layer streaming would lower their peak further,
  at the quality cost above.
- Not done: LocalAI-io/whisper-large-v3-turbo-it (exists, MIT, fine-tuned on Common Voice 25 it) - its only weights
  are fp32 model.safetensors 3.24 GB, above A's 3 GB download budget; also, the metric is distance from turbo, and
  a Common Voice fine-tune is expected to move away from turbo's style (hypothesis). Needs a budget extension.
