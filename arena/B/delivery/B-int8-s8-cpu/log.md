# Log, challenger B (loading architecture)

All numbers are local orientation measurements on calib/ (refs = turbo int8 on GPU), taken with `measure.py`.
measure.py reuses bench/run.py's `run_once` sampler (RSS of the process tree + DRM GPU memory every 50 ms) and its
`score`, runs under a blocking flock, warm page cache, and makes no first-start or cold runs. "Facts" are
measured; "hypotheses" are not.

## Facts

1. **Own decode loop = WhisperPipeline.** Numpy log-mel matches transformers WhisperFeatureExtractor to within
   1.6e-5. Stock int8 on GPU through our loop: WER 0.54% on 10 clips (1 substitution). The same loop on CPU:
   1.48% on 30 clips (two-phase).
2. **GPU is a bad deal for memory.**
   - Probe: the decoder alone on GPU uses 274 MB usm_device for a 165 MB IR, with RSS 360-480.
   - The encoder alone on GPU uses 696 MB of GPU buffers plus 363 MB RSS.
   - When the compile cache is imported, the 777 MB blob is mapped: the load-time spike reaches 1581 MB total for
     the encoder alone.
   - int8 GPU two-phase: peak 1612 MB (the load spike), encoder phase 1116, decoder phase 759.
   - A-int4-gs128 GPU two-phase: 1039 MB, WER 10.3% (10 clips).
3. **CPU encoder memory.** Weights are repacked into anonymous memory. Anon after inference is 831 MB for a 616 MB
   IR (int8 full encoder), i.e. about 100 MB of activations/scratch. Static shapes, 4 threads and
   DYNAMIC_QUANTIZATION_GROUP_SIZE=0 change nothing (anon 831-833). Static shapes raise the compile peak to
   1451 MB.
4. **Two-phase CPU (whole encoder, then decoder, separate processes):** 968 MB, WER 1.48% (30 clips).
   With A-e4-d8 (int4 encoder): 702 MB but WER 18.2%.
5. **Encoder split + phased batch** (this candidate):
   | parts | peak | encoder phase | decoder phase | WER (30 clips) |
   |---|---|---|---|---|
   | 4 | 459 | 378-451 (part 0 is the heaviest: conv stem + mel) | 402 | 1.27% |
   | 8 | 409 (hf tokenizers) / **386 (pure-Python detok)** | 370 | 396 / 386 | 1.27% |
6. **Things that did not help in the decoder phase:**
   - `KV_CACHE_PRECISION=u8`: no change (the cross-attention KV is a ReadValue with an init subgraph, f32
     [?,20,?,64]).
   - Moving the tied embedding Gather out of the graph (`export_dec.py`, numpy lookup from a mmap): 463 MB vs 402,
     worse.
   - Decoder threads 2: no change.
   - A-e8-d4's int4 decoder: 351 MB decoder phase, but WER 8.9%, which fails the gate.
7. **`tokenizers` costs about 30 MB RSS.** The pure-Python detokenizer costs about 10 MB, with identical output on
   3000 random id sequences.
8. **Full calib (122 clips), main config:**
   - peak 386 MB (load 334, encoder 370, decoder 386), RTF 0.48;
   - encoder part 0.53 s per clip (median), decoder 0.38 s per clip;
   - WER 29.56% / CER 21.14% with all refs; 4.24% / 3.63% without the two references that are turbo loops
     (>300 words);
   - the loop guard fired exactly twice, on exactly those two clips; they account for 743 errors.
9. **Live CPU** (both models resident, own loop, pages dropped): 1204 MB, segment latency 4.48 s median
   (4.77 max), WER 1.27% (30 clips).

## Hypotheses / not done

- The cross-attention KV states could be stored in f16 (Convert around the ReadValue/Assign pairs): about
  -30 MB in the decoder phase. Not tried.
- The decoder phase (~386) is now the floor. The rest is about 55 MB of Python + OpenVINO, about 60 MB of
  file-backed library pages, about 170 MB of weights, and about 80 MB of activations (including 61 MB of f32
  cross KV).
- With the loop guard off, full-calib WER would be lower against these refs, because the refs themselves contain
  the loops. The guard is kept because it is the right behaviour for real transcripts.
- Cold page cache: not measured locally (the referee's cold run will show it). The workers re-read the
  ~75-170 MB part files from disk.
