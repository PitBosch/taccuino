# E-canary-1b-v2 - EXHIBITION candidate (challenger C)

NVIDIA **Canary-1B-v2** (978M params, 32-layer FastConformer encoder + 8-layer Transformer decoder, CC-BY-4.0),
GGUF port `handy-computer/canary-1b-v2-gguf` @ 692af661, run by **transcribe.cpp** (MIT) @ 9284cbb on the CPU
(4 threads, AVX-512 native build) through its pure-Python ctypes binding (copied in `binding/`).
`task="transcribe"`, `language="it"` on every segment (source = target = Italian; never translate).

Dirs: `E-canary-1b-v2-q4km` (Q4_K_M, 735 MB file) and `E-canary-1b-v2-q80` (Q8_0, 1.14 GB file).
Variants: (main) weights mmapped from the GGUF; `drop` = same + madvise(DONTNEED) of the mapping every 20 ms;
`nommap` = weights copied into anonymous memory.

## Rebuild

```bash
bash build_transcribe.sh fetch                                          # source tarball + GGUF (network only)
flock ~/.cache/taccuino-bench/arena/heavy.lock bash build_transcribe.sh build   # ~10 min, 4 cores
python mkcand_canary.py Q4_K_M                                          # (worktree script) writes candidate.json
```

## What to expect (local, calib/, see log.md for the numbers and caveats)

- Fast: ~0.9 s per ~10 s segment on 4 threads (RTF ~0.09), live-capable.
- Memory far above 500 MB as is (~1.3-1.5 GB): mmapped weights + 384 MiB of conv pointwise weights that
  transcribe.cpp promotes F16->F32 at load on CPU + a 150-300 MB compute buffer.
- **Forced Italian translates English speech**: the calib set has 6 English-speech segments (turbo with `<|it|>`
  keeps them in English); Canary outputs them in Italian (5/6). This costs a lot of "WER vs turbo" and is a real
  product issue for meetings that switch to English.
- Quality on Italian speech: see log.md (WER vs turbo and vs silver, with turbo's own numbers vs silver).

## Known limits

- PHASE decoder is emitted right after the single transcribe.cpp call (encoder and decoder are not separable
  through the API); `SEGLAT <s> <audio s>` lines give the per-segment latency.
- transcribe.cpp's repetition guard stops looping decodes; the partial text is kept (`TRUNCATED` on stderr).
