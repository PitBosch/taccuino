# B-int8-s8-cpu: stock turbo int8, encoder split in 8 parts, phased batch on CPU

Challenger B ("loading architecture"). The model is **the benchmark's own weights**:
OpenVINO/whisper-large-v3-turbo-int8-ov @ b568445d. Nothing is requantized or calibrated. Only the way the
model is loaded changes.

## What it does

- `export_split.py` cuts `openvino_encoder_model.xml` into 8 IRs, one per range of 4 layers. Part 0 holds the
  conv stem and layers 0-3; part 7 holds layers 28-31 and the final layer norm. The cut points are the residual
  outputs `__module.layers.k/aten::add/Add_1`. The weights are copied byte for byte. The decoder, tokenizer and
  config files are copied unchanged.
- `infer.py --mode phased --enc-parts 8` starts a launcher that uses only the standard library (about 10 MB). It runs
  9 worker processes **one after the other**:
  - encoder phase i: loads part i only and runs it on every clip. Part 0 reads the audio and computes our numpy
    log-mel; the other parts read the previous hidden state from `work/` (f32 `.npy`, on disk). The phase writes
    its output back to `work/` and exits.
  - decoder phase: loads only the stateful decoder and runs our own greedy loop (described below). It writes
    OUT.jsonl one line per clip and deletes `work/`.
- In every worker, the CPU plugin repacks the weights at the first inference. A thread then drops the read-only
  mmapped `.bin` pages from the page tables with madvise(DONTNEED), so they stay in the page cache and do not
  count twice in RSS (A's finding). The workers also set M_ARENA_MAX=1 and call malloc_trim, and run one warm-up
  inference before starting.
- Greedy loop (`whisper_ov_common.py`):
  - prompt `<|startoftranscript|><|it|><|transcribe|><|notimestamps|>`;
  - `suppress_tokens` at every step and `begin_suppress_tokens` at the first step;
  - stops at EOS or at 448 tokens;
  - **loop guard**: if the tail repeats a pattern of 1-40 tokens enough times to cover at least 40 tokens
    (at least 4 repeats), it keeps 2 copies and stops.
- Detokenizer: pure-Python byte-level BPE built from vocab.json, about 10 MB. It matched `tokenizers` on 3000
  random sequences.

## Expected numbers (local, not official; calib, refs = turbo int8 on GPU)

| | peak total | encoder parts | decoder | WER / CER | RTF |
|---|---|---|---|---|---|
| main (8 parts), 122 clips | **386 MB** (all RSS, no GPU) | 370 | 386 | 29.6% / 21.1% all refs; **4.24% / 3.63%** without the 2 loop refs (120 clips) | 0.48 |
| s4 variant (4 parts), 30 clips | 459 MB | 378-451 | 402 | 1.27% / 1.03% | 0.48 |
| live variant, 30 clips | 1204 MB | - | - | 1.27% / 1.03% | 0.47 |

On full calib, the loop guard cuts the two calib references where turbo itself looped (440 and 316 words).
That alone adds 743 errors; see log.md. On the test set the one looping segment has a non-loop reference, so the
guard should help there (hypothesis).

## Which mode it suits

- **Batch / final transcription of a meeting**: this is what the main config and s4 are for. The cost is one
  process launch and model compile per phase, about 1-1.6 s each, so about 9 × 1.5 s per batch. Per-segment
  compute is about 0.5 s per encoder part (8 parts ≈ 4.2 s for a 30 s window) plus about 0.35 s of decoding.
- **Live, segment by segment**: use the `live` variant. Both models stay resident and a segment takes 4.5 s
  median (encoder 4.2 s + decoder 0.3 s). Peak 1204 MB, against 1609 MB for the GPU baseline. Phased loading
  per segment would mean reloading 8 parts for every segment; this was not measured.

## Rebuild

```bash
./export.sh 8      # (or 4) -> $ARENA/models/B-int8-split8; download only if Taccuino's copy differs (sha256)
```

The split runs under `flock $ARENA/heavy.lock` (a few seconds, about 400 MB RSS).

## Known limits

- The phased mode needs the whole batch up front, plus disk space for the hidden states: 7.3 MiB per clip
  (f32), deleted at the end.
- PHASE markers: `ready` comes once, after part 0 loads. During the 8 encoder passes the markers repeat
  `encoder`/`idle` for each clip, and `decoder` markers come only in the last phase.
- CPU numerics differ from the GPU references (the CPU baseline scores 6.7% WER on test).
