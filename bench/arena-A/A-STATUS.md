# Challenger A status (extreme quantization, standard WhisperPipeline)

## Reusable INT4 turbo export (ready)

- `models/A-int4-gs128/` - whisper-large-v3-turbo, NNCF INT4_SYM group 128 data-free on encoder and decoder
  (NNCF defaults: encoder conv + decoder embedding/proj_out kept INT8_ASYM). encoder 322 MiB, decoder 116 MiB.
  Source: OpenVINO/whisper-large-v3-turbo-fp16-ov @ 0250c28d (hard-linked in `models/A-src-fp16/`).
  Rebuild: `candidates/A-int4-gs128/export.py --dst DIR` (12 s, ~1.9 GB RAM, under the lock). Other recipes:
  `export.py --help` (int8/int4/int3/int2/nf4/mxfp4, group size, ratio, AWQ / scale estimation / GPTQ on calib).

## Memory finding (fact, local, 5 calib clips, CPU)

On CPU the plugin repacks the FullyConnected weights into anonymous memory at the FIRST inference (lazy), while
the original mmapped .bin pages stay mapped -> weights counted twice in RSS (int4 model: 1360 MB peak).
`infer.py --drop-period 0.02` runs a thread that madvise(MADV_DONTNEED)s the read-only mappings of the model files:
same transcripts byte for byte, peak 966 MB. CACHE_DIR / ENABLE_MMAP=0 do not avoid the double copy.
Feel free to copy `candidates/A-int4-gs128/infer.py` (FileDropper class).

## Candidates

- `A-int4-gs128` - local calib run in progress.
