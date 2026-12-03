# Challenger A status (extreme quantization, standard WhisperPipeline) - DONE

Full details: any `candidates/A-*/log.md`. All numbers local (calib), not official.

## Candidates

| candidate | what | local peak MB | calib WER (excl. catastrophic) | ready? |
|---|---|---|---|---|
| A-int8-drop | turbo int8 exact (Taccuino model), CPU, stock pipeline + mmapped-page dropper | 1193 (drun.py) | 9.44% (2.52%) = same transcripts as stock CPU | yes - most likely to pass the gate |
| A-e4awqse-d8 | enc INT4 gs128 AWQ+SE (calib), dec INT8, CPU + dropper | 946 (maxRSS) | 11.18% (11.18%) | yes - likely fails the gate |
| A-int4-gs128 | enc+dec INT4 data-free, CPU + dropper | 919 (run.py) | 52.88% (14.68%) | reusable IR only, fails quality |

## Reusable pieces

- `models/A-int4-gs128/` (INT4 data-free), `models/A-e4awqse-d8/` (encoder INT4 AWQ+SE, decoder INT8),
  `models/A-e4-d8/`, `models/A-e8-d4/`, `models/A-e4r70-d8/`, `models/A-e4g64-d8/` (see log.md for scores).
- `infer.py` FileDropper: on CPU the plugin repacks the weights at the first inference and the mmapped .bin
  pages stay in RSS (weights counted twice). madvise(MADV_DONTNEED) on the read-only model mappings every 20 ms
  removes the second copy with identical output: turbo int8 CPU 2029 MB (official stock) -> 1193 MB (local).
- `export.py` (NNCF int8/int4/int3/int2/nf4/mxfp4, gs, ratio, AWQ/SE/GPTQ on calib only).

## Negative results

- INT3/INT2: the OpenVINO 2026.4 CPU plugin decompresses u3 weights to f32 at compile (5.6 GB RSS), output garbage.
- Any INT4 encoder: ~+8-10 points of robust WER vs int8; DYNAMIC_QUANTIZATION_GROUP_SIZE=0 does not fix it.
- CPU_RUNTIME_CACHE_CAPACITY=0: +514 MB. KV_CACHE_PRECISION=u8, fewer threads, CACHE_DIR, ENABLE_MMAP=0: no gain.
