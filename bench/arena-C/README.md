# C-lr9999-e8d8 - LiteASR low-rank encoder (challenger C)

whisper-large-v3-turbo with the encoder compressed by **LiteASR** (github.com/efeslab/LiteASR @ da5be85, PCA of
the encoder linears' output activations, no training), calibrated on `bench/audio/calib/` only, then NNCF
INT8_ASYM per-channel weights (encoder and decoder), run with OpenVINO.

- Thresholds `0.9999:0.9999` (attention:MLP energy kept). Encoder 637M -> 542M parameters (-15%);
  encoder IR 521 MiB vs 615 MiB for the stock int8 encoder. Decoder: stock architecture re-exported (int8, 165 MiB),
  its output is identical to the stock decoder (checked: same transcripts on 15 clips).
- **Must run with `DYNAMIC_QUANTIZATION_GROUP_SIZE=0`** (CPU and GPU): the plugins' default dynamic activation
  quantization for weight-compressed FullyConnected layers destroys the low-rank encoder (WER 74% on CPU, garbage
  on GPU); with it off: 6.8% (CPU) / 7.2% (GPU) on the first 30 calib clips.

## Variants (candidate.json)

| variant | what | local peak total (calib 122) | WER all / without the 2 turbo-loop refs |
|---|---|---|---|
| (main) | WhisperPipeline CPU, both models resident (live-capable), A's page dropping | 1182 MB | 39.4% / 17.6% |
| `s4-cpu` | B's phased loop, encoder split in 4 parts, CPU | 427 MB | 32.8% / 8.7% |
| `phased-cpu` | B's phased loop, whole encoder in one phase, CPU | 927 MB | 32.8% / 8.7% |
| `gpu` | WhisperPipeline on the iGPU (DQ off: RTF 0.82) | 2111 MB incl. compile, ~1780 steady | 22.5% / 15.7% |

Same-harness references on calib (others' runs): stock int8 CPU WhisperPipeline (A-int8-drop) 1193 MB, 9.4% / 12.9%;
B s4 (stock int8 split 4) 459 MB; B-int8-s8-cpu 386 MB, 29.6% / 4.2%.

**Verdict: not recommended, not expected to pass the gate.** The low-rank encoder costs ~4.5 WER points vs the
same loop with stock int8 weights (8.7% vs ~4.2% without the loop refs, B's loop) for 30-40 MB less peak; in
live mode the saving almost disappears (1182 vs 1193 MB). INT4 on top of the low-rank encoder fails (17-27%).
Measure officially only if the referee wants the data point (`s4-cpu` is the most competitive variant).

## Rebuild

`flock ~/.cache/taccuino-bench/arena/heavy.lock bash export.sh` (see the header: downloads
openai/whisper-large-v3-turbo @ 41f01f3f, 1.6 GB; calibration ~50 min, 5.6 GB RAM; build+quantize ~5 min).
Scripts: `lite_calib.py` (LiteASR calibration, HF/CPU port with streamed covariance), `lite_build.py`
(factorisation + optimum-intel export, FP16 IR), `quantize.py` (NNCF), `export_split.py` (copy of B's).
Inference: `infer.py` (copy of A's, + `--prop`), `infer_phased.py` + `whisper_ov_common.py` (copy of B-common,
+ `--prop`). Tools: `screen.py` (quality-only screening on calib), `crun.py` (copy of D's drun.py, + `--variant`),
`rescore.py` (WER with/without the loop refs).

## Known limits

- Phased variants are batch only (B's design). The main variant is live-capable but saves almost nothing.
- Uses Taccuino's installed tokenizer/detokenizer IR (`~/.local/share/taccuino/models/whisper-large-v3-turbo-int8-ov`).
