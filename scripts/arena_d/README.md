# Challenger D: Whisper large-v3-turbo int8 (OpenVINO) with the encoder layer weights streamed from disk

Shared code for the `D-*` candidates. Model: `OpenVINO/whisper-large-v3-turbo-int8-ov` (the benchmark model itself),
revision b568445dd5dc8c695bde596f8acbb4694fd6ba64, used read-only from Taccuino's install path.

## How it works (`dstream.py`)

- **Encoder**: the conv stem + positional embedding and the final layer norm are two small resident models. ONE encoder
  layer is compiled with its per-layer constants (int8 weights, zero points, scales, biases, layer-norm parameters)
  as Parameters and is run 32 times. Each layer's weights (18.8 MB) are read with `preadv()` from
  `openvino_encoder_model.bin` into 2 buffers by a thread while the device computes the previous layer (on the GPU
  the buffers are USM host tensors and the hidden state stays on the device: 2 requests in ping-pong).
- **zp128 variant** (`--post-scale`): the GPU only uses its int8 kernel (`FullyConnectedCompressed`) when the zero
  points AND the scales are Constants. `export.py --zp128` requantizes every encoder-layer matrix per row to zero
  point 128 (step max|W|/127, from W = s(q - z) of the original), so the zero points are equal in every layer; the
  per-row scale becomes a Constant (min over the layers) and a small resident Parameter (s / c, 1.6 MB in total)
  multiplies the MatMul output. Without it ("exact") the weights are decompressed to f16/f32 each call: 2x slower.
- **Decoder**: the stock stateful `openvino_decoder_model`, resident, own greedy loop: prefix
  `<|startoftranscript|><|it|><|transcribe|><|notimestamps|>`, `suppress_tokens` always and `begin_suppress_tokens`
  at the first step (from generation_config.json, as WhisperPipeline does), stop at `<|endoftext|>` or 448 tokens.
- **Features**: Whisper 128-bin log-mel in numpy (max abs diff 2.4e-6 vs transformers' WhisperFeatureExtractor);
  mel filters precomputed by `export.py`. **Detokenizer**: vocab.json byte-level BPE in pure Python.
  No torch / transformers at inference time.

## Rebuild

```bash
cd $ARENA/candidates/D-common
flock $ARENA/heavy.lock $ARENA/.venv/bin/python export.py models --zp128   # mel_filters.npy + encoder_zp128/
```

No calibration data. The decoder, tokenizer files and (exact variants) the encoder are read from the original model
directory.

## Candidates

| dir | encoder | decoder | notes |
|---|---|---|---|
| `D-gpu-zp128` | GPU, streamed, zp128 + post-scale | GPU | fastest D |
| `D-gpu-exact` | GPU, streamed, original weights | GPU | exact numerics, encoder ~2x slower |
| `D-cpu-exact` | CPU, streamed, original weights | CPU | no GPU runtime (~380 MB RSS saved), RTF ~0.7 |

Numbers: see `log.md` in this directory and in each candidate dir.

## Known limits

- The GPU runtime alone (OpenVINO GPU plugin + Intel compute runtime) costs ~375-380 MB RSS (measured with a single
  1280x1280 MatMul model, with or without a compile cache): the GPU candidates cannot reach 500 MB.
- Every call encodes a full 30 s window (Whisper); the CPU encoder takes ~7.8 s per call on this i5-1145G7.
- The streamed `.bin` is read once per call (645 MB): from the page cache when there is free RAM, otherwise from the
  SSD.
