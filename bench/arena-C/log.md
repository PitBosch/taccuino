# Challenger C log - LiteASR low-rank encoder

All numbers are local orientation runs on calib/ (other jobs may have been queued; nothing official).
WER/CER = distance from the turbo int8 GPU references (bench/normalize.py). "30 clips" = first 30 of calib.list
(472 reference words; stock int8 on CPU scores 1.7% there). "full" = 122 clips; reported with all refs and
without the 2 refs where turbo itself looped (440 and 316 words).

## What was done (facts)

1. LiteASR (efeslab/LiteASR @ da5be85) inspected: compress.py needs CUDA, openai-whisper and the ESB datasets.
   Ported the algorithm to HF transformers on CPU (`lite_calib.py`): output activations of q/k/v/out/fc1/fc2 of every
   encoder layer, ORIGINAL model, PCA via streamed second moments (fp64) layer by layer, all 1500 frames of each
   calib clip (as LiteASR: the 30 s zero padding is included). Same k rule (smallest multiple of 16 keeping
   > thresh energy; dense when k > 0.5 d (attn) / 0.8 d (MLP)), same bias folding. 122 calib clips, 51 min,
   5.6 GB peak RSS. Ranks match the published lite-whisper-large-v3-turbo checkpoints (layer 0 at 0.99:0.999:
   32/32/48/32/352/320 vs published 32/32/48/32/352/304); sizes: 0.99:0.995 306M linear params (= "fast"),
   0.99:0.999 371M (= plain), 0.999:0.999 419M (= "acc").
2. Export: low-rank layers as two nn.Linear (MatMul transpose_b pattern), optimum-intel `export_from_model`
   (stateful decoder) -> WhisperPipeline loads it. Torch vs OV f32 encoder: rel. err 1.7e-4. Re-exported decoder
   gives transcripts identical to the stock decoder (15 clips).
3. Low-rank quality alone (FP16/FP32 IR, CPU, 30 clips):

| thresholds attn:mlp | encoder params | WER | CER |
|---|---|---|---|
| dense (stock int8 turbo, CPU) | 637M | 1.7% | 1.4% |
| 0.999:0.999 ("acc") | 427M | 17.0% | 12.6% |
| 0.9995:0.9995 | 460M | 14.8% | 11.9% |
| 1.0:0.999 (MLP only) | 513M | 23.1% | 18.6% |
| 0.999:1.0 (attention only) | 551M | 7.4% | 7.1% |
| 0.9999:0.9999 | 542M | 7.6% | 5.9% |

   Calibration weighting (acc thresholds, 15 clips): speech frames only -> catastrophic (333% WER, empty outputs);
   speech/padding 50/50 -> 21.9% (same as LiteASR's all-frames 21.1%). The padding frames must be represented.
4. Quantization of the 0.9999:0.9999 model (30 clips, CPU unless noted):
   - INT8_ASYM enc + dec: 74.5% with default plugin config (acc model) -> **CPU dynamic activation quantization**
     is the culprit: same model with `DYNAMIC_QUANTIZATION_GROUP_SIZE=0` 23.1% (acc) / **6.8% (0.9999)**. GPU with
     the same property: 7.2% (without it: garbage, 117% WER on the full calib for the acc model).
   - INT4_SYM gs128 enc (ADJUST fallback) + INT8 dec: 24.6% (DQ off), 27.5% (DQ on). INT4 ratio 0.5 (rest INT8):
     17.2%. Data-free INT4 is not viable on the low-rank encoder.
5. Memory (crun.py = run.py's run_once under a blocking flock; full calib, warm run; cold 3-file run similar):

| variant | peak total | enc phase | dec phase | load peak | WER all / no-loop | CER all / no-loop | RTF |
|---|---|---|---|---|---|---|---|
| main: WhisperPipeline CPU live, DQ off, A's drop/warmup/arenas/trim | 1182 | 1180 | 1182 | 1152 | 39.4% / 17.6% | 30.8% / 15.7% | 0.70 |
| s4-cpu: B's phased loop, encoder in 4 parts | 427 | 427 | 396 | 397 | 32.8% / 8.7% | 23.3% / 6.4% | 0.71 |
| phased-cpu: B's phased loop, whole encoder | 927 | 927 | 395 | 897 | 32.8% / 8.7% | 23.3% / 6.4% | 0.72 |
| gpu: WhisperPipeline GPU, DQ off (compile included: empty cache) | 2111 (RSS 1085 + GPU 1047) | 1778 | 1783 | 2111 | 22.5% / 15.7% | 20.4% / 14.7% | 0.82 |

   References with the same harness (other challengers' runs): A-int8-drop (stock int8, same WhisperPipeline
   knobs) 1193 MB, 9.4% / 12.9%; B s4 stock int8 459 MB; B-int8-s8-cpu 386 MB, 29.6% / 4.2%; B int8 twophase 968 MB.
   The WhisperPipeline main variant has one hallucination loop (224 words) that B's loop guard removes.

## Interpretation (hypotheses, not verified)

- LiteASR's ESB results (English, WER vs ground truth) do not transfer to "distance from turbo" on Italian
  meetings: at its "acc" setting the encoder drifts enough to change ~17% of the words.
- Live mode saves only 11 MB despite a 94 MiB smaller encoder IR: the peak is set at load / by plugin buffers;
  possibly DQ off changes kernel scratch buffers (a DQ-on memory run of the same model was not done since its
  output is garbage).
- In phased mode the gain is real but small (-32 MB at 4 parts, -41 MB whole encoder) and disappears at 8 parts,
  where B's decoder phase sets the peak (386 MB).

## Failures / dead ends

- First export with raw `x @ W` matmuls: worked in f32 but INT8 garbage (that was the DQ issue, found later).
- run.py `--wait` starved behind blocking flock waiters; switched to crun.py under `flock`.
- Calibration twice (51 + 65 min of lock time).

## Downloads

openai/whisper-large-v3-turbo @ 41f01f3f (model.safetensors 1.62 GB + configs); LiteASR source tarball (4 MB);
3 small config.json of efficient-speech/lite-whisper-large-v3-turbo{,-acc,-fast}. Total ~1.63 GB.
