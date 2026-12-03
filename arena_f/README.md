# F-acft-roll ("Turbo a misura") - STOPPED at step 0, NOT ready for official measurement

Idea (PARASSITA.md sections 2 and 4): MahmoudAshraf/acft-whisper-large-v3-turbo (ACFT fine-tune of turbo so the
encoder can take the real audio length), OpenVINO int8 weight-only, dynamic-length encoder, encoder split in layer
ranges rolled inside one live process, decoder resident.

**Result: the ACFT checkpoint loses ~14 points of WER vs turbo on Italian calib (18.3% vs 4.2% for stock turbo
through the same loop, both at the 30 s window; excl. catastrophic segments). The loss is in the checkpoint, not
in the export (PyTorch fp32 reference gives the same WER as the OV int8 IR) and it sits in the encoder (ACFT
encoder + stock turbo decoder is just as bad).** Per the plan's stop rule (> 2-3 points), work stopped before the
rolling configs were measured. See log.md for the numbers.

## Files
- `export.py` - rebuild from public sources (pinned revisions): ACFT checkpoint -> optimum-intel int8 (stateful
  decoder) -> generation_config.json from openai/whisper-large-v3-turbo -> dynamic encoder split in N parts.
  Run under `flock $ARENA/heavy.lock`.
- `dyn_encoder.py` - IR surgery: input `[?,128,?]`, positional embedding sliced to T at run time, the 128 literal
  `1500` reshapes set to -1; `split_dynamic()` cuts the dynamic encoder into layer-range IRs (B's cut points).
  Works on both the stock OpenVINO turbo IR and a fresh optimum export.
- `infer.py` - bench interface (live): `--enc-mode full|roll`, `--ctx dyn|30`, `--pad`, `--max-seg` (Taccuino's
  split_quiet), `--slots` (rolling: loader thread compiles part k+1 while part k runs), PHASE markers per file,
  B-common greedy loop with loop guard, PyDetok, FileDropper. The rolling path is implemented but was not run on calib.
- `whisper_ov_common.py` - copy of B-common.
- Models: `$ARENA/models/F-acft-src` (1.6 GB fp16), `F-acft-int8` (0.8 GB), `F-acft-int8-dyn8` (0.6 GB). They can be
  deleted.

Variants in candidate.json: main (roll, 8 parts), `full`, and the step-0 diagnostics (`acft-30`, `acft-dyn-noseg`,
`turbo-dyn`, `hyb-acftenc-30`, `hyb-acftenc-dyn`).
