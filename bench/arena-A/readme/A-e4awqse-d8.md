# A-e4awqse-d8

What: whisper-large-v3-turbo with the encoder compressed by NNCF to INT4_SYM group 128, data-aware (AWQ + scale
estimation, 32 clips of bench/audio/calib, log-mel via transformers' WhisperFeatureExtractor), decoder INT8_ASYM
per-channel (NNCF data-free). Encoder conv layers stay INT8 (NNCF default). Runtime: stock WhisperPipeline on CPU
with the mmapped-page dropper (see A-int8-drop / log.md).

Model: `$ARENA/models/A-e4awqse-d8` (encoder 322 MiB, decoder 164 MiB).
Rebuild (6 min, ~6 GB RAM, under the lock):

    flock $ARENA/heavy.lock $ARENA/.venv/bin/python export.py --dst DIR --dec-mode int8 --enc-awq --enc-se --calib 32

Source: OpenVINO/whisper-large-v3-turbo-fp16-ov @ 0250c28d68c7c10d6b5cb39707e876c0c66ab6f8.

Expected (local, calib, screen.py): max RSS 946 MB, RTF ~0.45, WER 11.18% / CER 9.52% (no catastrophic segment;
calib was also used for the AWQ calibration, so the calib WER is slightly optimistic).
Verdict (hypothesis): likely FAILS the 7.7% quality gate - every INT4 encoder variant tried costs ~8 points of
"robust" WER vs int8. Submitted as the best memory/quality point of the INT4-encoder family.
