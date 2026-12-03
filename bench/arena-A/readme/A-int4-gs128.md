# A-int4-gs128 (reusable export, not recommended for ranking)

What: whisper-large-v3-turbo, NNCF INT4_SYM group 128 data-free on encoder and decoder (defaults keep the encoder
convs and the decoder embedding/proj_out INT8_ASYM). encoder 322 MiB, decoder 116 MiB. CPU, stock WhisperPipeline +
mmapped-page dropper.

Rebuild (12 s, ~1.9 GB RAM, under the lock): `export.py --dst DIR`.

Local run.py on calib: peak total 919 MB, RTF 0.44, WER 52.9% (3 catastrophic segments: one hallucination loop and
two early stops on the two looped references), 14.7% without them. FAILS quality: published early so other
challengers can reuse the INT4 IR; the decoder must not be INT4 data-free (it derails long outputs).
See log.md.
