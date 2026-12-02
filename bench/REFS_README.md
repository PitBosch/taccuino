# References (PRIVATE directory: never commit or share its contents)

- `<id>.txt` - **the reference used for WER/CER on test/**. Provisional: the output of whisper-large-v3-turbo
  int8 as Taccuino runs it (profile xe: OpenVINO/whisper-large-v3-turbo-int8-ov, GPU, greedy, language it).
  Decision of the user: turbo IS the benchmark, so WER = distance from turbo. The original plan (references
  from openai/whisper-large-v3 FP16, beam 5) was dropped; its download was stopped.
  Exception: where turbo fell into a repetition loop (>= 8 identical words in a row or > 6 words/s) the
  transcript.json text is used instead (ids in `SUBSTITUTED.txt`), so a candidate without the loop is not
  charged hundreds of errors; the baseline pays for its loop there.
- `turbo/hyps.jsonl` - raw turbo output that generated them (`bench/make_refs.py transcribe`).
- `silver/<id>.txt` - transcript.json text of the same segment (live ASR corrected by Haiku). Informative
  "WER vs silver" only. It comes from the same family of model (or Parakeet, for some later sessions), plus
  Haiku's corrections, which can fix names but also paraphrase.
- `TO_REVIEW.md` - segments where turbo and transcript.json disagree, or that look like hallucinations or are
  empty, side by side. Correct `<id>.txt` by listening to `../audio/test/<id>.wav`, then add the id to
  `CORRECTED.txt` (never overwritten by make_refs.py). After corrections, the referee runs
  `run.py --rescore` (all leaderboard rows are re-scored, no new measurement needed).
- `calib/<id>.txt` - turbo output on calib/, unreviewed, for the challengers' orientation.
