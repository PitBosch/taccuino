# A-int8-drop

What: whisper-large-v3-turbo int8 exactly as Taccuino's `xe` profile ships it (OpenVINO/whisper-large-v3-turbo-int8-ov,
used read-only in place), stock `openvino_genai.WhisperPipeline` on **CPU**, greedy, language forced `<|it|>`.
The only change vs the referee's `baseline-xe-turbo-int8-cpu`: `infer.py` runs a thread that madvise(MADV_DONTNEED)s
the read-only mmapped model files every 20 ms (`--drop-period 0.02`), plus a warm-up inference on 1 s of silence
before `PHASE ready`, mallopt(M_ARENA_MAX=1) and malloc_trim after each file.

Why it works: the CPU plugin repacks the FullyConnected weights into its own buffers at the first inference; the
original mmapped .bin pages stay mapped and count in RSS a second time. Dropping them from the page tables keeps
the data in the page cache (not RSS) and any later access just re-faults it. Weights are not changed, so the
numerics are those of turbo int8 on CPU (calib: WER identical to the stock CPU pipeline run, 9.44%, of which 195
errors are one turbo-int8-CPU loop; 2.52% without it).

Expected (local, drun.py, calib): peak total 1193 MB (RSS only, GPU 0), load 5.6-6.4 s, RTF 0.47.
Official stock CPU baseline for comparison: 2029 MB.

Rebuild: nothing to export (prebuilt OpenVINO model). Variant `nodrop` = same script without the dropper.
Limits: CPU only; RTF ~0.47 on 4 cores. The dropper is Linux-specific (madvise via ctypes, /proc/self/maps).
See log.md for all measurements.
