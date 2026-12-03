# D-cpu-exact (challenger D)

CPU only. Encoder layers streamed from the original int8 IR (exact weights, f32 decompression per call), stateful decoder resident on the CPU, mmap-ed IR pages dropped once the plugin has its own copy, repetition guard.

Model: OpenVINO/whisper-large-v3-turbo-int8-ov (rev b568445dd5dc8c695bde596f8acbb4694fd6ba64), the benchmark model,
read in place from Taccuino's install. Code and details: `../D-common/` (README.md, log.md). `cmd` runs
`../D-common/infer.py`; `export.sh` rebuilds `../D-common/models/` (mel filters, zp128 encoder) under the lock.

Expected (local calib, 122 files, orientation): peak total 697 (warm) / 675 (cold, 3 files) MB, RTF 0.818.

Known limits: the 500 MB target is not reached (GPU runtime alone ~380 MB RSS; CPU encoder activations ~250 MB +
decoder ~230 MB). On calib, 2 references are themselves turbo repetition loops (440 and 316 words): the repetition
guard cuts such loops, so the plain calib WER looks high; see log.md.
