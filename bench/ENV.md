# Benchmark environment

Venv: `$ARENA/.venv` (ARENA=~/.cache/taccuino-bench/arena), Python 3.12.3. Full freeze: `requirements.lock.txt`.
Do not install packages into it without telling the referee; a candidate that needs other packages declares its
own interpreter (`"python"` in candidate.json) and documents how it was built.

| package | version |
|---|---|
| openvino | 2026.4.1 (same as Taccuino's venv) |
| openvino-genai | 2026.4.1.0 |
| openvino-tokenizers | 2026.4.1.0 |
| optimum-intel | 2.3.0 (optimum 2.3.1) |
| nncf | 3.4.0 |
| transformers | 5.15.1 |
| torch | 2.15.0+cpu |
| huggingface_hub | 1.33.0 |
| numpy | 2.4.6 |
| psutil | 7.2.2 |
| jiwer | 4.0.0 |
| soundfile | 0.14.0 |
| num2words | 0.5.14 |

Recreate:

```bash
python3.12 -m venv $ARENA/.venv
$ARENA/.venv/bin/pip install "openvino==2026.4.1" "openvino-genai==2026.4.1.0" "openvino-tokenizers==2026.4.1.0" \
    "nncf==3.4.0" psutil jiwer soundfile numpy num2words
$ARENA/.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu torch "optimum-intel[openvino]"
# or exactly: pip install -r requirements.lock.txt (with the torch CPU index)
```

Machine: ThinkPad L14 Gen 2, Intel Core i5-1145G7 (4 cores / 8 threads), Intel Iris Xe iGPU (i915 driver,
intel-opencl-icd 23.43.27642.40), 15 GB RAM, Ubuntu 24.04.5, kernel 7.0.0-44-generic.
The Taccuino daemon runs on the same machine (profile `xe`, Whisper turbo int8 on the GPU); measurements are taken
only while it is idle (see run.py).
