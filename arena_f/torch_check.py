"""Export sanity check: ACFT turbo in PyTorch (fp32, transformers generate, greedy, it/transcribe, 30 s window) on
the first N calib clips; writes hyps (PRIVATE) and prints WER vs turbo for torch and for an OV hyps file on the
same clips. Run under the heavy lock.
    flock $ARENA/heavy.lock python torch_check.py OV_HYPS.jsonl [--n 30]"""
import argparse, json, os, sys, tempfile
import numpy as np, soundfile as sf, torch
ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
sys.path.insert(0, os.path.join(ARENA, "bench"))
import run as R  # noqa: E402
from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("ov"); ap.add_argument("--n", type=int, default=30)
ap.add_argument("--src", default=os.path.join(ARENA, "models", "F-acft-src")); a = ap.parse_args()
torch.set_num_threads(8)
files = [l.strip() for l in open(os.path.join(R.BENCH, "audio", "calib.list")) if l.strip()][:a.n]
ids = [os.path.splitext(os.path.basename(f))[0] for f in files]
fe = WhisperFeatureExtractor(feature_size=128)
m = WhisperForConditionalGeneration.from_pretrained(a.src, torch_dtype=torch.float32).eval()
gen = os.path.join(ARENA, "models", "F-acft-int8", "generation_config.json")
from transformers import GenerationConfig  # noqa: E402
m.generation_config = GenerationConfig.from_pretrained(os.path.dirname(gen))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from whisper_ov_common import PyDetok  # noqa: E402
tok = PyDetok(os.path.join(ARENA, "models", "F-acft-int8"))
out = os.path.join(ARENA, "results", "F-local", "torch_check"); os.makedirs(out, exist_ok=True)
hp = os.path.join(out, "hyps.jsonl")
with open(hp, "w") as f, torch.inference_mode():
    for i, p in zip(ids, files):
        x, sr = sf.read(p, dtype="float32")
        feats = torch.from_numpy(fe(x, sampling_rate=16000, return_tensors="np").input_features)
        ids_ = m.generate(feats, language="it", task="transcribe", num_beams=1, do_sample=False, max_new_tokens=440)
        f.write(json.dumps({"id": i, "text": tok([t for t in ids_[0].tolist()])}, ensure_ascii=False) + "\n")
ovsub = os.path.join(out, "ov_sub.jsonl")
with open(ovsub, "w") as f:
    for l in open(a.ov):
        if json.loads(l)["id"] in ids:
            f.write(l)
for name, h in (("torch", hp), ("ov", ovsub)):
    with tempfile.TemporaryDirectory() as d:
        s = R.score(h, ids, os.path.join(R.BENCH, "refs", "calib"), d)
    print(f"{name}: WER vs turbo {s['wer']} excl {s['wer_excl_catastrophic']} ({s['catastrophic_segments']}) sub/del/ins {s['sub']}/{s['del']}/{s['ins']}", flush=True)
