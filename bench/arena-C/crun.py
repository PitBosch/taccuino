"""Orientation runner (copied from challenger D drun.py, + --variant): the same run_once()/score()/evict() as bench/run.py, but meant to be started
under a BLOCKING `flock heavy.lock` (run.py polls the lock non-blockingly every 30 s and starves behind flock
waiters). Not official. Writes into results/<name>/D-<stamp>/.

    flock $ARENA/heavy.lock $ARENA/.venv/bin/python drun.py CANDIDATE_DIR [--limit N] [--cold N]
"""
import argparse, datetime as dt, json, os, sys
import soundfile as sf
ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
sys.path.insert(0, os.path.join(ARENA, "bench"))
import run as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("candidate"); ap.add_argument("--limit", type=int); ap.add_argument("--cold", type=int, default=0)
ap.add_argument("--set", default="calib")
ap.add_argument("--variant")
a = ap.parse_args()
idle, txt = R.daemon_state()
if not idle:
    sys.exit("daemon busy: " + txt)
cdir = os.path.abspath(a.candidate)
cfg = json.load(open(os.path.join(cdir, "candidate.json")))
if a.variant:
    v = cfg["variants"][a.variant]; cfg = {**cfg, **v, "name": cfg["name"] + "-" + a.variant}
python = os.path.expanduser(cfg.get("python", os.path.join(ARENA, ".venv", "bin", "python")))
out = os.path.join(ARENA, "results", cfg["name"], "C-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
os.makedirs(out, exist_ok=True)
files = [l.strip() for l in open(os.path.join(ARENA, "bench", "audio", f"{a.set}.list")) if l.strip()][:a.limit]
ids = [os.path.splitext(os.path.basename(f))[0] for f in files]
audio_s = sum(sf.info(f).duration for f in files)
res = {"name": cfg["name"], "n_files": len(files), "audio_s": round(audio_s, 1)}
if a.cold:
    lst = os.path.join(out, "cold.list"); open(lst, "w").write("\n".join(files[:a.cold]) + "\n")
    res["cold_residency"] = R.evict(R.model_files(cdir, cfg.get("model_paths", [])))
    res["cold"] = R.run_once(python, cfg["cmd"], cdir, lst, os.path.join(out, "cold_hyps.jsonl"), os.path.join(out, "cold.log"))
lst = os.path.join(out, "warm.list"); open(lst, "w").write("\n".join(files) + "\n")
w = R.run_once(python, cfg["cmd"], cdir, lst, os.path.join(out, "hyps.jsonl"), os.path.join(out, "warm.log"))
res["warm"] = w
res["rtf"] = round(w["transcribe_s"] / audio_s, 3) if w["transcribe_s"] else None
refdir = os.path.join(ARENA, "bench", "refs", a.set)
res["score"] = R.score(os.path.join(out, "hyps.jsonl"), ids, refdir, out)
json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
keys = ("peak_total_mb", "peak_rss_mb", "peak_gpu_mb", "load_peak_total_mb", "encoder_peak_total_mb",
        "decoder_peak_total_mb", "load_s", "returncode")
print(json.dumps({"out": out, "warm": {k: w[k] for k in keys},
                  "cold": {k: res["cold"][k] for k in keys} if a.cold else None,
                  "rtf": res["rtf"], "wer": res["score"]["wer"], "cer": res["score"]["cer"]}))
