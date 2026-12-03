"""Local orientation measurements with the arena's own sampler/scorer (bench/run.py run_once + score), for several
variants in one go. NOT official. Must be started under the heavy lock (it does not take it):

    flock $ARENA/heavy.lock python measure.py CANDIDATE_DIR VARIANT[,VARIANT...] [--limit N] [--set calib]

VARIANT "main" = the top-level cmd. Results (PRIVATE, hyps inside): $ARENA/results/B-local/<cand>-<variant>/<stamp>/
Prints aggregate numbers only.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys

ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
sys.path.insert(0, os.path.join(ARENA, "bench"))
import run as R  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seglat  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("variants")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--set", default="calib")
    ap.add_argument("--skip", type=int, default=0)
    a = ap.parse_args()
    ok, st = R.daemon_state()
    if not ok:
        sys.exit(f"daemon busy: {st}")
    cdir = os.path.abspath(a.cand)
    cfg = json.load(open(os.path.join(cdir, "candidate.json")))
    files = [l.strip() for l in open(os.path.join(R.BENCH, "audio", f"{a.set}.list")) if l.strip()]
    files = files[a.skip:a.skip + a.limit]
    ids = [os.path.splitext(os.path.basename(f))[0] for f in files]
    dur = sum(R.sf.info(f).duration for f in files)
    for v in a.variants.split(","):
        vc = dict(cfg)
        if v != "main":
            vc.update(cfg["variants"][v])
        python = vc.get("python", os.path.join(ARENA, ".venv/bin/python"))
        out = os.path.join(ARENA, "results", "B-local", f"{os.path.basename(cdir)}-{v}",
                           dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
        os.makedirs(out)
        lst = os.path.join(out, "list.txt")
        open(lst, "w").write("\n".join(files) + "\n")
        res = R.run_once(python, vc["cmd"], cdir, lst, os.path.join(out, "hyps.jsonl"), os.path.join(out, "warm.log"))
        res["audio_s"] = round(dur, 1)
        res["rtf"] = round(res["transcribe_s"] / dur, 3) if res.get("transcribe_s") else None
        try:
            res["score"] = R.score(os.path.join(out, "hyps.jsonl"), ids, os.path.join(R.BENCH, "refs", a.set), out)
        except Exception as e:  # noqa: BLE001
            res["score"] = str(e)
        json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
        sc = res["score"] if isinstance(res["score"], dict) else {}
        print(f"=== {v}: rc={res['returncode']} peak total {res['peak_total_mb']} rss {res['peak_rss_mb']} "
              f"gpu {res['peak_gpu_mb']} | load {res['load_peak_total_mb']} enc {res['encoder_peak_total_mb']} "
              f"dec {res['decoder_peak_total_mb']} | load_s {res['load_s']} rtf {res['rtf']} | "
              f"WER {sc.get('wer')} CER {sc.get('cer')} n={sc.get('segments')}", flush=True)
        seglat.main(out)
        subprocess.run(["grep", "-hE", "B-STATS|Traceback|Error", os.path.join(out, "warm.log")])


if __name__ == "__main__":
    main()
