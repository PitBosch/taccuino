"""Score existing hyps.jsonl files (calib) vs turbo refs and vs calib silver. Aggregates only.
    python rescore.py HYPS.jsonl [...]   ('refs' = the turbo calib refs themselves as hypotheses)"""
import json, os, sys, tempfile
ARENA = os.path.expanduser("~/.cache/taccuino-bench/arena")
sys.path.insert(0, os.path.join(ARENA, "bench"))
import run as R  # noqa: E402
ids = [os.path.splitext(os.path.basename(l.strip()))[0] for l in open(os.path.join(R.BENCH, "audio", "calib.list")) if l.strip()]
for h in sys.argv[1:]:
    if h == "refs":
        h = os.path.join(tempfile.mkdtemp(), "h.jsonl")
        with open(h, "w") as f:
            for i in ids:
                f.write(json.dumps({"id": i, "text": open(os.path.join(R.BENCH, "refs", "calib", i + ".txt")).read()}) + "\n")
    with tempfile.TemporaryDirectory() as d:
        t = R.score(h, ids, os.path.join(R.BENCH, "refs", "calib"), d)
        s = R.score(h, ids, os.path.join(ARENA, "results", "F-local", "silver_calib"), d)
    print(f"{h}: turbo WER {t['wer']:.4f} excl {t['wer_excl_catastrophic']} ({t['catastrophic_segments']}) CER {t['cer']:.4f} | silver WER {s['wer']:.4f} excl {s['wer_excl_catastrophic']} ({s['catastrophic_segments']}) | empty {t['empty_hyps']} missing {t['missing_hyps']}")
