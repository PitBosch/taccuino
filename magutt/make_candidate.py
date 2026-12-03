"""Write an arena candidate dir for Parakeet ggml models: candidate.json + infer.py (a copy of parakeet_ggml_infer.py).

    python make_candidate.py --dir CAND_DIR --name NAME --model MODEL.bin --notes "..." \
        [--variant NAME=MODEL.bin=NOTES ...]
"""
import argparse
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--notes", default="")
    ap.add_argument("--threads", default="4")
    ap.add_argument("--variant", action="append", default=[], help="NAME=MODEL=NOTES")
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    shutil.copy(os.path.join(HERE, "parakeet_ggml_infer.py"), os.path.join(a.dir, "infer.py"))

    def absm(m):
        return os.path.abspath(os.path.expanduser(m))

    model = absm(a.model)
    cfg = {"name": a.name, "author": "magutt", "notes": a.notes,
           "cmd": ["infer.py", "--model", model, "--threads", a.threads],
           "model_paths": [model], "mode": "live", "variants": {}}
    for v in a.variant:
        name, m, notes = v.split("=", 2)
        cfg["variants"][name] = {"cmd": ["infer.py", "--model", absm(m), "--threads", a.threads],
                                 "model_paths": [absm(m)], "notes": notes}
    if not cfg["variants"]:
        del cfg["variants"]
    with open(os.path.join(a.dir, "candidate.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    print(json.dumps(cfg, indent=1))


if __name__ == "__main__":
    main()
