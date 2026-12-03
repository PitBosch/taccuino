"""Measure one candidate in a separate process: memory (RSS + GPU), load time (cold/warm), RTF, WER, CER.

    python bench/run.py CANDIDATE_DIR [--variant NAME] [--set test] [--official] [--wait]

CANDIDATE_DIR holds candidate.json (see CHALLENGERS.md):

    {"name": "a-int4", "author": "A", "notes": "...",
     "python": "/abs/path/to/python",            # optional, default: $ARENA/.venv/bin/python
     "cmd": ["infer.py", "--device", "GPU"],     # relative to CANDIDATE_DIR; run.py appends --audio-list/--out
     "model_paths": ["model/", "ov_cache/"],     # files evicted from the page cache for the cold run
     "cache_paths": ["ov_cache/"],               # compile caches: DELETED before the first-start run
     "variants": {"cpu": {"cmd": ["infer.py", "--device", "CPU"], "notes": "..."}}}

The inference process must
  * write one JSON line per input file to --out: {"id": "<file stem>", "text": "..."} (flushed as it goes);
  * print on stderr (one per line, flushed):
        PHASE ready          after the model is loaded/compiled, before the first file (mandatory)
        PHASE encoder        before running the encoder on a file   (optional, per file)
        PHASE decoder        when decoding starts for that file     (optional, per file)
        PHASE idle           after a file is done                   (optional)
        GPUMEM <MiB>         in-process GPU memory, e.g. sum of GPU_MEMORY_STATISTICS (optional, informative)

What is measured (all by the harness, outside the candidate):
  * RSS: psutil, every 50 ms, sum over the candidate process and all its children (the /usr/bin/time wrapper
    excluded), plus /usr/bin/time -v "Maximum resident set size" as a cross-check (that one is per-process max).
  * GPU memory: on the Iris Xe iGPU, GPU buffers live in system RAM but are NOT in RSS. Sampled every 50 ms from
    /proc/<pid>/fdinfo of each DRM fd (i915 "drm-resident-system0", de-duplicated by drm-client-id).
  * total = RSS + GPU memory at the same sample; the official ranking metric is its PEAK.
  * phase peaks: samples are attributed to the last PHASE marker seen (load = start..ready).
  * MemAvailable drop (baseline before launch minus minimum during the run): a system-wide sanity check, noisy.
  * load time: launch -> "PHASE ready". Cold: before launch every file under model_paths is evicted from the page
    cache with posix_fadvise(DONTNEED) (no root needed; pages mapped by another process stay, so residency is
    checked with mincore(2) and reported). Kernel GPU caches / cl_cache are not touched. Warm: the run after.
  * RTF = (process end - ready) / total audio seconds, on the warm full run.
  * WER/CER: corpus-level, on bench/normalize.py output, against bench/refs/<id>.txt (empty refs skipped);
    also, informative only, against bench/refs/silver/<id>.txt (the Haiku-corrected live transcript).

Order of a measurement: (1) first-start run, if candidate.json has cache_paths: caches deleted, files evicted,
1 file -> compile time and compile peak; (2) cold run on the first --cold-files files (caches present, files
evicted from the page cache); (3) warm run on the whole set. Ranking memory peaks are the max over the cold
and warm runs; the first-start (compile) peaks are reported on their own. Results: $ARENA/results/<name>[-variant]/<stamp>/ and,
with --official, a row in $ARENA/LEADERBOARD.md (regenerated from results/*/latest.json).
"""
import argparse
import csv
import datetime as dt
import fcntl
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import psutil
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from langid import is_italian  # noqa: E402
from normalize import normalize  # noqa: E402

ARENA = os.environ.get("ARENA", os.path.expanduser("~/.cache/taccuino-bench/arena"))
BENCH = os.path.join(ARENA, "bench")
LOCK = os.path.join(ARENA, "heavy.lock")
TACCUINO = os.path.expanduser("~/taccuino/.venv/bin/taccuino")
MB = 2 ** 20


# ---------------------------------------------------------------- machine state

def daemon_state() -> tuple[bool, str]:
    """(idle, status text). Idle = not recording, nothing processing, nobody using the mic."""
    try:
        out = subprocess.run([TACCUINO, "status"], capture_output=True, text=True, timeout=60).stdout
    except Exception as e:  # noqa: BLE001
        return False, f"status failed: {e}"
    if "not running" in out:
        return True, out.strip()
    idle = "listening, no meeting" in out and "processing:" not in out and "used by: nobody" in out
    return idle, out.strip()


def take_lock(wait: bool, timeout_s: float = 3 * 3600):
    """Non-blocking try; with wait, a BLOCKING flock (queued fairly with the other `flock` waiters, unlike
    polling, which starves behind them) interrupted by SIGALRM after timeout_s."""
    import signal
    f = open(LOCK, "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except BlockingIOError:
        if not wait:
            sys.exit(f"REFUSED: another heavy job holds {LOCK}")
    print(f"waiting for heavy.lock (blocking, timeout {timeout_s/60:.0f} min) ...", flush=True)

    def _alarm(*_):
        raise TimeoutError

    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(max(1, int(timeout_s)))
    try:
        fcntl.flock(f, fcntl.LOCK_EX)
    except TimeoutError:
        sys.exit(f"REFUSED: heavy.lock still held after {timeout_s/60:.0f} min")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    return f


def power_state() -> dict:
    """AC adapter, ACPI platform profile and CPU clock: timing is only valid on AC, not in low-power mode."""
    ac = None
    for f in glob.glob("/sys/class/power_supply/*/online"):
        try:
            if "AC" in f or "ADP" in f or open(os.path.join(os.path.dirname(f), "type")).read().strip() == "Mains":
                ac = (ac or False) or open(f).read().strip() == "1"
        except OSError:
            pass
    try:
        profile = open("/sys/firmware/acpi/platform_profile").read().strip()
    except OSError:
        profile = None
    mhz = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
    return {"ac_online": ac, "platform_profile": profile,
            "cpu_mhz_mean": round(sum(mhz) / len(mhz)) if mhz else None}


MIN_LOADED_MHZ = 2000   # i5-1145G7: base 2.6 GHz; under the battery/charging cap it sat at ~1.1-1.2 GHz


def cpu_mhz() -> float:
    v = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
    return sum(v) / len(v) if v else 0.0


def cpu_probe(seconds: float = 5.0) -> float:
    """Mean CPU clock while 4 threads multiply matrices for `seconds` (numpy releases the GIL): catches power
    caps that only show under load (AC online and profile 'balanced' were not enough on this laptop)."""
    import numpy as np
    stop = threading.Event()

    def burn():
        a = np.random.rand(300, 300)
        while not stop.is_set():
            a @ a
    th = [threading.Thread(target=burn, daemon=True) for _ in range(4)]
    for t in th:
        t.start()
    time.sleep(seconds * 0.5)
    vals = []
    end = time.time() + seconds * 0.5
    while time.time() < end:
        vals.append(cpu_mhz())
        time.sleep(0.25)
    stop.set()
    for t in th:
        t.join()
    return round(sum(vals) / len(vals)) if vals else 0


def power_ok(p: dict) -> bool:
    return p["ac_online"] is not False and p["platform_profile"] not in ("low-power", "quiet")


def wait_idle(wait: bool) -> list[str]:
    notes = []
    while True:
        pw = power_state()
        if not power_ok(pw):
            if not wait:
                sys.exit(f"REFUSED: on battery or low-power profile: {pw}")
            msg = f"{dt.datetime.now():%H:%M} power not OK, waiting: {pw}"
            print(msg, flush=True)
            notes.append(msg)
            time.sleep(60)
            continue
        mhz = cpu_probe()
        if mhz < MIN_LOADED_MHZ:
            if not wait:
                sys.exit(f"REFUSED: CPU capped under load ({mhz} MHz < {MIN_LOADED_MHZ})")
            msg = f"{dt.datetime.now():%H:%M} CPU capped under load ({mhz} MHz), waiting"
            print(msg, flush=True)
            notes.append(msg)
            time.sleep(120)
            continue
        idle, txt = daemon_state()
        if idle:
            return notes
        if not wait:
            sys.exit(f"REFUSED: Taccuino daemon busy:\n{txt}")
        msg = f"{dt.datetime.now():%H:%M} daemon busy, waiting: {txt.splitlines()[0]}"
        print(msg, flush=True)
        notes.append(msg)
        time.sleep(60)


# ---------------------------------------------------------------- memory sampling

def _unit(v: list[str]) -> float:
    n = float(v[0])
    return n * {"KiB": 1024, "MiB": MB, "GiB": 2 ** 30, "kB": 1024}.get(v[1] if len(v) > 1 else "", 1)


def gpu_bytes(pids) -> int:
    seen, total = set(), 0
    for pid in pids:
        for fd in glob.glob(f"/proc/{pid}/fdinfo/*"):
            try:
                txt = open(fd).read()
            except OSError:
                continue
            if "drm-client-id" not in txt:
                continue
            cid = re.search(r"drm-client-id:\s*(\d+)", txt)[1]
            if cid in seen:
                continue
            seen.add(cid)
            for line in txt.splitlines():
                if line.startswith("drm-resident-system0:"):
                    total += _unit(line.split(":", 1)[1].split())
    return int(total)


def mem_available() -> int:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


class Sampler(threading.Thread):
    def __init__(self, root: psutil.Process, exclude: int, period=0.05):
        super().__init__(daemon=True)
        self.root, self.exclude, self.period = root, exclude, period
        self.phase = "load"
        self.samples = []          # (t, phase, rss, gpu)
        self.min_avail = mem_available()
        self.mhz = []
        self.stop = threading.Event()
        self.t0 = time.monotonic()

    def run(self):
        while not self.stop.is_set():
            try:
                procs = [self.root] + self.root.children(recursive=True)
            except psutil.NoSuchProcess:
                break
            rss, pids = 0, []
            for p in procs:
                if p.pid == self.exclude:
                    continue
                try:
                    rss += p.memory_info().rss
                    pids.append(p.pid)
                except psutil.Error:
                    pass
            if pids:
                self.samples.append((time.monotonic() - self.t0, self.phase, rss, gpu_bytes(pids)))
            self.min_avail = min(self.min_avail, mem_available())
            if len(self.samples) % 20 == 0:
                self.mhz.append(cpu_mhz())
            time.sleep(self.period)


# ---------------------------------------------------------------- page cache

def model_files(cdir: str, paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        p = os.path.expanduser(p)
        p = p if os.path.isabs(p) else os.path.join(cdir, p)
        if os.path.isfile(p):
            out.append(p)
        for root, _, files in os.walk(p):
            out += [os.path.join(root, f) for f in files]
    return out


def evict(files: list[str]) -> dict:
    for f in files:
        try:
            fd = os.open(f, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass
    return residency(files)


def _resident_bytes(path: str) -> tuple[int, int]:
    """(size, bytes in page cache) via mmap + mincore(2); no root needed."""
    import ctypes
    import mmap
    size = os.path.getsize(path)
    if size == 0:
        return 0, 0
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    page = mmap.PAGESIZE
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            return size, 0
        vec = ctypes.create_string_buffer((size + page - 1) // page)
        libc.mincore(ctypes.c_void_p(addr), size, vec)
        libc.munmap(ctypes.c_void_p(addr), size)
        return size, sum(b & 1 for b in vec.raw) * page
    finally:
        os.close(fd)


def residency(files: list[str]) -> dict:
    """How much of the model files is in the page cache."""
    total = cached = 0
    for f in files:
        try:
            s, c = _resident_bytes(f)
        except OSError:
            continue
        total += s
        cached += min(c, s)
    return {"files": len(files), "size_mb": round(total / MB), "resident_mb": round(cached / MB)}


# ---------------------------------------------------------------- one process run

def run_once(python, cmd, cdir, audio_list, out_jsonl, log_path) -> dict:
    timef = out_jsonl + ".time"
    argv = ["/usr/bin/time", "-v", "-o", timef, python, *cmd, "--audio-list", audio_list, "--out", out_jsonl]
    avail0 = mem_available()
    t0 = time.monotonic()
    p = subprocess.Popen(argv, cwd=cdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    proc = psutil.Process(p.pid)
    s = Sampler(proc, exclude=p.pid)
    s.t0 = t0
    s.start()
    marks, gpumem = [], []
    with open(log_path, "w", encoding="utf-8") as log:
        for line in p.stdout:
            now = time.monotonic() - t0
            log.write(f"{now:9.3f} {line}")
            m = re.match(r"^PHASE (\w+)", line.strip())
            if m:
                s.phase = m[1] if m[1] != "ready" else "ready"
                marks.append((now, m[1]))
            m = re.match(r"^GPUMEM ([\d.]+)", line.strip())
            if m:
                gpumem.append(float(m[1]))
    rc = p.wait()
    end = time.monotonic() - t0
    s.stop.set()
    s.join()
    maxrss_time = None
    try:
        for line in open(timef):
            if "Maximum resident set size" in line:
                maxrss_time = int(line.split(":")[1]) * 1024
    except OSError:
        pass
    ready = next((t for t, m in marks if m == "ready"), None)
    lat, start = [], None   # per-segment latency: PHASE encoder -> next PHASE idle
    for t, m in marks:
        if m == "encoder":
            start = t
        elif m == "idle" and start is not None:
            lat.append(t - start)
            start = None
    lat.sort()

    def peak(sel, key):
        vals = [key(x) for x in s.samples if sel(x)]
        return max(vals) if vals else None
    tot = lambda x: x[2] + x[3]  # noqa: E731
    res = {
        "returncode": rc, "wall_s": round(end, 2), "load_s": round(ready, 2) if ready is not None else None,
        "transcribe_s": round(end - ready, 2) if ready is not None else None,
        "n_samples": len(s.samples),
        "peak_total_mb": peak(lambda x: True, tot),
        "peak_rss_mb": peak(lambda x: True, lambda x: x[2]),
        "peak_gpu_mb": peak(lambda x: True, lambda x: x[3]),
        "load_peak_total_mb": peak(lambda x: x[1] == "load", tot),
        "load_peak_rss_mb": peak(lambda x: x[1] == "load", lambda x: x[2]),
        "encoder_peak_total_mb": peak(lambda x: x[1] == "encoder", tot),
        "encoder_peak_rss_mb": peak(lambda x: x[1] == "encoder", lambda x: x[2]),
        "decoder_peak_total_mb": peak(lambda x: x[1] == "decoder", tot),
        "decoder_peak_rss_mb": peak(lambda x: x[1] == "decoder", lambda x: x[2]),
        "time_v_maxrss_mb": maxrss_time,
        "memavailable_drop_mb": avail0 - s.min_avail,
        "reported_gpumem_peak_mb": max(gpumem) if gpumem else None,
        "cpu_mhz_mean_during": round(sum(s.mhz) / len(s.mhz)) if s.mhz else None,
        "phase_markers": sorted({m for _, m in marks}),
        "latency_n": len(lat),
        "latency_median_s": round(lat[len(lat) // 2], 3) if lat else None,
        "latency_p95_s": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 3) if lat else None,
        "latency_max_s": round(lat[-1], 3) if lat else None,
    }
    for k, v in list(res.items()):
        if k.endswith("_mb") and isinstance(v, (int, float)) and k != "reported_gpumem_peak_mb":
            res[k] = round(v / MB)
    with open(log_path + ".samples.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "phase", "rss_mb", "gpu_mb"])
        for t, ph, r, g in s.samples:
            w.writerow([round(t, 3), ph, round(r / MB, 1), round(g / MB, 1)])
    return res


# ---------------------------------------------------------------- scoring

CATASTROPHIC = 100
GATE_WER, GATE_RTF = 0.077, 1.0   # phase 2, user-confirmed: turbo int8 on CPU (6.68%) + 1 point; RTF < 1
EXH_SILVER_MARGIN = 0.01          # exhibition: WER vs silver <= baseline xe's + 1 point

def score(hyp_jsonl: str, ids: list[str], refdir: str, outdir: str) -> dict:
    import jiwer
    hyps = {}
    for line in open(hyp_jsonl, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            hyps[d["id"]] = d.get("text", "")
    refs_n, hyps_n, rows, empty_ref, missing = [], [], [], 0, 0
    for i in ids:
        rp = os.path.join(refdir, i + ".txt")
        r = normalize(open(rp, encoding="utf-8").read()) if os.path.exists(rp) else ""
        if i not in hyps:
            missing += 1
        h = normalize(hyps.get(i, ""))
        if not r:
            empty_ref += 1
            rows.append([i, "", h, "", ""])
            continue
        refs_n.append(r)
        hyps_n.append(h)
        o = jiwer.process_words(r, h)
        rows.append([i, r, h, round(o.wer, 3), o.substitutions + o.deletions + o.insertions])
    o = jiwer.process_words(refs_n, hyps_n)
    # catastrophic = > CATASTROPHIC errors on one segment: a repetition loop in the hyp or in the ref
    errs = [r[4] for r in rows if r[1]]
    keep = [k for k, e in enumerate(errs) if e <= CATASTROPHIC]
    o2 = jiwer.process_words([refs_n[k] for k in keep], [hyps_n[k] for k in keep]) if keep else None
    with open(os.path.join(outdir, "per_segment.tsv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "ref_norm", "hyp_norm", "wer", "errors"])
        w.writerows(rows)
    return {"wer": round(o.wer, 4), "cer": round(jiwer.cer(refs_n, hyps_n), 4),
            "sub": o.substitutions, "del": o.deletions, "ins": o.insertions,
            "ref_words": sum(len(r.split()) for r in refs_n), "segments": len(refs_n),
            "empty_refs_skipped": empty_ref, "missing_hyps": missing,
            "empty_hyps": sum(1 for h in hyps_n if not h),
            "not_italian_segments": sum(1 for i in ids if hyps.get(i, "").strip() and not is_italian(hyps[i])),
            "catastrophic_segments": len(errs) - len(keep),
            "wer_excl_catastrophic": round(o2.wer, 4) if o2 else None,
            "max_segment_errors": max(errs) if errs else 0}


# ---------------------------------------------------------------- leaderboard

COLS = ["rank", "candidate", "author", "mode", "gate", "peak total (RSS+GPU) MB", "peak RSS MB", "peak GPU MB",
        "load/compile peak RSS MB", "encoder peak (tot/RSS) MB", "decoder peak (tot/RSS) MB", "WER",
        "WER excl. catastrophic (n)", "CER", "WER vs silver", "CER vs silver", "not-Italian segs", "RTF",
        "segment latency median/p95 s",
        "load warm/cold/first-start s", "first-start peak (tot/RSS) MB", "notes"]


EXH_PREFIXES = ("E-", "F-")       # exhibition: non-Whisper and/or fine-tuned models
EXH_LOOPFREE_REF = "B-int8-s8-cpu"  # loop-free threshold: this candidate's WER vs silver + margin


def is_exhibition(label: str) -> bool:
    return label.startswith(EXH_PREFIXES)


def silver_by_engine(r: dict) -> dict:
    """WER vs silver per engine of the session's original live transcript (bench/refs/session_engine.json)."""
    try:
        eng = json.load(open(os.path.join(BENCH, "refs", "session_engine.json")))
        meta = {x["id"]: x["session"] for x in csv.DictReader(
            open(os.path.join(BENCH, "audio", f"{r['set']}.tsv")), delimiter="\t")}
        p = os.path.join(ARENA, "results", r["label"], r["stamp"], "silver", "per_segment.tsv")
        acc = {}
        for x in csv.DictReader(open(p, encoding="utf-8"), delimiter="\t"):
            if not x["ref_norm"]:
                continue
            e = eng.get(meta.get(x["id"], ""), {}).get("engine", "unknown")
            a = acc.setdefault(e, [0, 0])
            a[0] += int(x["errors"])
            a[1] += len(x["ref_norm"].split())
        return {e: a[0] / a[1] for e, a in acc.items() if a[1]}
    except (OSError, KeyError, ValueError):
        return {}


EXH_COLS = ["candidate", "author", "mode", "<= xe+1 pt", "<= loop-free+1 pt", "blind test", "WER vs silver",
            "WER vs silver, turbo-live sessions", "WER vs silver, Parakeet-live sessions",
            "WER vs silver, other sessions", "CER vs silver", "WER vs turbo", "CER vs turbo", "not-Italian segs",
            "peak total (RSS+GPU) MB", "RTF", "segment latency median/p95 s", "load warm/cold s", "notes"]


def exhibition_rows(results: list[dict], thr_xe, thr_lf):
    rows = []
    pct = lambda v: f"{v*100:.2f}%" if v is not None else "-"  # noqa: E731
    for r in results:
        sv, sc, w = r.get("score_vs_silver") or {}, r["score"], r.get("warm_run", {})
        runs_ok = w.get("returncode") == 0 and sc["missing_hyps"] == 0 and r["rtf"] is not None \
            and r["rtf"] < GATE_RTF
        mark = lambda t: ("yes" if runs_ok and sv and sv["wer"] <= t else "no") if t is not None else "?"  # noqa
        by = silver_by_engine(r)
        rows.append((r["memory"]["peak_total_mb"] or 0, [
            r["label"], r.get("author", ""), r.get("mode") or "?", mark(thr_xe), mark(thr_lf),
            r.get("blind_read") or "pending", pct(sv.get("wer")), pct(by.get("turbo")), pct(by.get("parakeet")),
            pct(by.get("unknown")), pct(sv.get("cer")), pct(sc["wer"]), pct(sc["cer"]),
            sc.get("not_italian_segments", "-"),
            r["memory"]["peak_total_mb"], f"{r['rtf']:.3f}" if r["rtf"] is not None else "-",
            f"{w.get('latency_median_s', '-')} / {w.get('latency_p95_s', '-')}",
            f"{r['load_warm_s']} / {r['load_cold_s']}",
            (r.get("notes", "") + (" " + r["referee_notes"] if r.get("referee_notes") else "")).replace("|", "/")]))
    rows.sort(key=lambda x: x[0])
    return [x[1] for x in rows]


def leaderboard():
    rows, exh, base_silver = [], [], None
    allres = [json.load(open(f)) for f in glob.glob(os.path.join(ARENA, "results", "*", "latest.json"))]
    allres = [r for r in allres if r.get("official")]
    lf_silver = None
    for r in allres:
        if r["label"] == "baseline-xe-turbo-int8" and r.get("score_vs_silver"):
            base_silver = r["score_vs_silver"]["wer"]
        if r["label"] == EXH_LOOPFREE_REF and r.get("score_vs_silver"):
            lf_silver = r["score_vs_silver"]["wer"]
    thr_xe = base_silver + EXH_SILVER_MARGIN if base_silver is not None else None
    thr_lf = lf_silver + EXH_SILVER_MARGIN if lf_silver is not None else None
    for r in allres:
        if is_exhibition(r["label"]):
            exh.append(r)
            continue
        m = r["memory"]
        sc = r["score"]
        w = r.get("warm_run", {})
        f2 = lambda a, b: f"{a if a is not None else '-'} / {b if b is not None else '-'}"  # noqa: E731
        ok = (r.get("warm_run", {}).get("returncode") == 0 and sc["missing_hyps"] == 0 and sc["wer"] <= GATE_WER
              and r["rtf"] is not None and r["rtf"] < GATE_RTF)
        exc = sc.get("wer_excl_catastrophic")
        rows.append([ok, m["peak_total_mb"] or 0, sc["wer"], [
            r["label"], r.get("author", ""), r.get("mode") or "?", "PASS" if ok else "fail",
            m["peak_total_mb"], m["peak_rss_mb"], m["peak_gpu_mb"],
            m["load_peak_rss_mb"], f2(m["encoder_peak_total_mb"], m["encoder_peak_rss_mb"]),
            f2(m["decoder_peak_total_mb"], m["decoder_peak_rss_mb"]),
            f"{sc['wer']*100:.2f}%",
            f"{exc*100:.2f}% ({sc.get('catastrophic_segments')})" if exc is not None else "-",
            f"{sc['cer']*100:.2f}%",
            f"{r['score_vs_silver']['wer']*100:.2f}%" if r.get("score_vs_silver") else "-",
            f"{r['score_vs_silver']['cer']*100:.2f}%" if r.get("score_vs_silver") else "-",
            sc.get("not_italian_segments", "-"), f"{r['rtf']:.3f}",
            f2(w.get("latency_median_s"), w.get("latency_p95_s")),
            f"{r['load_warm_s']} / {r['load_cold_s']} / {r.get('load_first_start_s') or '-'}",
            f2(r.get("first_start_peak_total_mb"), r.get("first_start_peak_rss_mb")),
            (r.get("notes", "") + (" " + r["referee_notes"] if r.get("referee_notes") else "")).replace("|", "/")]])
    # passing candidates by peak total; within 30 MB of the one above, the better WER goes first
    rows.sort(key=lambda x: (not x[0], x[1]))
    for _ in range(len(rows)):
        for k in range(len(rows) - 1):
            a, b = rows[k], rows[k + 1]
            if a[0] and b[0] and b[1] - a[1] <= 30 and b[2] < a[2]:
                rows[k], rows[k + 1] = b, a
    rank = 0
    for x in rows:
        if x[0] and not x[3][0].startswith("baseline"):
            rank += 1
            x[3].insert(0, str(rank))
        else:
            x[3].insert(0, "-")
    with open(os.path.join(ARENA, "LEADERBOARD.md"), "w", encoding="utf-8") as f:
        f.write("# Leaderboard (official measurements by the referee)\n\n"
                "Ranking metric: **peak total = peak over time of (RSS of the process tree + GPU buffers in system "
                "RAM)**, target <= 500 MB, at Italian quality close to whisper-large-v3-turbo. On the Iris Xe iGPU "
                "GPU memory is system RAM but is not in RSS (measured via DRM fdinfo drm-resident-system0). "
                "Memory peaks: max over the cold and warm runs (normal starts); the first-start run (compile caches deleted) "
                "has its own columns. WER/CER: test set (30.9 min, 191 clips), "
                "bench/normalize.py, against the references in bench/refs/: whisper-large-v3-turbo int8 as Taccuino "
                "runs it (xe profile, GPU, greedy) - the benchmark by decision - plus any hand corrections, so WER = "
                "distance from turbo. As of phase 0 the GPU baseline is not 0: on 1 segment turbo loops (216 repeated words) and "
                "the reference there is the transcript.json text; all its 219 errors are on that segment. The SAME "
                "model on CPU scores ~6.7%: that is the noise floor of 'distance from turbo-on-GPU' for any change "
                "of numerics, not a real quality loss. 'WER vs silver' = against "
                "transcript.json (live turbo/Parakeet output corrected by Haiku), informative. "
                "RTF = transcription wall time / audio time (warm run). Load = launch -> ready; first-start = with "
                "compile caches deleted and files evicted.\n\n"
                f"**Gate** (phase 2, confirmed by the user): plain WER <= {GATE_WER*100:.1f}% (turbo int8 on CPU 6.68% "
                f"+ 1 point) and RTF < {GATE_RTF:g}. **Rank**: lowest peak total among candidates passing the gate; "
                "within 30 MB the better WER wins (baselines are not ranked). 'WER excl. catastrophic' drops segments "
                f"with > {CATASTROPHIC} errors (a repetition loop in the hyp or in the ref; n = how many), shown only. "
                "**Mode**: live = one process keeps the model loaded and transcribes segment by segment (usable for "
                "Taccuino's live path); batch = phased (e.g. all encoders, then all decoders), suited only to the "
                "final transcription. Segment latency = PHASE encoder -> PHASE idle per file, when the candidate "
                "emits both markers (in batch mode it is not a per-segment latency).\n\n"
                f"Updated {dt.datetime.now():%Y-%m-%d %H:%M}. Details: results/<candidate>/latest.json.\n\n")
        f.write("| " + " | ".join(COLS) + " |\n|" + "---|" * len(COLS) + "\n")
        for x in rows:
            f.write("| " + " | ".join(str(c) for c in x[3]) + " |\n")
        pt = lambda v: f"{v*100:.2f}%" if v is not None else "?"  # noqa: E731
        f.write(f"""
## Exhibition (non-Whisper and/or fine-tuned models: E-*, F-*)

WER vs turbo is unfair to them (the same turbo model on CPU already scores 6.7%), so the primary quality number is
**WER vs silver** (transcript.json, the Haiku-corrected live transcript). **Pass/fail is NOT decided by these numbers:
the user's blind A/B test decides** (local page in $ARENA/blind/<comparison>/index.html, scored by bench/blind.py).
Two reference thresholds are shown side by side (each also requires RTF < {GATE_RTF:g} and no missing output):
- **xe + 1 pt** = baseline xe's WER vs silver + {EXH_SILVER_MARGIN*100:.0f} point = {pt(thr_xe)} (xe's figure includes
  its 216-word repetition loop on one segment, so this threshold is lenient);
- **loop-free + 1 pt** = {EXH_LOOPFREE_REF}'s WER vs silver (same turbo int8 weights, loop guard, no loop) +
  {EXH_SILVER_MARGIN*100:.0f} point = {pt(thr_lf)}.

Silver is not neutral: each session's live transcript was produced by turbo or by Parakeet, then corrected by Haiku.
The split columns use bench/refs/session_engine.json, made by bench/session_engine.py: per test session, the raw
live ASR text (live.jsonl, before Haiku) of each test clip is compared with our turbo xe output and with the official
Parakeet candidate output on the same clip; the engine is the one closer in median pairwise WER ("other" = not
determined). "not-Italian segs" = hypotheses flagged by bench/langid.py (function-word heuristic, >= 5 words); the
test set has some genuinely English speech, so compare with the baseline's count: more = translated or wrong-language.

""")
        f.write("| " + " | ".join(EXH_COLS) + " |\n|" + "---|" * len(EXH_COLS) + "\n")
        for x in exhibition_rows(exh, thr_xe, thr_lf):
            f.write("| " + " | ".join(str(c) for c in x) + " |\n")
        f.write("| **main candidates and baselines, for comparison** |" + " |" * (len(EXH_COLS) - 1) + "\n")
        for x in exhibition_rows([r for r in allres if not is_exhibition(r["label"])], thr_xe, thr_lf):
            x[5] = "-"
            f.write("| " + " | ".join(str(c) for c in x) + " |\n")


def steady_memory(r: dict) -> dict:
    """Ranking peaks: max over the cold and warm runs (normal starts, compile cache present). The first-start
    run (compile) is reported apart, in first_start_* fields."""
    runs = [r[k] for k in ("cold_run", "warm_run") if r.get(k)]
    mem = {}
    for k in runs[-1]:
        if k.endswith("_mb"):
            vals = [x[k] for x in runs if x.get(k) is not None]
            mem[k] = max(vals) if vals else None
    return mem


def latency_from_log(path: str) -> dict:
    lat, start = [], None
    try:
        for line in open(path, encoding="utf-8"):
            parts = line.split()
            if len(parts) >= 3 and parts[1] == "PHASE":
                if parts[2] == "encoder":
                    start = float(parts[0])
                elif parts[2] == "idle" and start is not None:
                    lat.append(float(parts[0]) - start)
                    start = None
    except OSError:
        return {}
    lat.sort()
    if not lat:
        return {}
    return {"latency_n": len(lat), "latency_median_s": round(lat[len(lat) // 2], 3),
            "latency_p95_s": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 3), "latency_max_s": round(lat[-1], 3)}


def rescore():
    for f in glob.glob(os.path.join(ARENA, "results", "*", "latest.json")):
        r = json.load(open(f))
        out = os.path.join(os.path.dirname(f), r["stamp"])
        files = [l.strip() for l in open(os.path.join(out, "warm.list")) if l.strip()]
        ids = [os.path.splitext(os.path.basename(x))[0] for x in files]
        refdir = os.path.join(BENCH, "refs") if r["set"] == "test" else os.path.join(BENCH, "refs", r["set"])
        r["score"] = score(os.path.join(out, "hyps.jsonl"), ids, refdir, out)
        if r["set"] == "test":
            os.makedirs(os.path.join(out, "silver"), exist_ok=True)
            r["score_vs_silver"] = score(os.path.join(out, "hyps.jsonl"), ids, os.path.join(BENCH, "refs", "silver"),
                                         os.path.join(out, "silver"))
        lat = latency_from_log(os.path.join(out, "warm.log"))
        if lat and r.get("warm_run"):
            r["warm_run"].update(lat)
        r["memory"] = steady_memory(r)
        r["rescored"] = dt.datetime.now().isoformat(timespec="seconds")
        for p in (f, os.path.join(out, "result.json")):
            json.dump(r, open(p, "w"), indent=1)
        print(r["label"], r["score"]["wer"], r["score"]["cer"])


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidate", nargs="?")
    ap.add_argument("--variant")
    ap.add_argument("--set", default="test", help="audio set under bench/audio (test or calib)")
    ap.add_argument("--limit", type=int, help="only the first N files (orientation runs)")
    ap.add_argument("--cold-files", type=int, default=3, help="files in the cold-load run (0 = skip it)")
    ap.add_argument("--no-compile-run", action="store_true", help="skip the first-start run (cache_paths)")
    ap.add_argument("--official", action="store_true", help="referee only: write latest.json + LEADERBOARD.md")
    ap.add_argument("--wait", action="store_true", help="wait for the lock / an idle daemon instead of refusing")
    ap.add_argument("--wait-timeout", type=float, default=180, help="minutes to wait for the lock with --wait")
    ap.add_argument("--mode", choices=["live", "batch"], help="override candidate.json 'mode'")
    ap.add_argument("--leaderboard-only", action="store_true")
    ap.add_argument("--annotate", nargs=2, metavar=("LABEL", "TEXT"),
                    help="set the referee note of results/LABEL/latest.json (shown in the leaderboard), then exit")
    ap.add_argument("--referee-note", default="", help="referee note stored with this measurement")
    ap.add_argument("--rescore", action="store_true",
                    help="recompute WER/CER of every results/*/latest.json (e.g. after hand-corrected refs), "
                         "then the leaderboard; CANDIDATE is ignored")
    a = ap.parse_args()
    if a.annotate:
        f = os.path.join(ARENA, "results", a.annotate[0], "latest.json")
        r = json.load(open(f))
        r["referee_notes"] = a.annotate[1]
        json.dump(r, open(f, "w"), indent=1)
        leaderboard()
        return
    if a.rescore:
        rescore()
    if a.leaderboard_only or a.rescore:
        leaderboard()
        return

    cdir = os.path.abspath(a.candidate)
    cfg = json.load(open(os.path.join(cdir, "candidate.json")))
    if a.variant:
        cfg = {**cfg, **cfg["variants"][a.variant]}
    label = cfg["name"] + (f"-{a.variant}" if a.variant else "")
    python = os.path.expanduser(cfg.get("python", os.path.join(ARENA, ".venv", "bin", "python")))
    cmd = cfg.get("cmd", ["infer.py"])

    lock = take_lock(a.wait, a.wait_timeout * 60)
    notes = wait_idle(a.wait)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = os.path.join(ARENA, "results", label, stamp)
    os.makedirs(out, exist_ok=True)

    files = [l.strip() for l in open(os.path.join(BENCH, "audio", f"{a.set}.list")) if l.strip()]
    if a.limit:
        files = files[:a.limit]
    ids = [os.path.splitext(os.path.basename(f))[0] for f in files]
    audio_s = sum(sf.info(f).duration for f in files)
    mfiles = model_files(cdir, cfg.get("model_paths", []))
    result = {"label": label, "candidate": cfg["name"], "variant": a.variant, "author": cfg.get("author", ""),
              "notes": cfg.get("notes", ""), "official": a.official, "mode": a.mode or cfg.get("mode"),
              "referee_notes": a.referee_note, "stamp": stamp, "set": a.set,
              "n_files": len(files), "audio_s": round(audio_s, 1), "cmd": [python, *cmd],
              "power_before": power_state(), "cpu_probe_mhz_before": cpu_probe(),
              "loadavg_before": os.getloadavg(), "cpu_busy_before_pct": psutil.cpu_percent(interval=2),
              "wait_notes": notes}
    if result["cpu_busy_before_pct"] > 15:
        result["notes"] += f" [machine not idle before start: CPU {result['cpu_busy_before_pct']}%]"

    first = None
    cache_dirs = [os.path.join(cdir, os.path.expanduser(c)) for c in cfg.get("cache_paths", [])]
    if cache_dirs and not a.no_compile_run:
        # first-ever start: compile caches removed (they are regenerable by definition) and files evicted
        for c in cache_dirs:
            shutil.rmtree(c, ignore_errors=True)
        lst = os.path.join(out, "first.list")
        open(lst, "w").write(files[0] + "\n")
        evict(mfiles)
        print(f"[{label}] first-start run (compile caches removed, 1 file)", flush=True)
        first = run_once(python, cmd, cdir, lst, os.path.join(out, "first_hyps.jsonl"), os.path.join(out, "first.log"))
        result["first_start_run"] = first
    cold = None
    if a.cold_files:
        lst = os.path.join(out, "cold.list")
        open(lst, "w").write("\n".join(files[:a.cold_files]) + "\n")
        result["cold_residency_after_evict"] = evict(mfiles)
        print(f"[{label}] cold run ({a.cold_files} files), model files after eviction: "
              f"{result['cold_residency_after_evict']}", flush=True)
        cold = run_once(python, cmd, cdir, lst, os.path.join(out, "cold_hyps.jsonl"), os.path.join(out, "cold.log"))
        result["cold_run"] = cold
    lst = os.path.join(out, "warm.list")
    open(lst, "w").write("\n".join(files) + "\n")
    result["warm_residency_before"] = residency(mfiles)
    print(f"[{label}] warm run ({len(files)} files, {audio_s/60:.1f} min)", flush=True)
    warm = run_once(python, cmd, cdir, lst, os.path.join(out, "hyps.jsonl"), os.path.join(out, "warm.log"))
    result["warm_run"] = warm
    idle_after, txt = daemon_state()
    result["daemon_idle_after"] = idle_after
    result["power_after"] = power_state()
    if (warm.get("cpu_mhz_mean_during") or 9999) < MIN_LOADED_MHZ:
        result["notes"] += f" [WARNING: CPU at {warm['cpu_mhz_mean_during']} MHz during the run: timing suspect]"
    if not power_ok(result["power_after"]):
        result["notes"] += " [WARNING: power left AC/normal profile during the run: timing invalid]"
    if not idle_after:
        result["notes"] += " [WARNING: daemon became busy during the run, measurement suspect]"

    result["memory"] = steady_memory(result)
    result["load_warm_s"] = warm["load_s"]
    result["load_cold_s"] = cold["load_s"] if cold else None
    result["load_first_start_s"] = first["load_s"] if first else None
    result["first_start_peak_rss_mb"] = first["peak_rss_mb"] if first else None
    result["first_start_peak_total_mb"] = first["peak_total_mb"] if first else None
    result["rtf"] = warm["transcribe_s"] / audio_s if warm["transcribe_s"] else None
    refdir = os.path.join(BENCH, "refs") if a.set == "test" else os.path.join(BENCH, "refs", a.set)
    result["score"] = score(os.path.join(out, "hyps.jsonl"), ids, refdir, out)
    if a.set == "test" and os.path.isdir(os.path.join(BENCH, "refs", "silver")):  # informative: vs the Haiku-corrected live transcript
        sd = os.path.join(out, "silver")
        os.makedirs(sd, exist_ok=True)
        result["score_vs_silver"] = score(os.path.join(out, "hyps.jsonl"), ids, os.path.join(BENCH, "refs", "silver"), sd)
    json.dump(result, open(os.path.join(out, "result.json"), "w"), indent=1)
    if a.official:
        json.dump(result, open(os.path.join(ARENA, "results", label, "latest.json"), "w"), indent=1)
        leaderboard()
    lock.close()
    print(json.dumps({k: result[k] for k in ("label", "memory", "load_warm_s", "load_cold_s", "rtf", "score")},
                     indent=1))
    if warm["returncode"] != 0:
        sys.exit(f"candidate exited with {warm['returncode']}, see {out}/warm.log")


if __name__ == "__main__":
    main()
