"""Local blind A/B test page: baseline vs candidate on test segments where their transcripts differ.

    python bench/blind.py make BASE CAND [--name NAME] [--n 20] [--seed 7]
    python bench/blind.py score RESULTS.json [--name NAME]     (or: --score RESULTS.json)

BASE / CAND: a results label (uses results/<label>/latest.json) or a run directory holding hyps.jsonl.
make writes $ARENA/blind/<NAME>/ (default NAME = <BASE>_vs_<CAND>):
  index.html  self-contained page (inline CSS/JS, no network), opened from disk; it does NOT contain which side
              is which system
  clips/      copies of the 16 kHz wav clips (relative paths, <audio> works from file://)
  key.json    side mapping per item (keep it closed while voting)
Selection: segments whose normalized hypotheses differ; half mic (L) / half call (R); in each half ~70% taken by
largest disagreement (pairwise WER), ~30% random among the mild ones (below the median); fixed seed.
The page stores votes in localStorage and "Save results" downloads blind-<NAME>-results.json (ids + votes only).
score joins that file with key.json: wins per system, ties, both bad, serious errors per system, sign test.
Everything in $ARENA/blind/ is PRIVATE (meeting text and audio): never commit, publish or upload it.
"""
import argparse
import csv
import html
import json
import math
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from normalize import normalize  # noqa: E402

ARENA = os.environ.get("ARENA", os.path.expanduser("~/.cache/taccuino-bench/arena"))
BENCH = os.path.join(ARENA, "bench")


def hyps_of(x: str) -> dict:
    d = x if os.path.isdir(x) else None
    if d is None:
        r = json.load(open(os.path.join(ARENA, "results", x, "latest.json")))
        d = os.path.join(ARENA, "results", x, r["stamp"])
    out = {}
    for line in open(os.path.join(d, "hyps.jsonl"), encoding="utf-8"):
        if line.strip():
            j = json.loads(line)
            out[j["id"]] = j.get("text", "").strip()
    return out


def select(base: dict, cand: dict, n: int, rng: random.Random) -> list[dict]:
    import jiwer
    meta = {r["id"]: r for r in csv.DictReader(open(os.path.join(BENCH, "audio", "test.tsv")), delimiter="\t")}
    diff = []
    for i, m in meta.items():
        b, c = normalize(base.get(i, "")), normalize(cand.get(i, ""))
        if b == c:
            continue
        d = jiwer.wer(b, c) if b else 1.0
        diff.append({"id": i, "channel": m["channel"], "dur": float(m["dur"]), "dis": min(d, 5.0)})
    picked = []
    for ch, k in (("L", n // 2), ("R", n - n // 2)):
        pool = sorted([x for x in diff if x["channel"] == ch], key=lambda x: -x["dis"])
        big = max(1, round(k * 0.7))
        top = pool[:big]
        rest = pool[big:]
        med = sorted(x["dis"] for x in pool)[len(pool) // 2] if pool else 0
        mild = [x for x in rest if x["dis"] <= med] or rest
        picked += top + rng.sample(mild, min(k - len(top), len(mild)))
    rng.shuffle(picked)
    return picked


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blind A/B __NAME__</title>
<style>
:root{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#deded8;--acc:#2f6fdf;--sel:#e7efff;--bad:#c4352b}
@media (prefers-color-scheme:dark){:root{--bg:#151514;--fg:#ecece8;--mut:#9a9a94;--card:#1f1f1d;--line:#34342f;--acc:#7aa7ff;--sel:#22314d;--bad:#ff7a6e}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:2}
header b{font-size:17px}.mut{color:var(--mut);font-size:14px}main{max-width:1100px;margin:0 auto;padding:16px}
.item{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:0 0 18px}
.item.cur{outline:2px solid var(--acc)}.meta{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-bottom:8px}
audio{width:100%;max-width:420px;height:36px}.texts{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media (max-width:720px){.texts{grid-template-columns:1fr}}
.t{border:1px solid var(--line);border-radius:8px;padding:10px;white-space:pre-wrap;word-wrap:break-word}
.t h4{margin:0 0 6px;font-size:14px;color:var(--mut)}.ser{display:block;margin-top:8px;font-size:14px;color:var(--bad)}
.votes{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}button{font:inherit;padding:6px 12px;border-radius:7px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.on{background:var(--sel);border-color:var(--acc)}input[type=text]{font:inherit;width:100%;margin-top:8px;padding:6px 8px;border:1px solid var(--line);border-radius:7px;background:var(--card);color:var(--fg)}
.save{background:var(--acc);color:#fff;border-color:var(--acc)}
</style></head><body>
<header><b>Blind A/B</b><span class="mut">__NAME__</span><span id="prog" class="mut"></span>
<span class="mut">keys: 1 A better · 2 B better · 3 tie/both fine · 4 both bad · j/k next/prev</span>
<button class="save" id="save">Save results</button></header>
<main id="list"></main>
<script>
const NAME="__NAME__";const ITEMS=__ITEMS__;const KEY="blind-"+NAME;
let S={};try{S=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){S={}}
function persist(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}
let cur=0;const list=document.getElementById("list");
const LAB={A:"A better",B:"B better",tie:"tie / both fine",bad:"both bad"};
function esc(s){const d=document.createElement("div");d.textContent=s;return d.innerHTML}
ITEMS.forEach(it=>{if(!S[it.id])S[it.id]={vote:null,serA:false,serB:false,note:""}});
ITEMS.forEach((it,k)=>{const v=S[it.id];
const el=document.createElement("section");el.className="item";el.id="it"+k;
el.innerHTML=`<div class="meta"><b>#${k+1}</b><span>${it.channel==="L"?"Io (mic)":"Call (system audio)"}</span><span class="mut">${it.dur.toFixed(1)} s</span>
<audio controls preload="none" src="${it.clip}"></audio></div>
<div class="texts"><div class="t"><h4>A</h4>${esc(it.a)||"<i>(empty)</i>"}<label class="ser"><input type="checkbox" data-s="serA"> serious error in A</label></div>
<div class="t"><h4>B</h4>${esc(it.b)||"<i>(empty)</i>"}<label class="ser"><input type="checkbox" data-s="serB"> serious error in B</label></div></div>
<div class="votes">${Object.entries(LAB).map(([c,l],i)=>`<button data-v="${c}">${i+1} · ${l}</button>`).join("")}</div>
<input type="text" placeholder="optional note" value="">`;
el.querySelectorAll("button[data-v]").forEach(b=>b.onclick=()=>{vote(k,b.dataset.v)});
el.querySelectorAll("input[data-s]").forEach(c=>{c.checked=!!v[c.dataset.s];c.onchange=()=>{v[c.dataset.s]=c.checked;persist()}});
const note=el.querySelector("input[type=text]");note.value=v.note||"";note.oninput=()=>{v.note=note.value;persist()};
el.addEventListener("click",()=>{setCur(k,false)});list.appendChild(el);paint(k)});
function paint(k){const it=ITEMS[k],v=S[it.id],el=document.getElementById("it"+k);
el.querySelectorAll("button[data-v]").forEach(b=>b.classList.toggle("on",b.dataset.v===v.vote));
document.getElementById("prog").textContent=ITEMS.filter(i=>S[i.id].vote).length+" / "+ITEMS.length+" judged"}
function vote(k,c){S[ITEMS[k].id].vote=c;persist();paint(k);if(k===cur&&k<ITEMS.length-1)setCur(k+1,true)}
function setCur(k,scroll){document.getElementById("it"+cur).classList.remove("cur");cur=k;const el=document.getElementById("it"+k);el.classList.add("cur");if(scroll)el.scrollIntoView({behavior:"smooth",block:"start"})}
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT"&&e.target.type==="text")return;
const m={"1":"A","2":"B","3":"tie","4":"bad"};if(m[e.key])vote(cur,m[e.key]);
else if(e.key==="j"&&cur<ITEMS.length-1)setCur(cur+1,true);else if(e.key==="k"&&cur>0)setCur(cur-1,true)});
document.getElementById("save").onclick=()=>{const out={comparison:NAME,saved:new Date().toISOString(),
votes:ITEMS.map(i=>Object.assign({id:i.id},S[i.id]))};const blob=new Blob([JSON.stringify(out,null,1)],{type:"application/json"});
const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="blind-"+NAME+"-results.json";document.body.appendChild(a);a.click();a.remove()};
setCur(0,false);
</script></body></html>
"""


def make(a):
    base, cand = hyps_of(a.base), hyps_of(a.cand)
    name = a.name or f"{os.path.basename(a.base.rstrip('/'))}_vs_{os.path.basename(a.cand.rstrip('/'))}"
    rng = random.Random(a.seed)
    picked = select(base, cand, a.n, rng)
    out = os.path.join(ARENA, "blind", name)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "clips"))
    items, key = [], {"comparison": name, "base": a.base, "cand": a.cand, "seed": a.seed, "items": {}}
    for x in picked:
        shutil.copy(os.path.join(BENCH, "audio", "test", x["id"] + ".wav"), os.path.join(out, "clips"))
        flip = rng.random() < 0.5
        A, B = (cand, base) if flip else (base, cand)
        items.append({"id": x["id"], "channel": x["channel"], "dur": x["dur"], "clip": f"clips/{x['id']}.wav",
                      "a": A.get(x["id"], ""), "b": B.get(x["id"], "")})
        key["items"][x["id"]] = {"A": "cand" if flip else "base", "B": "base" if flip else "cand",
                                 "disagreement": round(x["dis"], 3)}
    page = PAGE.replace("__NAME__", html.escape(name)).replace(
        "__ITEMS__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(page)
    json.dump(key, open(os.path.join(out, "key.json"), "w"), indent=1)
    print(f"{os.path.join(out, 'index.html')}  ({len(items)} items: "
          f"{sum(i['channel'] == 'L' for i in items)} L / {sum(i['channel'] == 'R' for i in items)} R)")


def sign_test(w1: int, w2: int) -> float:
    n = w1 + w2
    if n == 0:
        return 1.0
    k = min(w1, w2)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def score(a):
    res = json.load(open(a.results))
    name = a.name or res["comparison"]
    key = json.load(open(os.path.join(ARENA, "blind", name, "key.json")))["items"]
    c = {"base": 0, "cand": 0, "tie": 0, "bad": 0, "unjudged": 0}
    ser = {"base": 0, "cand": 0}
    for v in res["votes"]:
        k = key[v["id"]]
        if v.get("vote") in ("A", "B"):
            c[k[v["vote"]]] += 1
        elif v.get("vote") in ("tie", "bad"):
            c[v["vote"]] += 1
        else:
            c["unjudged"] += 1
        ser[k["A"]] += bool(v.get("serA"))
        ser[k["B"]] += bool(v.get("serB"))
    print(f"{name}: baseline better {c['base']}, candidate better {c['cand']}, tie/both fine {c['tie']}, "
          f"both bad {c['bad']}, unjudged {c['unjudged']}")
    print(f"serious errors: baseline {ser['base']}, candidate {ser['cand']}")
    print(f"sign test (two-sided, ties and both-bad excluded): p = {sign_test(c['base'], c['cand']):.3f}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--score":   # also accept `blind.py --score RESULTS.json`
        sys.argv[1] = "score"
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("base")
    m.add_argument("cand")
    m.add_argument("--name")
    m.add_argument("--n", type=int, default=20)
    m.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("score")
    s.add_argument("results")
    s.add_argument("--name")
    a = ap.parse_args()
    make(a) if a.cmd == "make" else score(a)


if __name__ == "__main__":
    main()
