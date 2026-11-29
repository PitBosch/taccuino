"""Vocabulary from the Obsidian vault: names, projects, companies and terms you will probably hear in calls.

  taccuino vocabulary [--vault PATH]

1. Locally only the *candidates* are extracted: note titles, [[links]] and aliases, #tags, frontmatter aliases,
   proper nouns (capitalised words mid-sentence), acronyms and CamelCase, with the number of notes they appear in.
   The text of the notes does NOT leave the computer.
2. Haiku picks the useful terms from the list (people, projects, companies, products, technical jargon), in the
   correct spelling, and drops common words.
3. The result goes to `vocabulary.txt` (in the data folder): used by Whisper (the most important ones),
   Haiku's corrections, the secretary and the notes. The daemon rebuilds it by itself every `vocab_refresh_days`.
Works the same on Linux and Windows (the vault is also searched in Documents and OneDrive).
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import Counter, defaultdict
from itertools import islice, zip_longest
from pathlib import Path

from .config import DATA_DIR, Settings

VOCAB_PATH = DATA_DIR / "vocabulary.txt"
META_PATH = DATA_DIR / "vocabulary.json"

_SKIP_DIRS = {".obsidian", ".trash", ".git", "node_modules", "templates", "Templates"}
_NOT_NOTES = {".venv", "venv", "env", "site-packages", "__pycache__", "AppData", "dist-packages"}
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}[ _-]*")
_WIKI = re.compile(r"\[\[([^\]|#^]+)(?:[#^][^\]|]*)?(?:\|([^\]]+))?\]\]")
_TAG = re.compile(r"(?<![\w/#])#([A-Za-zÀ-ÿ][\w/-]{1,40})")
_PROPER = re.compile(r"(?<![.!?:]\s)(?<!^)\b([A-ZÀ-Ý][a-zà-ÿ]+(?:[ -][A-ZÀ-Ý][a-zà-ÿ]+){0,2})\b")
_SPECIAL = re.compile(r"\b([A-Z]{2,6}\d*|[A-Z][a-z]+[A-Z]\w+|[A-Za-z]+-?\d+[A-Za-z]*)\b")
_FRONT = re.compile(r"^---\n(.*?)\n---", re.S)


def find_vault(s: Settings) -> Path | None:
    """The configured vault, otherwise the one with the most notes among home, Documents and OneDrive."""
    if s.vault_path:
        p = Path(s.vault_path).expanduser()
        return p if p.is_dir() else None
    home = Path.home()
    roots = [home, home / "Documents", home / "Documenti", home / "OneDrive", home / "OneDrive" / "Documents",
             home / "OneDrive" / "Documenti", home / "Dropbox", home / "Sync"]
    if os.environ.get("OneDrive"):
        roots.append(Path(os.environ["OneDrive"]))
    found = set()
    for r in roots:
        if not r.is_dir():
            continue
        for depth in ("*/.obsidian", "*/*/.obsidian", ".obsidian"):
            for o in r.glob(depth):
                if o.is_dir() and not any(x in o.relative_to(r).parts for x in (".cache", "node_modules", "AppData")):
                    found.add(o.parent)
    if not found:
        return None
    # a vault inside another (e.g. the Desktop folder holding the real vault) → the innermost one counts
    found = {v for v in found if not any(v != w and v in w.parents for w in found)}
    out = Path(s.output_dir).expanduser()  # if the notes already go into a vault, that is the one
    for v in found:
        if v == out or v in out.parents:
            return v
    return max(found, key=lambda v: sum(1 for _ in islice(_notes(v), 2000)))  # bounded count: no endless scans


def _notes(vault: Path):
    """The vault's .md notes, without hidden folders, virtual environments and dependencies."""
    for dirpath, dirs, files in os.walk(vault):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and d not in _NOT_NOTES and not d.startswith(".")]
        for f in files:
            if f.endswith(".md"):
                yield Path(dirpath) / f


def candidates(vault: Path, limit: int = 1200) -> list[tuple[str, int]]:
    """(term, how many notes it appears in), sorted by importance. Local extraction only."""
    docs: dict[str, set[int]] = defaultdict(set)
    strong: Counter = Counter()  # titles, links, aliases and tags: strong signals
    for i, p in enumerate(_notes(vault)):
        title = _DATE.sub("", p.stem).strip(" _-")
        if 2 < len(title) <= 50:
            strong[title] += 3
            docs[title].add(i)
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")[:200_000]
        except OSError:
            continue
        if (fm := _FRONT.match(text)):
            for line in fm.group(1).splitlines():
                if re.match(r"^\s*(aliases|alias|tags)\s*:", line) or line.strip().startswith("- "):
                    for v in re.split(r"[,\[\]]", line.split(":", 1)[-1].lstrip("- ")):
                        v = v.strip().strip("'\"#")
                        if 2 < len(v) <= 40:
                            strong[v] += 2
                            docs[v].add(i)
        for target, alias in _WIKI.findall(text):
            for v in (target, alias):
                v = _DATE.sub("", v.strip().split("/")[-1])
                if 2 < len(v) <= 50:
                    strong[v] += 2
                    docs[v].add(i)
        for t in _TAG.findall(text):
            docs[t.split("/")[-1]].add(i)
        for rx in (_PROPER, _SPECIAL):
            for m in rx.findall(text):
                if 2 < len(m) <= 40:
                    docs[m].add(i)
    score = {t: len(d) + strong[t] for t, d in docs.items() if len(d) >= 2 or strong[t]}
    best = sorted(score, key=score.get, reverse=True)[:limit]
    return [(t, len(docs[t])) for t in best]


PROMPT = """Below are terms extracted automatically from the user's Obsidian notes (in brackets:
how many notes they appear in). A VOCABULARY is needed to improve the automatic transcription of their meetings.

Keep only terms that could be SPOKEN in a meeting and that a speech recogniser would get wrong:
names of people, companies, clients, projects, products, uncommon places, acronyms, technical jargon, tool names.
Drop common Italian/English words, generic note titles, dates, sentences, file names, organisational tags.
Use the correct, canonical spelling (e.g. "Kubernetes", "PostgreSQL", "Mario Rossi"); merge duplicates.
Sort from the most important (most frequent/specific) to the least. At most {n} terms.

Reply ONLY with the terms, one per line, without numbers or comments. Do not use tools.

TERMS:
{terms}
"""


def build(s: Settings, vault: Path | None = None, log=print, max_terms: int = 300) -> list[str]:
    from .summarize import run_claude
    vault = vault or find_vault(s)
    if not vault:
        raise SystemExit("No Obsidian vault found: `taccuino config vault_path PATH`")
    t = time.time()
    cands = candidates(vault)
    log(f"vault {vault}: {len(cands)} candidate terms ({time.time() - t:.1f}s), passing them to Haiku …")
    terms: list[str] = []
    for i in range(0, len(cands), 600):  # in blocks, so no huge lists are sent
        chunk = "\n".join(f"{c} ({n})" for c, n in cands[i:i + 600])
        out = run_claude(s, PROMPT.format(n=max_terms if i == 0 else max_terms // 2, terms=chunk), timeout=300)
        for line in out.splitlines():
            line = re.sub(r"^[\s\-*•\d.)]+", "", line).strip()
            if 1 < len(line) <= 50 and line.lower() not in {x.lower() for x in terms}:
                terms.append(line)
    terms = terms[:max_terms]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VOCAB_PATH.write_text("\n".join(terms) + "\n", encoding="utf-8")
    META_PATH.write_text(json.dumps({"vault": str(vault), "built": time.time(), "terms": len(terms)}))
    log(f"vocabulary: {len(terms)} terms → {VOCAB_PATH}")
    return terms


def terms(s: Settings) -> list[str]:
    """Effective vocabulary: the one written by hand in config (first) + the one from the vault."""
    manual = [t.strip() for t in re.split(r"[,\n]", s.vocabulary or "") if t.strip()]
    auto = VOCAB_PATH.read_text(encoding="utf-8").splitlines() if VOCAB_PATH.exists() else []
    seen, out = set(), []
    for t in manual + auto:
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


# project vocabulary in the KB: `- Term — note`, one entry per line. "Vocabolario.md" is the name used by older
# versions and still read.
PROJECT_FILES = ("Vocabulary.md", "Vocabolario.md")
PROJECT_FILE = PROJECT_FILES[0]
WHISPER_CHARS = 450  # Whisper's prompt is short (~224 tokens)


def project_entries(s: Settings, folder: str | None = None) -> list[str]:
    """"Term — note" entries of the `Vocabulary.md` files in the chosen folder and its parents; folder still
    unknown (None) → of all the KB's projects. One entry per file in turn, so no project is left out."""
    root = Path(s.output_dir)
    if folder:
        dirs = [d for d in [root / folder, *(root / folder).parents] if d == root or root in d.parents]
        files = [d / name for d in dirs for name in PROJECT_FILES]
    elif folder is None and root.is_dir():
        files = [f for name in PROJECT_FILES for f in root.rglob(name)
                 if not any(p in s.exclude_folders for p in f.relative_to(root).parts)]
    else:
        files = [root / name for name in PROJECT_FILES]
    per_file = []
    for f in files:
        try:
            per_file.append([l[2:].strip() for l in f.read_text(encoding="utf-8").splitlines() if l.startswith("- ")])
        except OSError:
            pass
    return [e for group in zip_longest(*per_file) for e in group if e]


def prompt_text(s: Settings, limit: int | None = None, folder: str | None = None) -> str:
    """For the prompts. `folder`: folder chosen for the meeting (None = still unknown, the whole KB counts).
    limit → Whisper: terms only (project first, then vault), the first `limit` and at most WHISPER_CHARS characters.
    No limit → Haiku: project entries with their note (including "also transcribed as …") and then the terms."""
    proj = project_entries(s, folder)
    if limit:
        names = [e.split(" — ")[0].replace("*", "").replace("`", "").strip() for e in proj]
        out, size = [], 0
        for t in dict.fromkeys(names + terms(s)):
            if len(out) >= limit or size + len(t) + 2 > WHISPER_CHARS:
                break
            out.append(t)
            size += len(t) + 2
        return ", ".join(out)
    return "\n".join([*(f"- {e}" for e in proj), ", ".join(terms(s))]).strip()


def stale(s: Settings) -> bool:
    if s.vocab_refresh_days <= 0:
        return False
    try:
        built = json.loads(META_PATH.read_text())["built"]
    except (FileNotFoundError, ValueError, KeyError):
        return find_vault(s) is not None
    return time.time() - built > s.vocab_refresh_days * 86400
