"""Builds the Taccuino website (GitHub Pages) into site/_site/.

  python site/build.py                 # base URL https://pitbosch.github.io/taccuino
  SITE_URL=https://example.org python site/build.py

Each file in site/pages/ is an HTML fragment that starts with a header of `key: value` lines (title, description,
path, and optionally h1 for the <title> override), an empty line, then the body. The layout (head, nav, footer)
lives here, so a change to it is made once. Static files are copied from site/static/ as they are, and the files in
site/root/ (verification files) to the root of the site.
"""
from __future__ import annotations

import html
import os
import shutil
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "_site"
BASE = os.environ.get("SITE_URL", "https://pitbosch.github.io/taccuino").rstrip("/")
REPO = "https://github.com/PitBosch/taccuino"


def parse(p: Path) -> tuple[dict, str]:
    head, _, body = p.read_text(encoding="utf-8").partition("\n\n")
    meta = {}
    for line in head.splitlines():
        k, _, v = line.partition(":")
        meta[k.strip()] = v.strip()
    return meta, body


def layout(meta: dict, body: str, rel: str) -> str:
    url = BASE + "/" + meta["path"]
    t, d = html.escape(meta["title"]), html.escape(meta["description"])
    extra = meta.get("jsonld", "") + "\n" + meta.get("head", "")  # head: extra tags, e.g. site verification
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{t}</title>
<meta name="description" content="{d}">
<link rel="canonical" href="{url}">
<meta property="og:type" content="website">
<meta property="og:title" content="{t}">
<meta property="og:description" content="{d}">
<meta property="og:url" content="{url}">
<meta property="og:image" content="{BASE}/static/demo.png">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="{rel}static/logo.svg" type="image/svg+xml">
<link rel="preload" href="{rel}static/fonts/instrument-serif-latin-400-normal.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="{rel}static/style.css">
{extra}
</head>
<body>
<header class="top">
  <a class="brand" href="{rel or './'}"><img src="{rel}static/logo.svg" alt="" width="36" height="36">Taccuino</a>
  <nav>
    <a href="{rel}#install">Install</a>
    <a href="{rel}#how">How it works</a>
    <a href="{rel}#faq">FAQ</a>
    <a class="gh" href="{REPO}">GitHub</a>
  </nav>
</header>
<main>
{body}
</main>
<footer>
  <div class="cols">
    <div>
      <p class="hand">Taccuino is Italian for “notebook”.</p>
      <p>Free and open source (MIT). Windows and Linux.</p>
      <p><a href="{REPO}">Source code on GitHub</a> · <a href="{REPO}/issues">Issues</a> · <a href="{REPO}/blob/master/docs/reference.md">Reference</a></p>
    </div>
    <div>
      <p class="label">Guides</p>
      <p><a href="{rel}granola-alternative/">Open-source Granola alternative</a></p>
      <p><a href="{rel}linux-meeting-notes/">AI meeting notes on Linux</a></p>
      <p><a href="{rel}obsidian-meeting-notes/">Meeting notes into Obsidian</a></p>
      <p><a href="{rel}meeting-notes-without-bot/">Meeting notes without a bot</a></p>
      <p><a href="{rel}low-ram-meeting-transcription/">Transcription on a low-RAM laptop</a></p>
    </div>
  </div>
  <p class="small">Taccuino records everyone in the call: always tell the participants and follow your local law and your
  employer's rules. Product names belong to their owners; comparisons reflect public information as of {date.today():%B %Y}.</p>
</footer>
<script>
document.querySelectorAll('pre[data-copy]').forEach(function (pre) {{
  var b = document.createElement('button'); b.className = 'copy'; b.type = 'button'; b.textContent = 'Copy';
  b.addEventListener('click', function () {{
    navigator.clipboard.writeText(pre.querySelector('code').innerText.trim()).then(function () {{
      b.textContent = 'Copied'; setTimeout(function () {{ b.textContent = 'Copy'; }}, 1500);
    }});
  }});
  pre.appendChild(b);
}});
document.querySelectorAll('.tabs').forEach(function (tabs) {{
  var btns = tabs.querySelectorAll('[role=tab]');
  btns.forEach(function (btn) {{
    btn.addEventListener('click', function () {{
      btns.forEach(function (x) {{
        x.setAttribute('aria-selected', x === btn);
        document.getElementById(x.getAttribute('aria-controls')).hidden = x !== btn;
      }});
    }});
  }});
  if (/Linux|X11/.test(navigator.userAgent) && !/Android/.test(navigator.userAgent)) {{
    var l = tabs.querySelector('[aria-controls=tab-linux]'); if (l) l.click();
  }}
}});
</script>
</body>
</html>
"""


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(ROOT / "static", OUT / "static")
    urls = []
    for p in sorted((ROOT / "pages").glob("*.html")):
        meta, body = parse(p)
        path = meta["path"]  # "" for the home page, "name/" for the others
        rel = "../" * path.count("/")
        dest = OUT / path / "index.html"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(layout(meta, body.replace("{REPO}", REPO), rel), encoding="utf-8")
        urls.append(BASE + "/" + path)
    for name in ("llms.txt", "robots.txt"):
        (OUT / name).write_text((ROOT / name).read_text(encoding="utf-8").replace("{BASE}", BASE), encoding="utf-8")
    today = date.today().isoformat()
    (OUT / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"  <url><loc>{u}</loc><lastmod>{today}</lastmod></url>\n" for u in urls) + "</urlset>\n",
        encoding="utf-8")
    for f in (ROOT / "root").glob("*"):  # verification files (IndexNow key, search consoles) served as they are
        shutil.copy(f, OUT / f.name)
    (OUT / ".nojekyll").write_text("")
    print(f"built {len(urls)} pages into {OUT}")


if __name__ == "__main__":
    main()
