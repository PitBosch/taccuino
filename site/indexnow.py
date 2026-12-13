"""Tells IndexNow search engines (Bing, Yandex, Seznam, Naver…) that the pages of the site changed.

  python site/indexnow.py            # after a deploy; reads site/_site/sitemap.xml

The key is public by design: it is the file site/root/<key>.txt served by the site, which proves we own it.
Google does not use IndexNow (use Search Console for it).
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    key_file = next((ROOT / "root").glob("*.txt"))
    key = key_file.read_text().strip()
    urls = re.findall(r"<loc>(.+?)</loc>", (ROOT / "_site" / "sitemap.xml").read_text(encoding="utf-8"))
    base = min(urls, key=len).rstrip("/")  # the home page: the key file sits next to it
    body = {"host": re.sub(r"^https?://([^/]+).*", r"\1", base), "key": key,
            "keyLocation": f"{base}/{key_file.name}", "urlList": urls}
    req = urllib.request.Request("https://api.indexnow.org/indexnow", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            print(f"IndexNow: HTTP {r.status} for {len(urls)} URLs")
    except urllib.error.HTTPError as e:
        print(f"IndexNow: HTTP {e.code} {e.read()[:200]!r}")
        return 0 if e.code in (200, 202) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
