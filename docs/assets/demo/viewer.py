"""Renders the generated note in a mock Markdown viewer (vault sidebar + note), 1100x700, for the last scene.
usage: viewer.py <Notes dir> <out.html>"""
import html
import re
import sys
from pathlib import Path

notes = Path(sys.argv[1])
md = next(notes.glob("*/*/*.md"))


def inline(t):
    t = html.escape(t)
    t = re.sub(r"\*(.+?)\*", r"<em>\1</em>", t)
    return t


body, in_list = [], False
for line in md.read_text(encoding="utf-8").splitlines():
    li = re.match(r"- (\[ \] )?(.*)", line)
    if li:
        if not in_list:
            body.append("<ul>"); in_list = True
        box = '<span class="cb"></span>' if li.group(1) else ""
        body.append(f"<li class='{'task' if box else ''}'>{box}{inline(li.group(2))}</li>")
        continue
    if in_list:
        body.append("</ul>"); in_list = False
    if line.startswith("# "):
        body.append(f"<h1>{inline(line[2:])}</h1>")
    elif line.startswith("## "):
        body.append(f"<h2>{inline(line[3:])}</h2>")
    elif line.strip():
        cls = " class='meta'" if line.startswith("*") else ""
        body.append(f"<p{cls}>{inline(line)}</p>")
if in_list:
    body.append("</ul>")

tree = ""
for d in sorted(p for p in notes.iterdir() if p.is_dir()):
    tree += f"<div class='f'>&#9662; {html.escape(d.name)}</div>" if d == md.parent.parent else f"<div class='f'>&#9656; {html.escape(d.name)}</div>"
    if d == md.parent.parent:
        for sub in sorted(p for p in d.iterdir() if p.is_dir()):
            tree += f"<div class='f s'>&#9662; {html.escape(sub.name)}</div>" if sub == md.parent else f"<div class='f s'>&#9656; {html.escape(sub.name)}</div>"
            if sub == md.parent:
                tree += f"<div class='f sel ss'>{html.escape(md.stem)}</div>"

page = f"""<!doctype html><meta charset=utf-8><style>
html,body{{margin:0;width:1100px;height:700px;background:#1e1e2e;color:#cdd6f4;font-family:Inter,'DejaVu Sans',sans-serif;overflow:hidden}}
.side{{position:absolute;left:0;top:0;bottom:0;width:300px;background:#181825;border-right:1px solid #313244;padding:20px 0;font-size:15px;color:#a6adc8}}
.side .t{{padding:0 18px 14px;font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:#6c7086}}
.f{{padding:5px 18px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}} .s{{padding-left:36px}} .ss{{padding-left:54px}}
.sel{{background:#313244;color:#f5e0dc;border-left:3px solid #cba6f7;padding-left:51px}}
.main{{position:absolute;left:300px;right:0;top:0;bottom:0;padding:30px 54px;box-sizing:border-box}}
.crumb{{font-size:13px;color:#6c7086;margin-bottom:18px}}
h1{{font-size:32px;margin:0 0 8px;color:#f5e0dc}} h2{{font-size:21px;margin:22px 0 6px;color:#89b4fa}}
p{{font-size:17px;line-height:1.5;margin:6px 0}} p.meta{{color:#7f849c;font-size:15px}}
ul{{margin:4px 0;padding-left:22px;font-size:17px;line-height:1.55}} li.task{{list-style:none;margin-left:-22px}}
.cb{{display:inline-block;width:14px;height:14px;border:2px solid #6c7086;border-radius:4px;margin-right:10px;vertical-align:-2px}}
</style><div class=side><div class=t>Notes</div>{tree}</div>
<div class=main><div class=crumb>{html.escape(md.parent.parent.name)} / {html.escape(md.parent.name)}</div>{''.join(body)}</div>"""
Path(sys.argv[2]).write_text(page, encoding="utf-8")
