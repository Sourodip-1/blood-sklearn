"""Zero-dependency static HTML site builder for blood_sklearn/docs/ (GitHub Pages ready)."""

from pathlib import Path
import html
import re

DOCS = Path("/home/souro/Documents/Codes/webdev/blood_sklearn/docs")

NAV = [
    ("Overview", "README.md", "index.html"),
    ("Getting Started", "getting-started.md", "getting-started.html"),
    ("API Cheat Sheet", "api.md", "api.html"),
    ("Benchmarks", "benchmarks.md", "benchmarks.html"),
    ("Blood-Book & viz", "blood-book.md", "blood-book.html"),
]

TUTORIALS = [
    ("01 · Classification", "tutorials/01_classification.md", "tutorials/01_classification.html"),
    ("02 · Regression", "tutorials/02_regression.md", "tutorials/02_regression.html"),
    ("03 · Clustering & PCA", "tutorials/03_clustering_pca.md", "tutorials/03_clustering_pca.html"),
    ("04 · Pipelines & CV", "tutorials/04_pipelines_cv.md", "tutorials/04_pipelines_cv.html"),
    ("05 · GPU Backend", "tutorials/05_gpu_backend.md", "tutorials/05_gpu_backend.html"),
]

CSS = """
:root{--bg:#0b1120;--side:#0f172a;--card:#151f33;--bd:#243247;--fg:#e2e8f0;--mut:#94a3b8;--acc:#f43f5e;--teal:#14b8a6;--code:#050a14}
body.light{--bg:#f8fafc;--side:#ffffff;--card:#ffffff;--bd:#cbd5e1;--fg:#0f172a;--mut:#475569;--acc:#be123c;--teal:#0d9488;--code:#f1f5f9}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.62 system-ui,-apple-system,Segoe UI,sans-serif;display:flex;min-height:100vh}
nav.side{width:250px;flex:0 0 250px;background:var(--side);border-right:1px solid var(--bd);padding:18px 14px;position:sticky;top:0;height:100vh;overflow-y:auto}
.brand{display:flex;align-items:center;gap:8px;font-weight:800;font-size:15.5px;margin-bottom:14px;color:var(--fg);text-decoration:none}
.dot{width:10px;height:10px;border-radius:999px;background:var(--acc)}
.search{width:100%;padding:7px 10px;border-radius:7px;border:1px solid var(--bd);background:var(--bg);color:var(--fg);font:13px inherit;margin-bottom:14px}
.nav-h{font:700 11px/1 system-ui;text-transform:uppercase;letter-spacing:.08em;color:var(--mut);margin:14px 6px 6px}
nav.side a.link{display:block;padding:6px 10px;border-radius:7px;color:var(--fg);text-decoration:none;font-size:13.5px;margin-bottom:2px}
nav.side a.link:hover{background:var(--card)}
nav.side a.link.active{background:rgba(244,63,94,.14);color:var(--acc);font-weight:600}
.foot-btn{margin-top:16px;width:100%;padding:6px 10px;border-radius:7px;border:1px solid var(--bd);background:var(--card);color:var(--fg);cursor:pointer;font:12.5px inherit}
main{flex:1;min-width:0;max-width:900px;margin:0 auto;padding:34px 36px 80px}
h1{font-size:1.9em;margin:0 0 .5em;border-bottom:1px solid var(--bd);padding-bottom:.25em}
h2{font-size:1.3em;margin:1.5em 0 .45em}
h3{font-size:1.05em;margin:1.1em 0 .35em}
p,ul{margin:.55em 0}
a{color:var(--teal)}
code{background:var(--code);padding:1.5px 5px;border-radius:4px;font:13px ui-monospace,SFMono-Regular,Consolas,monospace}
.codewrap{position:relative;margin:.8em 0}
pre{background:var(--code);border:1px solid var(--bd);padding:13px 15px;border-radius:9px;overflow-x:auto;font:13px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;margin:0}
pre code{background:transparent;padding:0}
.copy{position:absolute;top:8px;right:8px;font:11.5px ui-monospace,monospace;padding:3px 8px;border-radius:6px;border:1px solid var(--bd);background:var(--card);color:var(--mut);cursor:pointer}
.copy:hover{color:var(--fg);border-color:var(--acc)}
table{border-collapse:collapse;width:100%;margin:.9em 0;font-size:13.5px}
th,td{border:1px solid var(--bd);padding:7px 10px;text-align:left}
th{background:var(--card)}
img{max-width:100%;border-radius:10px;border:1px solid var(--bd);margin:.6em 0}
svg{max-width:100%;height:auto;display:block;margin:.7em 0}
@media(max-width:780px){body{flex-direction:column}nav.side{width:100%;flex:none;height:auto;position:relative;border-right:none;border-bottom:1px solid var(--bd)}main{padding:20px 16px 60px}}
"""

JS = """
function filterNav(q){q=q.toLowerCase();document.querySelectorAll('nav.side a.link').forEach(a=>{a.style.display=a.textContent.toLowerCase().includes(q)?'block':'none';});}
function toggleTheme(){document.body.classList.toggle('light');localStorage.setItem('theme',document.body.classList.contains('light')?'light':'dark');}
if(localStorage.getItem('theme')==='light')document.body.classList.add('light');
document.addEventListener('click',e=>{if(!e.target.classList.contains('copy'))return;const code=e.target.parentElement.querySelector('code');navigator.clipboard.writeText(code.textContent);e.target.textContent='copied';setTimeout(()=>e.target.textContent='copy',1200);});
"""


def inline_md(s: str, prefix: str) -> str:
    esc = html.escape(s)
    esc = re.sub(r'!\[([^\]]*)\]\(([^)]+)\)', lambda m: f'<img alt="{m.group(1)}" src="{fix_href(m.group(2), prefix)}"/>', esc)
    esc = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', lambda m: f'<a href="{fix_href(m.group(2), prefix)}">{m.group(1)}</a>', esc)
    esc = re.sub(r'`([^`]+)`', r'<code>\1</code>', esc)
    esc = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', esc)
    esc = re.sub(r'\*([^*]+)\*', r'<em>\1</em>', esc)
    return esc


def fix_href(href: str, prefix: str) -> str:
    if href.startswith(("http://", "https://", "data:", "#")):
        return href
    if href.endswith(".md"):
        base = "index.html" if href == "README.md" else href[:-3] + ".html"
        return base
    return href


def md_to_html(src: str, prefix: str) -> str:
    lines = src.splitlines()
    out = []
    i = 0
    in_list = False
    while i < len(lines):
        ln = lines[i]
        # Pass raw inline SVG blocks straight through
        if ln.lstrip().startswith("<svg ") and ln.rstrip().endswith("</svg>"):
            if in_list:
                out.append("</ul>"); in_list = False
            out.append(ln)
            i += 1
            continue
        if ln.startswith("```"):
            if in_list:
                out.append("</ul>"); in_list = False
            lang = ln[3:].strip()
            buf = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                buf.append(html.escape(lines[i]))
                i += 1
            out.append(f'<div class="codewrap"><button class="copy">copy</button><pre><code class="lang-{html.escape(lang)}">' + "\n".join(buf) + '</code></pre></div>')
            i += 1
            continue
        if "|" in ln and i + 1 < len(lines) and re.match(r'^\|?[\s:-]+\|', lines[i + 1]):
            if in_list:
                out.append("</ul>"); in_list = False
            headers = [c.strip() for c in ln.strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            th = "".join(f"<th>{inline_md(h, prefix)}</th>" for h in headers)
            tb = "".join("<tr>" + "".join(f"<td>{inline_md(c, prefix)}</td>" for c in r) + "</tr>" for r in rows)
            out.append(f"<table><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table>")
            continue
        if ln.startswith("### "):
            if in_list: out.append("</ul>"); in_list = False
            out.append(f"<h3>{inline_md(ln[4:], prefix)}</h3>")
        elif ln.startswith("## "):
            if in_list: out.append("</ul>"); in_list = False
            out.append(f"<h2>{inline_md(ln[3:], prefix)}</h2>")
        elif ln.startswith("# "):
            if in_list: out.append("</ul>"); in_list = False
            out.append(f"<h1>{inline_md(ln[2:], prefix)}</h1>")
        elif ln.startswith("- "):
            if not in_list:
                out.append("<ul>"); in_list = True
            out.append(f"<li>{inline_md(ln[2:], prefix)}</li>")
        elif ln.strip() == "":
            if in_list: out.append("</ul>"); in_list = False
        else:
            if in_list: out.append("</ul>"); in_list = False
            out.append(f"<p>{inline_md(ln, prefix)}</p>")
        i += 1
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def render_page(title: str, body_html: str, active_out: str, depth: int) -> str:
    pfx = "../" * depth
    links = ['<div class="nav-h">Guide</div>']
    for label, _, out_rel in NAV:
        cls = "link active" if out_rel == active_out else "link"
        links.append(f'<a class="{cls}" href="{pfx}{out_rel}">{html.escape(label)}</a>')
    links.append('<div class="nav-h">Tutorials (.bbook)</div>')
    for label, _, out_rel in TUTORIALS:
        cls = "link active" if out_rel == active_out else "link"
        links.append(f'<a class="{cls}" href="{pfx}{out_rel}">{html.escape(label)}</a>')
    links.append('<button class="foot-btn" onclick="toggleTheme()">Toggle Light / Dark</button>')
    return (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{html.escape(title)} — blood_sklearn</title>'
        f'<link rel="stylesheet" href="{pfx}style.css"></head><body>'
        f'<nav class="side"><a class="brand" href="{pfx}index.html"><span class="dot"></span>blood_sklearn</a>'
        f'<input class="search" placeholder="Filter pages..." oninput="filterNav(this.value)"/>'
        + "".join(links)
        + f'</nav><main>{body_html}</main><script src="{pfx}app.js"></script></body></html>\n'
    )


def main():
    (DOCS / "style.css").write_text(CSS.strip() + "\n")
    (DOCS / "app.js").write_text(JS.strip() + "\n")
    all_pages = [(l, m, o, 0) for l, m, o in NAV] + [(l, m, o, 1) for l, m, o in TUTORIALS]
    for label, md_rel, out_rel, depth in all_pages:
        md_text = (DOCS / md_rel).read_text()
        body = md_to_html(md_text, "../" * depth)
        out_path = DOCS / out_rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(render_page(label, body, out_rel, depth))
        print(f"built {out_rel}")


if __name__ == "__main__":
    main()
