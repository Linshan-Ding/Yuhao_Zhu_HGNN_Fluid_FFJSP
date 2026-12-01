"""Build a portable HTML reading copy and a hash manifest for the analysis report."""
from pathlib import Path
import base64
import hashlib
import json
import re

import markdown

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
SOURCE = DOCS / "RESULTS_ANALYSIS.md"
TARGET = DOCS / "RESULTS_ANALYSIS.html"

body = markdown.markdown(SOURCE.read_text(encoding="utf-8"),
                         extensions=["tables", "fenced_code", "toc"],
                         extension_configs={"toc": {"permalink": False}})


def embed(match):
    path = DOCS / match.group(1)
    if path.suffix != ".png" or not path.is_file():
        raise ValueError(f"Missing report image: {path}")
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return 'src="data:image/png;base64,' + data + '"'


body = re.sub(r'src="([^"]+)"', embed, body)
html = '''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>正式实验结果分析报告</title>
<style>
:root{color-scheme:light;font-family:"Microsoft YaHei","Noto Sans CJK SC",system-ui,sans-serif;color:#1d2939;background:#f3f5f7}
body{max-width:1120px;margin:36px auto;padding:42px 56px;background:white;box-shadow:0 4px 28px #0001;line-height:1.85}
h1{font-size:30px;line-height:1.4;border-bottom:4px solid #086788;padding-bottom:18px;margin-top:0}
h2{font-size:23px;margin-top:2.4em;border-bottom:1px solid #cbd5df;padding-bottom:9px}
h3{font-size:19px;margin-top:1.8em}p,li{font-size:15px}strong{color:#153e52}a{color:#086788;text-decoration:none}a:hover{text-decoration:underline}
table{width:100%;border-collapse:collapse;margin:20px 0;font-size:13px;line-height:1.6;font-variant-numeric:tabular-nums}
th{background:#174c63;color:white;text-align:left;font-weight:600}td,th{padding:9px 11px;border-bottom:1px solid #dbe3ea;vertical-align:top}tr:nth-child(even){background:#f5f8fa}
img{display:block;max-width:100%;height:auto;margin:25px auto}code{font-family:Consolas,monospace;font-size:.9em;overflow-wrap:anywhere;background:#f1f4f7;padding:2px 4px}
pre{background:#f1f4f7;padding:18px;overflow-x:auto;line-height:1.5}pre code{padding:0;overflow-wrap:normal}li{margin-bottom:8px}
@media(max-width:800px){body{margin:0;padding:22px}table{display:block;overflow-x:auto}h1{font-size:25px}}
@media print{body{margin:0;padding:0;box-shadow:none;max-width:none}h2,h3{break-after:avoid}tr,img{break-inside:avoid}a{color:inherit}table{font-size:10px}}
</style></head><body>''' + body + '</body></html>'
TARGET.write_text(html, encoding="utf-8")

# Verify all relative links in the Markdown, including images and data sources.
links = re.findall(r'\]\(([^)]+)\)', SOURCE.read_text(encoding="utf-8"))
broken = [x for x in links if not x.startswith(("http:", "https:", "#"))
          and not (DOCS / x.split("#")[0]).exists()]
if broken:
    raise ValueError(f"Broken report links: {broken}")
files = [SOURCE, TARGET] + sorted(p for p in HERE.iterdir()
    if p.is_file() and p.name != "deliverable_manifest.json")
manifest = dict(analysis_date="2026-10-13", relative_links_checked=len(links),
    figures_visually_checked=["01_main_comparison", "02_generalization", "03_learning_and_stability", "04_sensitivity"],
    hash_convention="Raw bytes SHA-256 of deliverables; source audit uses repository normalization.",
    files={p.relative_to(DOCS).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
(HERE / "deliverable_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(dict(html=str(TARGET), links_checked=len(links), files=len(files)), ensure_ascii=False))
