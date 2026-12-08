#!/usr/bin/env python3
"""Author block and title page from submission.yaml (manuscript repository).

    python paper_assets/scripts/make_submission.py [--no-pdf]     # manuscript folder: PAPER_ROOT, else the sibling checkout

Writes  <paper>/frontmatter-authors.tex      (\\input by main.tex: CAS \\author, \\affiliation, \\cortext, \\shortauthors)
        <paper>/submission/Title_Page.tex    (the title page in the layout of the authors' earlier submissions)
and compiles Title_Page.pdf with pdflatex. An author fact left empty in submission.yaml is printed in red on the
title page (\\missing{...}) and left out of the manuscript. Both outputs are generated: edit submission.yaml.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

CODE = Path(__file__).resolve().parents[2]


def default_paper() -> Path:
    if os.environ.get("PAPER_ROOT"):
        return Path(os.environ["PAPER_ROOT"])
    for c in (CODE.parent / "yuhao_zhu_ffjsp_order_gnn_fluid_model", CODE.parent / "paper"):
        if (c / "main.tex").exists():
            return c
    return CODE.parent / "paper"


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--paper", type=Path, default=default_paper())
ap.add_argument("--no-pdf", action="store_true")
args = ap.parse_args()
PAPER = args.paper.resolve()
cfg = yaml.safe_load((PAPER / "submission.yaml").read_text(encoding="utf-8"))


def esc(s: str) -> str:
    """Escape plain text; text that already carries LaTeX commands (bios) is passed through."""
    s = str(s or "")
    if "\\" in s:
        return s
    return s.replace("&", "\\&").replace("_", "\\_").replace("%", "\\%").replace("#", "\\#")


def title_from_main() -> str:
    src = re.sub(r"(?<!\\)%.*", "", (PAPER / "main.tex").read_text(encoding="utf-8"))
    m = re.search(r"\\title\[[^\]]*\]\{(.*?)\}\s*\n", src, re.S)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


title = title_from_main()
if re.sub(r"\s+", " ", cfg["title"]).strip() != title:
    sys.exit(f"[FAIL] submission.yaml title differs from main.tex:\n  yaml: {cfg['title']}\n  main: {title}")
aff, authors = cfg["affiliations"], cfg["authors"]
tags = {k: str(i + 1) for i, k in enumerate(aff)}
missing = []

# ---------------------------------------------------------------- manuscript author block (Elsevier CAS)
lines = ["% generated from submission.yaml by paper_assets/scripts/make_submission.py -- do not edit"]
for a in authors:
    opt = f"[orcid={a['orcid']}]" if a.get("orcid") else ""
    line = f"\\author[{','.join(tags[t] for t in a['affiliations'])}]{{{esc(a['name'])}}}{opt}"
    if a.get("corresponding"):
        line += "\\cormark[1]"
    if a.get("email"):
        line += f"\\ead{{{a['email']}}}"
    lines.append(line)
for k, f in aff.items():
    org = ", ".join(x for x in (f.get("department"), f.get("institution")) if x)
    parts = [f"organization={{{esc(org)}}}"]
    for key in ("address", "city", "postcode", "country"):
        if f.get(key):
            parts.append(f"{'addressline' if key == 'address' else key}={{{esc(f[key])}}}")
    lines.append(f"\\affiliation[{tags[k]}]{{{', '.join(parts)}}}")
corr = [a for a in authors if a.get("corresponding")]
lines.append(f"\\cortext[1]{{Corresponding author{'s' if len(corr) > 1 else ''}.}}")
first = authors[0]["name"].split()
lines.append(f"\\shortauthors{{{first[0][0]}. {first[-1]} et~al.}}")
# back matter of main.tex: CRediT roles, funding sentence and repository, from the same yaml
funding_list = cfg.get("funding") or []
funding_text = ("This work was supported by " + esc(", ".join(funding_list[:-1]) + (" and " if len(funding_list) > 1 else "")
                + funding_list[-1]) + ".") if funding_list else "\\missing{funding statement}"
roles = [f"\\textbf{{{esc(a['name'])}:}} {esc(a['credit'])}." for a in authors if a.get("credit")]   # Elsevier: "Name: roles."
credit_text = " ".join(roles) if len(roles) == len(authors) else "\\missing{CRediT roles of every author (submission.yaml, field credit)}"
lines.append(f"\\newcommand{{\\paperfunding}}{{{funding_text}}}")
lines.append(f"\\newcommand{{\\paperrepo}}{{{cfg.get('repository') or ''}}}")
lines.append(f"\\newcommand{{\\papercredit}}{{{credit_text}}}")
(PAPER / "frontmatter-authors.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- title page
def fact(a: dict, key: str, label: str) -> str:
    if a.get(key):
        return esc(a[key])
    missing.append(f"{a['name']}: {label}")
    return f"\\missing{{{label}}}"


def aff_lines(t: str) -> str:
    f = aff[t]
    if f.get("institution"):
        head = f"{esc(f['department'])},\\\\\n" if f.get("department") else ""   # an institution without a department: one line
        rest = ", ".join(x for x in (esc(f["institution"]), esc(f.get("address", "")),
                                    " ".join(x for x in (esc(f.get("city", "")), esc(f.get("postcode", ""))) if x),
                                    esc(f.get("country", ""))) if x)
        return head + rest + ".\\\\\n"
    return ", ".join(x for x in (esc(f["department"]), esc(f.get("city", "")), esc(f.get("country", ""))) if x) + ".\\\\\n"


blocks = []
for a in authors:
    star = "$^{*}$" if a.get("corresponding") else ""
    email = (f"\\href{{mailto:{a['email']}}}{{{esc(a['email'])}}}" if a.get("email") else fact(a, "email", "e-mail"))
    tel = f"Tel: {esc(a['tel'])}\\\\\n" if a.get("tel") else ""
    blocks.append("\\begin{minipage}{\\linewidth}\\centering\n"
                  f"{{\\bfseries {esc(a['name'])}{star}\\par}}\n"
                  + "".join(aff_lines(t) for t in a["affiliations"])
                  + tel + f"E-mail: {email}\\quad ORCID: {fact(a, 'orcid', 'ORCID')}\\par\n"
                  "\\end{minipage}\\par\\vspace{0.9em}\n")
bios = "".join(f"{{\\bfseries {esc(a['name'])}}} {fact(a, 'bio', 'biography')}\\par\n\\vspace{{0.6em}}\n" for a in authors)
funding = cfg.get("funding") or []
ack = ""
if funding:
    ack = ("\\section*{Acknowledgments}\nThis work was supported by "
           + esc(", ".join(funding[:-1]) + (" and " if len(funding) > 1 else "") + funding[-1]) + ".\n")
page = r"""% Title page -- generated from submission.yaml (manuscript repository) by paper_assets/scripts/make_submission.py.
% Do not edit by hand: every author fact lives in submission.yaml. The page carries what identifies the authors:
% the by-line blocks, the biographies and the acknowledgments.
\documentclass[12pt]{article}
\usepackage[a4paper,margin=2.5cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{mathptmx}
\usepackage{xcolor}
\usepackage{setspace}
\setstretch{1.12}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.5em}
\pagestyle{empty}
\newcommand{\missing}[1]{\textcolor{red}{[#1]}}   % an author fact that is still empty in submission.yaml

\begin{document}

\begin{center}
{\large\bfseries <<title>>\par}
\vspace{1.4em}
<<blocks>>
\vspace{0.4em}
{\small $^{*}$Corresponding author<<s>>\par}
\end{center}
\vspace{1.4em}
<<bios>>
<<ack>>
\end{document}
"""
for k, v in {"title": esc(title), "blocks": "".join(blocks), "s": "s" if len(corr) > 1 else "",
             "bios": bios, "ack": ack}.items():
    page = page.replace(f"<<{k}>>", v)
out = PAPER / "submission"
out.mkdir(exist_ok=True)
(out / "Title_Page.tex").write_text(page, encoding="utf-8")
print(f"[OK] frontmatter-authors.tex and submission/Title_Page.tex written")
if missing:
    print("[NOTE] empty author facts (red on the title page): " + "; ".join(missing))
if not args.no_pdf:
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "Title_Page.tex"], cwd=out, capture_output=True, text=True)
    log = (out / "Title_Page.log").read_text(errors="replace")
    if r.returncode != 0 or "\n!" in log:
        sys.exit("[FAIL] Title_Page.tex did not compile; see submission/Title_Page.log")
    for junk in out.glob("Title_Page.*"):
        if junk.suffix not in {".tex", ".pdf"}:
            junk.unlink()
    print("[OK] submission/Title_Page.pdf")
