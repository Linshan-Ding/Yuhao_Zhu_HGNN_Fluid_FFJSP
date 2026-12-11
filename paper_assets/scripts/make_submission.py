#!/usr/bin/env python3
"""Author block, back-matter statements, title page and cover letter from submission.yaml (manuscript repository).

    python paper_assets/scripts/make_submission.py [--no-pdf]     # manuscript folder: PAPER_ROOT, else the sibling checkout

Writes  <paper>/frontmatter-authors.tex      (\\input by main.tex: CAS \\author, \\affiliation, \\cortext, \\shortauthors,
                                              and the CRediT, funding, competing-interest, data and AI statements)
        <paper>/submission/Title_Page.tex    (the title page in the layout of the authors' earlier submissions)
        <paper>/submission/Cover_Letter.tex  (paper_assets/templates/Cover_Letter.tpl.tex filled from the yaml)
and compiles both PDFs with pdflatex; submission/ then holds these four files only. An author fact left empty in
submission.yaml is printed in red (\\missing{...}). The letter repeats the manuscript's declarations word for word,
takes its numbers from macros/results.tex and its citations ({cite:key,...}) from refs.bib. All outputs are
generated: edit submission.yaml.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stylecheck import prose_of  # noqa: E402  (the letter word count of check.py item 28)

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
# declarations: the same sentences in the back matter of main.tex and in the cover letter
decl = cfg.get("declarations") or {}


def statement(key: str, repo: str) -> str:
    """A declaration of submission.yaml as one line of LaTeX, with {repository} printed as the given link."""
    text = re.sub(r"\s+", " ", str(decl.get(key) or "")).strip()
    return esc(text).replace("{repository}", repo)


for key, name, label in (("competing_interests", "paperinterests", "competing interest statement"),
                         ("data_availability", "paperdata", "data availability statement"),
                         ("ai_use", "paperaiuse", "generative AI statement")):
    text = statement(key, "\\url{\\paperrepo}") or f"\\missing{{{label}}}"
    lines.append(f"\\newcommand{{\\{name}}}{{{text}}}")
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


# ---------------------------------------------------------------- cover letter
def braced(text: str, start: int) -> tuple[str, int]:
    """The content of the brace group opening at text[start] == '{' and the index just after it."""
    depth, i = 0, start
    while i < len(text):
        if text[i] == "{" and text[i - 1:i] != "\\":
            depth += 1
        elif text[i] == "}" and text[i - 1:i] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
        i += 1
    return text[start + 1:], len(text)


BIB = (PAPER / "refs.bib").read_text(encoding="utf-8")


def bib_entry(key: str) -> dict:
    """Fields of one refs.bib entry, read brace by brace (several fields on a line and {F}lexible both read right)."""
    m = re.search(r"@\w+\s*\{\s*" + re.escape(key) + r"\s*,", BIB)
    if not m:
        sys.exit(f"[FAIL] cover letter cites {key}, which is not in refs.bib")
    f, i, field = {"key": key}, m.end(), re.compile(r"\s*([A-Za-z_]+)\s*=\s*")
    while (fm := field.match(BIB, i)) and fm.end() < len(BIB):
        i = fm.end()
        if BIB[i] == "{":
            val, i = braced(BIB, i)
        elif BIB[i] == '"':
            j = BIB.find('"', i + 1)
            val, i = BIB[i + 1:j], j + 1
        else:
            vm = re.compile(r"[^,}\s]*").match(BIB, i)
            val, i = vm.group(0), vm.end()
        f[fm.group(1).lower()] = re.sub(r"\s+", " ", re.sub(r"(?<!\\)[{}]", "", val)).strip()
        sep = re.compile(r"\s*,").match(BIB, i)
        if not sep:
            break
        i = sep.end()
    lack = [k for k in ("author", "year", "title") if not f.get(k)]
    if lack:
        sys.exit(f"[FAIL] refs.bib entry {key} lacks {lack}: the letter cites it by author and year")
    return f


def surname(author: str) -> str:
    author = author.strip()
    return author.split(",")[0].strip() if "," in author else author.split()[-1]


def cite_inline(e: dict) -> str:
    people = [surname(a) for a in e["author"].split(" and ")]
    who = people[0] if len(people) == 1 else (f"{people[0]} and {people[1]}" if len(people) == 2 else f"{people[0]} et al.")
    return f"{who}, {e['year']}"


def initials(given: str) -> str:
    """Elsevier initials: Paolo -> P., J. N. -> J.N., Zi-Qi -> Z.-Q."""
    return "".join("-".join(p[0] + "." for p in part.split("-") if p) for part in given.split())


def harvard_ref(e: dict) -> str:
    """Elsevier author-year style: Surname, I., Surname, I., Year. Title. Journal Volume, pages."""
    names = []
    for a in e["author"].split(" and "):
        a = a.strip()
        sur, given = ([x.strip() for x in a.split(",", 1)] if "," in a else (a.split()[-1], " ".join(a.split()[:-1])))
        names.append(f"{sur}, {initials(given)}")
    where = " ".join(x for x in (e.get("journal") or e.get("booktitle", ""), e.get("volume", "")) if x)
    tail = ", ".join(x for x in (where, e.get("pages", "")) if x)
    return f"{', '.join(names)}, {e['year']}. {e['title'].rstrip('.')}." + (f" {tail}." if tail else "")


cl = cfg.get("cover_letter") or {}
journal = f"\\journalname{{{esc(cfg['journal'])}}}"
cited: dict[str, dict] = {}


def letter_text(text) -> str:
    """Sentences of the yaml as LaTeX: whitespace folded, {journal} and {cite:key,...} resolved, the rest escaped."""
    out_parts = []
    for part in re.split(r"(\{cite:[^}]*\}|\{journal\})", re.sub(r"\s+", " ", str(text or "")).strip()):
        if part == "{journal}":
            out_parts.append(journal)
        elif part.startswith("{cite:"):
            entries = [bib_entry(k.strip()) for k in part[6:-1].split(",") if k.strip()]
            cited.update((e["key"], e) for e in entries)
            out_parts.append("(" + "; ".join(cite_inline(e) for e in entries) + ")")
        else:
            out_parts.append(esc(part))
    return "".join(out_parts)


def paragraph(items: list) -> str:
    """One paragraph; a sentence with an author-year list sits on its own line, exempt from the semicolon rule."""
    lines_, run = [], []
    for item in items:
        t = letter_text(item)
        if not t:
            continue
        if "{cite:" in str(item):
            if run:
                lines_.append(" ".join(run))
                run = []
            lines_.append(t + " % style-exempt: author-year citation list")
        else:
            run.append(t)
    if run:
        lines_.append(" ".join(run))
    return "\n".join(lines_)


for need in ("problem", "idea", "components", "result", "fit", "significance"):
    if not cl.get(need):
        sys.exit(f"[FAIL] submission.yaml: cover_letter.{need} is empty")
summary = paragraph([cl["problem"], cl["idea"], *cl["components"], cl["result"]])
fit = paragraph([*cl["fit"], cl["significance"]])
letter_decl = []
for key in decl.get("letter") or ["originality", "all_authors_approved", "competing_interests", "data_availability", "ai_use"]:
    if key == "originality" and decl.get("originality", True):
        letter_decl.append("We confirm that this work is original, has not been published elsewhere and is not under "
                           "consideration by another journal.")
    elif key == "all_authors_approved" and decl.get("all_authors_approved", True):
        letter_decl.append(f"All authors have approved the manuscript and agree with its submission to {journal}.")
    elif key not in ("originality", "all_authors_approved"):
        text = statement(key, f"\\url{{{cfg.get('repository') or ''}}}")
        letter_decl.append(text or f"\\missing{{{key.replace('_', ' ')} statement}}")
reviewers = ""
if cl.get("suggested_reviewers"):
    items = "".join(f"  \\item {esc(r['name'])}, {esc(r['affiliation'])}, {esc(r['email'])}. {esc(r.get('reason', ''))}\n"
                    for r in cl["suggested_reviewers"])
    reviewers = "We suggest the following reviewers.\n\\begin{itemize}\n" + items + "\\end{itemize}\n\n"
if cl.get("excluded_reviewers"):
    items = ", ".join(f"{esc(r['name'])} ({esc(r.get('reason', ''))})" for r in cl["excluded_reviewers"])
    reviewers += f"We ask that the following individuals not be invited to review this manuscript: {items}.\n\n"
signer = next((a for a in authors if a["name"] == cfg.get("signatory")), corr[0] if corr else authors[0])
sa = aff[signer["affiliations"][0]]
place = ", ".join(x for x in (esc(sa.get("address", "")), " ".join(x for x in (esc(sa.get("city", "")), esc(sa.get("postcode", ""))) if x),
                              esc(sa.get("country", ""))) if x)
signature = (f"{esc(signer['name'])}\\\\[0.2em]\n"
             + (f"{esc(signer['role_title'])}\\\\\n" if signer.get("role_title") else "")
             + ", ".join(x for x in (esc(sa.get("department", "")), esc(sa.get("institution", ""))) if x) + ",\\\\\n"
             + place + ".\\\\\n"
             + (f"Tel: {esc(signer['tel'])}\\\\\n" if signer.get("tel") else "")
             + "E-mail: " + (f"\\href{{mailto:{signer['email']}}}{{{esc(signer['email'])}}}" if signer.get("email")
                             else "\\missing{e-mail}") + "\n")
refs = ""
if cited:
    order = sorted(cited.values(), key=lambda e: (surname(e["author"].split(" and ")[0]).lower(), e["year"]))
    refs = "\\vspace{1.4em}\n{\\bfseries References}\\par\n\\small\n" + "".join(harvard_ref(e) + "\\par\n" for e in order)
today = dt.date.today()
letter = (Path(__file__).resolve().parents[1] / "templates" / "Cover_Letter.tpl.tex").read_text(encoding="utf-8")
for k, v in {"date": esc(cfg.get("date") or f"{today.day} {today:%B %Y}"), "editor": esc(cfg.get("editor") or "Editor"),
             "title": esc(title), "article_type": esc(cfg.get("article_type") or "research article"),
             "journal": esc(cfg["journal"]), "summary": summary, "fit": fit, "declarations": " ".join(letter_decl),
             "reviewers": reviewers, "signatory_block": signature, "references": refs}.items():
    letter = letter.replace(f"<<{k}>>", v)
left = re.findall(r"<<[a-z_]+>>", letter)
if left:
    sys.exit(f"[FAIL] unfilled slots in the cover letter: {sorted(set(left))}")
(out / "Cover_Letter.tex").write_text(letter, encoding="utf-8")
body = re.search(r"Dear .*?,(.*?)Yours sincerely", letter, re.S).group(1)
words = len(re.findall(r"[A-Za-z]{2,}", prose_of(body)))
print(f"[OK] frontmatter-authors.tex, submission/Title_Page.tex and submission/Cover_Letter.tex written "
      f"(letter body {words} words, signed by {signer['name']})")
if not 300 <= words <= 420:
    print(f"[WARN] the letter body should hold 300-420 words to fit one page; shorten or extend cover_letter in "
          f"submission.yaml (check.py --submission fails above 420)")
if missing:
    print("[NOTE] empty author facts (red on the title page): " + "; ".join(missing))
if not args.no_pdf:
    for stem in ("Title_Page", "Cover_Letter"):
        for _ in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{stem}.tex"], cwd=out, capture_output=True, text=True)
        log = (out / f"{stem}.log").read_text(errors="replace")
        if r.returncode != 0 or "\n!" in log:
            sys.exit(f"[FAIL] {stem}.tex did not compile; see submission/{stem}.log")
        pages = re.search(r"Output written on .*?\((\d+) page", log)
        print(f"[OK] submission/{stem}.pdf ({pages.group(1) if pages else '?'} pages)")
    for junk in out.iterdir():                         # submission/ holds the two sources and the two PDFs only
        if junk.suffix not in {".tex", ".pdf"}:
            junk.unlink()
