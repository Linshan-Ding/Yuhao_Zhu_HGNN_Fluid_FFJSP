#!/usr/bin/env python3
"""Author block, back-matter statements, title page, highlights and cover letter from submission.yaml (manuscript repository).

    python paper_assets/scripts/make_submission.py [--no-pdf]     # manuscript folder: PAPER_ROOT, else the sibling checkout

Writes  <paper>/frontmatter-authors.tex      (\\input by main.tex: CAS \\author, \\affiliation, \\cortext, \\shortauthors,
                                              and the CRediT, funding, competing-interest, data and AI statements)
        <paper>/submission/Title_Page.tex    (the title page in the layout of the authors' earlier submissions; with
                                              anonymous: true it also carries the CRediT roles, the competing-interest
                                              statement and the data statement with the repository address, which the
                                              reviewers' copy omits)
        <paper>/submission/Highlights.tex    (the highlights of main.tex as the separate file Elsevier asks for)
        <paper>/submission/Cover_Letter.tex  (paper_assets/templates/Cover_Letter.tpl.tex filled from the yaml)
and compiles the three PDFs with pdflatex; submission/ then holds these six files only. An author fact left empty in
submission.yaml is printed in red (\\missing{...}). The letter repeats the manuscript's declarations word for word,
takes its numbers from macros/results.tex and its citations ({cite:key,...}) from refs.bib, printed in APA style (7th
edition) like the reference list of the manuscript. All outputs are generated: edit submission.yaml.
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
    """One affiliation; the line breaks after the department, or after the field that break_after names in the yaml."""
    f = aff[t]
    city = " ".join(x for x in (f.get("city"), f.get("postcode")) if x)
    parts = [(k, esc(v)) for k, v in (("department", f.get("department")), ("institution", f.get("institution")),
                                      ("address", f.get("address")), ("city", city), ("country", f.get("country"))) if v]
    brk = f.get("break_after") or ("department" if f.get("institution") else "")
    return "".join(v + (".\\\\\n" if i == len(parts) else ",\\\\\n" if k == brk else ", ")
                   for i, (k, v) in enumerate(parts, 1))


blocks = []
for a in authors:
    star = "$^{*}$" if a.get("corresponding") else ""
    email = (f"\\href{{mailto:{a['email']}}}{{{esc(a['email'])}}}" if a.get("email") else fact(a, "email", "e-mail"))
    tel = f"Tel: {esc(a['tel'])}\\\\\n" if a.get("tel") else ""
    blocks.append("\\begin{minipage}{\\linewidth}\\centering\n"
                  f"{{\\bfseries {esc(a['name'])}{star}\\par}}\n"
                  + "".join(aff_lines(t) for t in a["affiliations"])
                  + tel + f"E-mail: {email}\\\\\nORCID: {fact(a, 'orcid', 'ORCID')}\\par\n"
                  "\\end{minipage}\\par\\vspace{0.9em}\n")
bios = "".join(f"{{\\bfseries {esc(a['name'])}}} {fact(a, 'bio', 'biography')}\\par\n\\vspace{{0.6em}}\n" for a in authors)
closing = [("Acknowledgments", funding_text)]
if cfg.get("anonymous"):         # double-anonymized review: the reviewers' copy prints only the data statement, without the address
    closing[:0] = [("CRediT authorship contribution statement", credit_text),
                   ("Declaration of competing interest",
                    statement("competing_interests", "") or "\\missing{competing interest statement}"),
                   ("Data availability", statement("data_availability", f"\\url{{{cfg.get('repository') or ''}}}")
                    or "\\missing{data availability statement}")]
# Overleaf compiles every document of a project under the job name "output". Each of the three files below therefore finds
# the auxiliary file of main.tex, whose TikZ commands it does not know, and stops without a PDF. None of them needs an
# auxiliary file, so they empty it before \begin{document} reads it.
OWN_AUX = r"""% Overleaf uses one auxiliary file for all documents of a project: empty it, main.tex leaves commands unknown here
\makeatletter\immediate\openout\@mainaux\jobname.aux \immediate\closeout\@mainaux\makeatother"""
page = r"""% Title page -- generated from submission.yaml (manuscript repository) by paper_assets/scripts/make_submission.py.
% Do not edit by hand: every author fact lives in submission.yaml. The page carries what identifies the authors:
% the by-line blocks, the biographies, the CRediT roles, the declaration of competing interest, the address of the
% repository and the acknowledgments.
\documentclass[12pt]{article}
<<own_aux>>
\usepackage[a4paper,margin=2.5cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{mathptmx}
\usepackage{xcolor}
\usepackage{setspace}
\setstretch{1.12}
\usepackage{xurl}
\usepackage[hidelinks]{hyperref}
\urlstyle{same}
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
<<closing>>
\end{document}
"""
for k, v in {"own_aux": OWN_AUX, "title": esc(title), "blocks": "".join(blocks), "s": "s" if len(corr) > 1 else "",
             "bios": bios, "closing": "\n".join(f"\\section*{{{h}}}\n{t}\n" for h, t in closing)}.items():
    page = page.replace(f"<<{k}>>", v)
out = PAPER / "submission"
out.mkdir(exist_ok=True)
(out / "Title_Page.tex").write_text(page, encoding="utf-8")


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


# ---------------------------------------------------------------- highlights: a file of its own, without author names
main_src = re.sub(r"(?<!\\)%.*", "", (PAPER / "main.tex").read_text(encoding="utf-8"))
results = (PAPER / "macros" / "results.tex").read_text(encoding="utf-8")


def number(m: re.Match) -> str:
    """A macro of macros/results.tex as its value, so that the file compiles on its own; any other command stays."""
    d = re.search(r"\\newcommand\{\\" + m.group(1) + r"\}\{", results)
    return braced(results, d.end() - 1)[0] if d else m.group(0)


hl = re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", main_src, re.S)
if not hl:
    sys.exit("[FAIL] main.tex has no highlights environment")
highlights = [re.sub(r"\s+", " ", re.sub(r"\\([A-Za-z]+)(?:\{\})?", number, x)).strip()
              for x in hl.group(1).split("\\item")[1:]]
(out / "Highlights.tex").write_text(r"""% Highlights -- generated from the highlights of main.tex by paper_assets/scripts/make_submission.py. Do not edit by hand.
\documentclass[12pt]{article}
<<own_aux>>
\usepackage[a4paper,margin=2.5cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{mathptmx}
\usepackage{setspace}
\setstretch{1.12}
\setlength{\parindent}{0pt}
\pagestyle{empty}

\begin{document}

{\large\bfseries Highlights\par}
\vspace{0.8em}
<<title>>\par
\begin{itemize}
<<items>>
\end{itemize}

\end{document}
""".replace("<<own_aux>>", OWN_AUX).replace("<<title>>", esc(title))
    .replace("<<items>>", "\n".join(f"\\item {x}" for x in highlights)), encoding="utf-8")


# ---------------------------------------------------------------- cover letter
BIB = (PAPER / "refs.bib").read_text(encoding="utf-8")


def sentence_case(title: str) -> str:
    """Lower case outside braces except for the first letter and the letter after a colon, as the bibliography style does."""
    out_, depth, keep = [], 0, True
    for c in title:
        depth += (c == "{") - (c == "}")
        out_.append(c if depth or keep else c.lower())
        if c.strip():
            keep = c == ":"
    return "".join(out_)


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
        name = fm.group(1).lower()
        f[name] = re.sub(r"\s+", " ", re.sub(r"(?<!\\)[{}]", "", sentence_case(val) if name == "title" else val)).strip()
        sep = re.compile(r"\s*,").match(BIB, i)
        if not sep:
            break
        i = sep.end()
    lack = [k for k in ("author", "year", "title") if not f.get(k)]
    if lack:
        sys.exit(f"[FAIL] refs.bib entry {key} lacks {lack}: the letter cites it by author and year")
    return f


def name_parts(author: str) -> tuple[str, str]:
    """Surname and given names of one author of a refs.bib entry."""
    author = author.strip()
    if "," in author:
        sur, given = author.split(",", 1)
        return sur.strip(), given.strip()
    return author.split()[-1], " ".join(author.split()[:-1])


def cite_inline(e: dict) -> str:
    """APA in parentheses: Surname, 2025; Surname & Surname, 2025; Surname et al., 2025."""
    people = [name_parts(a)[0] for a in e["author"].split(" and ")]
    return (people[0] if len(people) == 1 else " \\& ".join(people) if len(people) == 2 else f"{people[0]} et al.") + f", {e['year']}"


def initials(given: str) -> str:
    """APA initials: Paolo -> P., J. N. -> J. N., Zi-Qi -> Z.-Q."""
    return "~".join("-".join(p[0] + "." for p in part.split("-") if p) for part in given.split())


def order(e: dict) -> tuple:
    """The order of the reference list: authors, then year."""
    return [tuple(x.lower() for x in name_parts(a)) for a in e["author"].split(" and ")], e["year"]


def apa_ref(e: dict) -> str:
    """APA, 7th edition: Surname, I., & Surname, I. (Year). Title. Journal, volume(issue), pages. https://doi.org/..."""
    names = [", ".join(x for x in (sur, initials(given)) if x) for sur, given in map(name_parts, e["author"].split(" and "))]
    if len(names) > 20:
        names = [", ".join(names[:19]) + ", \\dots{} " + names[-1]]
    who = names[0] if len(names) == 1 else ", ".join(names[:-1]) + ", \\& " + names[-1]
    pages = e.get("pages", "")
    if e.get("journal"):
        where = f"\\emph{{{e['journal']}}}"
        if e.get("volume"):
            where += f", \\emph{{{e['volume']}}}" + (f"({e['number']})" if e.get("number") else "")
        if pages:
            where += ", " + (pages if re.search(r"[-,+]", pages) else f"Article {pages}")
    else:
        where = (f"In \\emph{{{e.get('booktitle', '')}}}" + (f" (pp.~{pages})" if pages else "")
                 + (f". {e['publisher']}" if e.get("publisher") else ""))
    link = f"https://doi.org/{e['doi']}" if e.get("doi") else e.get("url", "")
    return f"{who} ({e['year']}). {e['title'].rstrip('.')}. {where}." + (f" \\url{{{link}}}" if link else "")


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
            entries = sorted((bib_entry(k.strip()) for k in part[6:-1].split(",") if k.strip()), key=order)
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
    refs = ("\\clearpage\n{\\bfseries References}\\par\n\\small\\raggedright\n"
            + "".join(f"\\hangindent=2em {apa_ref(e)}\\par\n" for e in sorted(cited.values(), key=order)))
today = dt.date.today()
date = cfg.get("date") or f"{today.day} {today:%B %Y}"
letter = (Path(__file__).resolve().parents[1] / "templates" / "Cover_Letter.tpl.tex").read_text(encoding="utf-8")
for k, v in {"own_aux": OWN_AUX, "date": "" if date == "none" else f"{esc(date)}\n\n",
             "editor": esc(cfg.get("editor") or "Editor"),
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
print(f"[OK] frontmatter-authors.tex and Title_Page.tex, Highlights.tex and Cover_Letter.tex in submission/ written "
      f"({len(highlights)} highlights, letter body {words} words, signed by {signer['name']})")
if not 300 <= words <= 420:
    print(f"[WARN] the letter body should hold 300-420 words to fit one page; shorten or extend cover_letter in "
          f"submission.yaml (check.py --submission fails above 420)")
if missing:
    print("[NOTE] empty author facts (red on the title page): " + "; ".join(missing))
if not args.no_pdf:
    for stem in ("Title_Page", "Highlights", "Cover_Letter"):
        # the first run starts as on Overleaf after main.tex: with an auxiliary file that holds commands of another document
        (out / f"{stem}.aux").write_text("\\savepicturepage{pgfid1}{1}\n", encoding="utf-8")
        for _ in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=out,
                               capture_output=True, text=True)
            log = (out / f"{stem}.log").read_text(errors="replace")
            if r.returncode != 0 or "\n!" in log:
                sys.exit(f"[FAIL] {stem}.tex did not compile; see submission/{stem}.log")
        pages = re.search(r"Output written on .*?\((\d+) page", log)
        print(f"[OK] submission/{stem}.pdf ({pages.group(1) if pages else '?'} pages)")
    for junk in out.iterdir():                         # submission/ holds the sources and their PDFs only
        if junk.suffix not in {".tex", ".pdf"}:
            junk.unlink()
