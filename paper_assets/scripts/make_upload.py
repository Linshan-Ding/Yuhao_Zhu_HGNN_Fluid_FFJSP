#!/usr/bin/env python3
"""The files to upload to Editorial Manager for double-anonymized review, collected in one folder.

    python paper_assets/scripts/make_upload.py [--out DIR]     # default: <paper>/upload (ignored by git)

Run it after make_submission.py and `latexmk -pdf main.tex`. It writes
    Cover_Letter.pdf, Title_Page.pdf, Highlights.tex     from <paper>/submission/
    Manuscript_anonymized.pdf                            the main.pdf of the manuscript folder
    LaTeX_source_anonymized.zip                          the same manuscript as one folder without subfolders

Editorial Manager cannot process LaTeX files in subfolders, and the repository names its authors. The archive therefore
holds one main.tex (every \\input written out, the branch of the anonymized version kept, no comments, the result macros
that the text uses), the figures, the class and style files, main.bbl and the cited entries of refs.bib. The script
compiles the archive in a temporary folder and stops unless the text equals that of main.pdf, and it searches every file
for the facts of submission.yaml that identify the authors.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pymupdf
import yaml

CODE = Path(__file__).resolve().parents[2]
sibling = CODE.parent / "yuhao_zhu_ffjsp_order_gnn_fluid_model"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--paper", type=Path, default=Path(os.environ.get("PAPER_ROOT") or sibling))
ap.add_argument("--out", type=Path, default=None)
args = ap.parse_args()
PAPER = args.paper.resolve()
OUT = (args.out or PAPER / "upload").resolve()
cfg = yaml.safe_load((PAPER / "submission.yaml").read_text(encoding="utf-8"))


def without_comments(tex: str) -> str:
    """Comment lines go; a comment after text shrinks to its % sign, which still ends the line without a space."""
    kept = [ln for ln in tex.splitlines() if not re.match(r"\s*%", ln)]
    return "\n".join(re.sub(r"(?<!\\)%.*", "%", ln) for ln in kept) + "\n"


def anonymized(tex: str) -> str:
    """Of \\ifnum\\theblind>0\\relax A \\else B \\fi only A (neither branch holds another conditional)."""
    def first(m: re.Match) -> str:
        if re.search(r"\\if[A-Za-z@]*", m.group(1) + m.group(2)):
            sys.exit("[FAIL] a conditional inside the anonymity switch: resolve it by hand")
        return m.group(1)
    return re.sub(r"\\ifnum\\theblind>0\\relax(.*?)\\else\b(.*?)\\fi\b", first, tex, flags=re.S)


def written_out(name: str) -> str:
    """The file with every \\input replaced by what it reads. \\input ends with two line ends, its own and that of the file:
    after a table the second one is a space in the line of the table, and the spacing below the table depends on it."""
    def body(m: re.Match) -> str:
        tex = written_out(m.group(1).removesuffix(".tex") + ".tex").rstrip("\n")
        return tex + (" {}\n" if tex.endswith("\\end{tabular*}") else "\n")
    return re.sub(r"[ \t]*\\input\{([^}]+)\}[ \t]*\n?", body, anonymized(without_comments((PAPER / name).read_text(encoding="utf-8"))))


def pdf_text(pdf: Path) -> str:
    return subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout


for f in ("main.pdf", "main.bbl", "submission/Cover_Letter.pdf", "submission/Title_Page.pdf", "submission/Highlights.tex"):
    if not (PAPER / f).exists():
        sys.exit(f"[FAIL] {f} not found: run make_submission.py and latexmk -pdf main.tex first")
if not re.search(r"(?m)^\\documentclass\[[^\]]*doubleblind[^\]]*\]", (PAPER / "main.tex").read_text(encoding="utf-8")):
    sys.exit("[FAIL] main.tex is not in the anonymized version (class option doubleblind)")

# ---------------------------------------------------------------- one main.tex
main = written_out("main.tex")
used = set(re.findall(r"\\([A-Za-z]+)", re.sub(r"(?m)^\\newcommand\{\\[A-Za-z]+\}.*$", "", main)))
main = "\n".join(ln for ln in main.split("\n")
                 if not (m := re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{.*\}\s*$", ln)) or m.group(1) in used)
figures = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main)
main = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?\{)[^}]*/", r"\1", main)
cited = {k.strip() for g in re.findall(r"\\cite[A-Za-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", main) for k in g.split(",")}
entries = re.findall(r"(?ms)^@\w+\{[^,]+,.*?^\}", (PAPER / "refs.bib").read_text(encoding="utf-8"))
bib = "\n\n".join(e for e in entries if re.match(r"@\w+\{\s*([^,\s]+)", e).group(1) in cited) + "\n"
if re.search(r"\\input\b|theblind|\\paper[a-z]+\b", main):
    sys.exit("[FAIL] main.tex of the archive still reads a file or an author macro")

with tempfile.TemporaryDirectory() as tmp:
    src, build = Path(tmp) / "source", Path(tmp) / "build"
    src.mkdir()
    (src / "main.tex").write_text(main, encoding="utf-8")
    (src / "refs.bib").write_text(bib, encoding="utf-8")
    for f in ["main.bbl", *sorted(p.name for p in PAPER.glob("cas-*"))] + figures:
        if (src / Path(f).name).exists():
            sys.exit(f"[FAIL] two files of the archive would be called {Path(f).name}")
        shutil.copy2(PAPER / f, src / Path(f).name)

    # ------------------------------------------------------------ nothing in it names the authors
    facts = [x for a in cfg["authors"] for x in (a["name"], a.get("email"), a.get("orcid"), a.get("tel"))]
    facts += [cfg.get("repository"), str(cfg.get("repository")).rsplit("/", 1)[-1], *re.findall(r"\b(?=\S*\d)[0-9A-Z]{7,}(?:\([0-9A-Z]+\)[0-9A-Z]+)?", " ".join(cfg["funding"]))]
    facts += [f["institution"] for f in cfg["affiliations"].values() if f.get("institution")]
    for f in sorted(src.iterdir()) + [PAPER / "main.pdf", PAPER / "submission" / "Highlights.tex"]:
        if f.suffix == ".pdf":
            doc = pymupdf.open(f)
            text = str(doc.metadata) + "".join(p.get_text() + str(p.get_links()) for p in doc)
            text += "".join(doc.xref_object(x) for x in range(1, doc.xref_length()))
        else:
            text = f.read_text(encoding="utf-8", errors="replace")
        text = re.sub(r"\s+", " ", text)
        hits = [x for x in facts if x and str(x).lower() in text.lower()]
        if hits:
            sys.exit(f"[FAIL] {f.name} identifies the authors: {len(hits)} fact(s) of submission.yaml found")

    # ------------------------------------------------------------ it compiles to the same text
    shutil.copytree(src, build)
    (build / "main.bbl").unlink()                       # BibTeX has to rebuild it from the shortened refs.bib
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=build,
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit("[FAIL] the archive does not compile:\n" + "\n".join(r.stdout.splitlines()[-15:]))
    if pdf_text(build / "main.pdf") != pdf_text(PAPER / "main.pdf"):
        sys.exit("[FAIL] the archive prints another text than main.pdf: rebuild main.pdf with latexmk and run again")
    if (build / "main.bbl").read_text(encoding="utf-8") != (src / "main.bbl").read_text(encoding="utf-8"):
        sys.exit("[FAIL] main.bbl is not up to date: rebuild main.pdf with latexmk and run again")

    # ------------------------------------------------------------ write the folder
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("Cover_Letter.pdf", "Title_Page.pdf", "Highlights.tex"):
        shutil.copy2(PAPER / "submission" / name, OUT / name)
    shutil.copy2(PAPER / "main.pdf", OUT / "Manuscript_anonymized.pdf")
    with zipfile.ZipFile(OUT / "LaTeX_source_anonymized.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(src.iterdir()):
            z.write(f, f.name)
    print(f"[OK] {OUT}: {', '.join(sorted(p.name for p in OUT.iterdir()))}")
    print(f"[OK] archive of {len(list(src.iterdir()))} files without subfolders, {len(cited)} references, "
          f"same text as main.pdf, no author facts")
