#!/usr/bin/env python3
"""Consistency, submission-limit and prose-style checks for the manuscript.

Run from the code repository root, after `latexmk -pdf main.tex` in the manuscript folder:

    python paper_assets/scripts/check.py                       # manuscript: PAPER_ROOT, else the sibling checkout
    python paper_assets/scripts/check.py --paper ../my-paper --venue ieee-trans
    python paper_assets/scripts/check.py --zh ../paper/zh-draft.tex      # Chinese blueprint: style checks only
    python paper_assets/scripts/check.py --submission ../paper/submission

Checks (new checks are folded into the existing items; the numbering is shared with the sister skills)
  1. references and names resolve: every \\ref / \\eqref / \\cref target has a matching \\label; the manuscript
     folder holds one root document (main.tex); no symbol of the notation registry has two meanings; no
     code-side name of the glossary appears in the prose
  2. everything numbered is used: every float and every numbered equation is cited by a reference, and every
     algorithm states its input and output and is written at the level of the code
  3. every \\includegraphics target exists on disk, and every data figure among them has a closed
     axes frame (all four sides; an exception carries `% frame-exempt: <reason>` on its line)
  4. every statement has its source: every \\cite key exists in the bibliography, and every qualitative claim
     listed in the fact lists ([A1], [A2], ...) has an assertion in make_tables.py
  5. every bibliography entry is cited
  6. newly generated figures are included without a scaling key
  7. no LaTeX error and no undefined reference or citation remains in main.log
  8. overfull boxes worse than 2 pt
  9. floats stay in place: no float carries a position specifier, and no float is set after the next
     section has started (pages from main.aux)
 10. the abstract is within the venue's word limit, states no limitation and uses no term that only the
     body defines (glossary column abstract = no)
 11. the highlights are within the venue's count and character limits and use no such term either
 12. the keyword count is within the venue's range
 13. title and layout: the title is not overlong and does not repeat a word root; the headings and the
     back-matter sections are those of the outline the author confirmed (paper_assets/outline.md); the
     experiments carry no third-level headings; the contribution list is three or four plain items; no
     table has three data rows or fewer
 14-27, 30-33. prose style (see stylecheck.py; run on each section as it is drafted)
 28. the submission package (title page, highlights, cover letter) agrees with the manuscript; the letter cites
     papers of the target journal only; its files compile on Overleaf after main.tex
 29. an anonymized manuscript leaks no identity (switch, author block, reviewer's view), and the statements that it
     omits stand on the title page

The working files of the writing process live in the code repository under paper_assets/ (outline.md,
facts/*.md, facts/notation.csv, facts/glossary.csv, revision/); formats in the skill's
references/journal-layout.md. A line that legitimately breaks a layout rule carries `% layout-exempt:
<reason>`, an algorithm `% algo-exempt: <reason>`.
Checks 10-13 are the venue's own hard limits and the house layout. Checks 14-27 and 30-33 are the house style
(the statistical fingerprints of machine-drafted prose and the padding behind them);
they live in stylecheck.py, owned by the paper-polish skill, so the same checker runs
on any text. Thresholds come from style_baseline.json when present (made by
style_baseline.py from published papers in the target venue).
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

from stylecheck import prose_of, run_style_checks

ASSETS = Path(__file__).resolve().parents[1]      # paper_assets/ in the code repository: outline, fact lists, revision notes

# Submission limits, per the venues' guides for authors. Confirm against the
# guide at submission time -- publishers do revise these.
VENUE = {
    "elsevier":   dict(abstract=250, highlights=(3, 5, 85), keywords=(3, 8)),
    "rcim":       dict(abstract=250, highlights=(3, 5, 85), keywords=(3, 8)),
    "cii":        dict(abstract=250, highlights=(3, 5, 85), keywords=(3, 8)),    # Computers in Industry (double-anonymized)
    "eswa":       dict(abstract=250, highlights=(3, 5, 85), keywords=(3, 8)),    # Expert Systems with Applications (rounds 9 to 12)
    # Computers & Industrial Engineering (double-anonymized): guide for authors, sources in paper_assets/revision/revision-notes.md
    "caie":       dict(abstract=250, highlights=(3, 5, 85), keywords=(1, 7), journal="Computers & Industrial Engineering"),
    "ieee-trans": dict(abstract=250, highlights=None, keywords=(3, 8)),
}
TARGET = "caie"              # round 13: Computers & Industrial Engineering; IEEEtran sources switch to ieee-trans

# Titles in this field run 9-15 words; a longer one is a warning, not a failure.
TITLE_WORDS = 18


def default_paper() -> Path:
    """PAPER_ROOT, else the sibling checkout (../yuhao_zhu_ffjsp_order_gnn_fluid_model or ../paper), else ./paper."""
    if os.environ.get("PAPER_ROOT"):
        return Path(os.environ["PAPER_ROOT"])
    repo = Path(__file__).resolve().parents[2]
    return next((c for c in (repo.parent / "yuhao_zhu_ffjsp_order_gnn_fluid_model", repo.parent / "paper", repo / "paper")
                 if (c / "main.tex").exists()), repo.parent / "paper")


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--paper", type=Path, default=default_paper(),
                help="the manuscript directory (default: PAPER_ROOT, else the sibling checkout, else ./paper)")
ap.add_argument("--venue", default=None, choices=sorted(VENUE),
                help=f"submission limits to apply (default: {TARGET}; ieee-trans when main.tex uses IEEEtran)")
ap.add_argument("--zh", type=Path, default=None,
                help="a single Chinese blueprint .tex: run the style checks only")
ap.add_argument("--submission", type=Path, default=None,
                help="submission/ folder: check title page, highlights and cover letter against the manuscript")
ap.add_argument("--baseline", type=Path,
                default=Path(__file__).resolve().parent / "style_baseline.json",
                help="thresholds measured from published papers (style_baseline.py)")
args = ap.parse_args()

ZH = args.zh is not None
problems: list[str] = []
notes: list[str] = []


def read(paths) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in paths)


def strip_comments(s: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", s)


def braced(text: str, start: int) -> str:
    """The content of the brace group that opens at text[start] == '{' (nested braces kept)."""
    depth, i = 0, start
    while i < len(text):
        if text[i] == "{" and text[i - 1:i] != "\\":
            depth += 1
        elif text[i] == "}" and text[i - 1:i] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1:i]
        i += 1
    return text[start + 1:]


def title_of(src: str) -> str | None:
    """\\title{...} or \\title[mode = title]{...}, footnote marks dropped, whitespace collapsed."""
    m = re.search(r"\\title\s*(?:\[[^\]]*\])?\s*\{", src)
    if not m:
        return None
    t = re.sub(r"\\(?:tnoteref|tnotemark|thanks|footnote)\s*(?:\[[^\]]*\])?\{[^{}]*\}", "", braced(src, m.end() - 1))
    return re.sub(r"\s+", " ", t).strip()


def facts_table(name: str):
    """Rows of paper_assets/facts/<name> as dicts, or None when the file does not exist."""
    f = ASSETS / "facts" / name
    if not f.exists():
        return None
    with open(f, encoding="utf-8-sig", newline="") as h:
        return [{k.strip(): (v or "").strip() for k, v in row.items() if k} for row in csv.DictReader(h)]


def flatten(path: Path, depth: int = 0) -> str:
    """main.tex with every \\input{...} replaced by the file it names: the manuscript in reading order."""
    text = path.read_text(encoding="utf-8")
    if depth > 4:
        return text

    def sub(m):
        f = (ROOT / m.group(1)).with_suffix(".tex") if not m.group(1).endswith(".tex") else ROOT / m.group(1)
        return flatten(f, depth + 1) if f.is_file() else ""

    return re.sub(r"(?<!\\)\\input\{([^}]+)\}", sub, re.sub(r"(?m)^[ \t]*%.*$", "", text))


def squash(title: str) -> str:
    """A heading reduced to its letters and digits; a macro in it (the method name) matches anything."""
    parts = re.split(r"\\[A-Za-z]+\*?(?:\{\})?", re.sub(r"\$[^$]*\$", "", title))
    return ".*".join(re.escape(re.sub(r"[^a-z0-9]", "", part.lower())) for part in parts)


def same_title(tex_title: str, outline_title: str) -> bool:
    return re.fullmatch(squash(tex_title), re.sub(r"[^a-z0-9]", "", outline_title.lower())) is not None


def visible(tex: str) -> str:
    """What a reader sees of a short TeX string: a result macro counts as the number it prints."""
    t = re.sub(r"\\[A-Za-z]+\{\}", "12.3%", tex)
    t = re.sub(r"\\([%&#_$])", r"\1", t)
    t = re.sub(r"\\[A-Za-z]+\s*|[{}$]", "", t).replace("~", " ")
    return re.sub(r"\s+", " ", t).strip()


def open_frames(pdf_path) -> list[str]:
    """Data axes whose frame is not a closed rectangle, one message per axes ([] = every frame is closed).

    An axes is recognised by its left and bottom axis lines: two stroked straight segments that meet in a
    lower-left corner and carry numeric tick labels beside them. The frame is closed when a top and a right
    line span the same rectangle. Figures without X/Y axes (critical-difference diagrams, schematics) have
    no such corner and are left alone. In matplotlib output a left and a bottom line of one style that are
    pushed apart (seaborn's despine(offset=...)) count as an open frame too."""
    try:
        import pymupdf
    except ImportError:                                    # older PyMuPDF installs only the fitz name
        import fitz as pymupdf
    out = []
    doc = pymupdf.open(pdf_path)
    meta = doc.metadata or {}
    mpl = "matplotlib" in ((meta.get("creator") or "") + (meta.get("producer") or "")).lower()
    for pno, page in enumerate(doc, 1):
        H, V = [], []                                  # (y, x0, x1, style) and (x, y0, y1, style); y grows downwards
        for d in page.get_drawings():
            if d.get("color") is None or len(d["items"]) != 1:      # fills, polylines and connectors are not axis lines
                continue
            kind, shape = d["items"][0][0], d["items"][0][1:]
            if kind == "l":                                # one stroke: a spine or an axis line
                segs = [(shape[0], shape[1])]
            elif kind == "re":                             # a stroked rectangle: a pgfplots or TikZ box
                r = shape[0]
                segs = [(r.tl, r.tr), (r.bl, r.br), (r.tl, r.bl), (r.tr, r.br)]
            elif kind == "qu":
                q = shape[0]
                segs = [(q.ul, q.ur), (q.ll, q.lr), (q.ul, q.ll), (q.ur, q.lr)]
            else:
                continue
            style = (round(d.get("width") or 0, 2), tuple(round(c, 2) for c in d["color"]))
            for a, b in segs:
                if abs(a.y - b.y) < 0.3 and abs(a.x - b.x) >= 20:
                    H.append((a.y, min(a.x, b.x), max(a.x, b.x), style))
                elif abs(a.x - b.x) < 0.3 and abs(a.y - b.y) >= 20:
                    V.append((a.x, min(a.y, b.y), max(a.y, b.y), style))
        nums = [pymupdf.Rect(w[:4]) for w in page.get_text("words")
                if re.fullmatch(r"[-+\u2212]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?%?", w[4])]

        def ticked(x, y0, y1, y, x1):                      # numeric tick labels left of the y line or below the x line
            left = sum(1 for r in nums if x - 40 <= r.x1 <= x + 1 and y0 - 4 <= (r.y0 + r.y1) / 2 <= y1 + 4)
            below = sum(1 for r in nums if y - 1 <= r.y0 <= y + 30 and x - 4 <= (r.x0 + r.x1) / 2 <= x1 + 4)
            return max(left, below) >= 2

        framed, seen = set(), set()                        # segments that belong to some frame; reported rectangles
        for i, (x, y0, y1, _) in enumerate(V):             # pass 1: the two lines meet in a lower-left corner
            for j, (y, x0, x1, _) in enumerate(H):
                if abs(x0 - x) > 2 or abs(y - y1) > 2:
                    continue
                framed.update({("v", i), ("h", j)})
                w, h = x1 - x, y1 - y0
                top = [k for k, (hy, a, b, _) in enumerate(H) if abs(hy - y0) <= 2 and a <= x + 0.1 * w and b >= x1 - 0.1 * w]
                right = [k for k, (vx, a, b, _) in enumerate(V) if abs(vx - x1) <= 2 and a <= y0 + 0.1 * h and b >= y1 - 0.1 * h]
                framed.update(("h", k) for k in top)
                framed.update(("v", k) for k in right)
                key = (round(x), round(x1), round(y0))
                if (top and right) or key in seen or not ticked(x, y0, y1, y, x1):
                    continue
                seen.add(key)
                missing = " and ".join(s for s, ok in (("top", top), ("right", right)) if not ok)
                out.append(f"page {pno}: axes at ({x:.0f}, {y0:.0f})-({x1:.0f}, {y:.0f}) pt has no {missing} line")
        if mpl:                                            # pass 2: an offset (and trimmed) left / bottom pair
            for i, (x, y0, y1, sv) in enumerate(V):
                for j, (y, x0, x1, sh) in enumerate(H):
                    if ("v", i) in framed or ("h", j) in framed or sv != sh:
                        continue
                    if -2 <= x0 - x <= 30 and -2 <= y - y1 <= 30 and ticked(x, y0, y1, y, x1):
                        framed.update({("v", i), ("h", j)})
                        out.append(f"page {pno}: axes at ({x:.0f}, {y0:.0f})-({x1:.0f}, {y:.0f}) pt has offset left and bottom lines and no top and right line")
    return out


if ZH:
    ROOT = args.zh.resolve().parent
    SOURCES = [args.zh.resolve()]
    TABLES: list[Path] = []
    VEN = args.venue or TARGET
else:
    ROOT = args.paper.resolve()
    if not (ROOT / "main.tex").exists():
        sys.exit(f"[FAIL] no main.tex in {ROOT}: pass --paper <manuscript folder> or set PAPER_ROOT")
    SOURCES = [ROOT / "main.tex"] + sorted((ROOT / "sections").glob("*.tex")) \
              + sorted((ROOT / "appendix").glob("*.tex"))
    TABLES = sorted((ROOT / "tables").glob("*.tex"))
    main = strip_comments((ROOT / "main.tex").read_text(encoding="utf-8"))
    VEN = args.venue or ("ieee-trans" if re.search(r"\\documentclass(?:\[[^\]]*\])?\{IEEEtran\}", main) else TARGET)
LIMITS = VENUE[VEN]

raw = read(SOURCES)
body = strip_comments(raw)
alltex = strip_comments(read(SOURCES + TABLES))

if not ZH:
    # ---- 1 & 2: labels and references -------------------------------------
    labels = set(re.findall(r"\\label\{([^}]+)\}", alltex))
    refs: set[str] = set()
    for group in re.findall(r"\\(?:eq|auto|page|name|sub|c|C)?ref\*?\{([^}]+)\}", alltex):
        refs.update(k.strip() for k in group.split(","))

    for r in sorted(refs - labels):
        problems.append(f"reference to a missing label: {r}")

    floats = {l for l in labels if l.split(":")[0] in {"fig", "tab", "alg"}}
    for l in sorted(floats - refs):
        problems.append(f"float never referenced in the text: {l}")

    # ---- 1 (cont.): one root document, one meaning per symbol, no code-side names in the prose ----
    roots = sorted(f.name for f in ROOT.glob("*.tex") if f.name != "zh-draft.tex"
                   and re.search(r"^[^%\n]*\\documentclass", f.read_text(encoding="utf-8", errors="replace"), re.M))
    if roots != ["main.tex"]:
        problems.append(f"root documents {roots}: the manuscript folder holds exactly one file with \\documentclass, main.tex "
                        f"-- delete the publisher's sample files, or Overleaf compiles one of them instead of the paper")
    notation = facts_table("notation.csv")
    if notation is None:
        problems.append("paper_assets/facts/notation.csv not found: register every symbol (columns symbol, meaning, defined_in) "
                        "before a new one is introduced")
    else:
        meaning: dict[str, str] = {}
        for row in notation:
            s, m_ = row.get("symbol", ""), row.get("meaning", "")
            if s and meaning.setdefault(s, m_) != m_:
                problems.append(f"notation: the symbol {s} stands for both '{meaning[s]}' and '{m_}' -- rename one of them")
        notes.append(f"notation registry: {len(meaning)} symbols")
    glossary = facts_table("glossary.csv")
    prose_all = prose_of(body).lower()
    if glossary is None:
        problems.append("paper_assets/facts/glossary.csv not found: list the code-side names and the terms the paper uses for them "
                        "(columns code_term, paper_term, abstract) before drafting")
    else:
        for row in glossary:
            code = row.get("code_term", "").lower()
            if code and re.search(r"(?<![a-z])" + re.escape(code).replace("_", r"(?:\\_|_| )") + r"(?![a-z])", prose_all):
                problems.append(f"code-side name '{row['code_term']}' in the prose: the paper's term is '{row.get('paper_term', '')}'")

    # ---- 2 (cont.): numbered equations are cited by number; algorithms are complete ----
    MATH = r"\\begin\{(equation|align|alignat|flalign|gather|multline|eqnarray)\}(.*?)\\end\{\1\}"
    eq_labels = {l for m in re.finditer(MATH, alltex, re.S) for l in re.findall(r"\\label\{([^}]+)\}", m.group(2))}
    for l in sorted(eq_labels - refs):
        problems.append(f"numbered equation never cited in the text: {l} -- cite it by its number, or drop the number (\\notag)")
    for src in SOURCES:
        for m in re.finditer(r"\\begin\{algorithm\*?\}(.*?)\\end\{algorithm\*?\}", src.read_text(encoding="utf-8"), re.S):
            if "algo-exempt" in m.group(1):
                continue
            blk = strip_comments(m.group(1))
            name = (re.findall(r"\\label\{([^}]+)\}", blk) or ["(no label)"])[0]
            steps = len(re.findall(r"\\(?:State|Statex|If|ElsIf|Else|For|ForAll|While|Repeat|Until|Return|Loop)\b", blk))
            if not (re.search(r"\\(?:Require|Input)\b", blk) and re.search(r"\\(?:Ensure|Output)\b", blk)):
                problems.append(f"algorithm {name}: no \\Require / \\Ensure -- state what it takes and what it returns")
            if steps < 10:
                problems.append(f"algorithm {name}: {steps} steps read as a summary -- write it at the level of the code "
                                f"(or mark it % algo-exempt: <reason>)")

    # ---- 3: figure files, and a closed frame around every data figure -----
    # A data figure shows all four sides of its axes box. The default plotting habit of dropping
    # the top and right sides is what this check stops; a figure that must stay open says so on
    # its own line:  \includegraphics{figures/fig-x.pdf}  % frame-exempt: <reason>
    included = re.findall(r"\\includegraphics(\[[^\]]*\])?\{([^}]+)\}", body)
    exempt = set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}[^\n]*%[^\n]*frame-exempt", raw))
    frames_checked = 0
    for opts, target in included:
        path = next((p for p in [ROOT / target] + [(ROOT / target).with_suffix(s) for s in (".pdf", ".png", ".jpg")]
                     if p.is_file()), None)
        if path is None:
            problems.append(f"missing figure file: {target}")
        elif target in exempt:
            notes.append(f"figure frame not checked (frame-exempt): {target}")
        elif path.suffix.lower() != ".pdf":
            notes.append(f"bitmap figure, frame not checked: {target} (data figures are vector PDF)")
        else:
            try:
                for msg in open_frames(path):
                    problems.append(f"open axes frame in {target}: {msg} -- data figures show all four sides "
                                    f"(regenerate with the closed-frame style, or mark the line % frame-exempt: <reason>)")
                frames_checked += 1
            except ImportError:
                notes.append("pymupdf not installed: closed-frame check of the figures skipped (pip install pymupdf)")
                break

    # ---- 6: scaling keys --------------------------------------------------
    # Every figure is generated at its final printed width, so a scaling key
    # would mean its labels no longer print at the size they were designed for.
    for opts, target in included:
        if opts and re.search(r"\b(width|height|scale)\s*=", opts):
            problems.append(f"figure included with a scaling key: {target} {opts}")

    # ---- 9: float position specifiers ------------------------------------
    # A [!t]-style specifier is what pushed the whole float set past the
    # bibliography once already, so the rule is enforced here, not remembered.
    for src in SOURCES + TABLES:
        text = strip_comments(src.read_text(encoding="utf-8"))
        for env in ("figure", "table", "algorithm"):
            for m in re.finditer(r"\\begin\{" + env + r"\*?\}\s*\[", text):
                line = text[: m.start()].count("\n") + 1
                problems.append(
                    f"float position specifier at {src.relative_to(ROOT)}:{line} "
                    f"(\\begin{{{env}}} must carry no [])"
                )

    # ---- 9 (cont.): a float is not set after the next section has started --------
    flat_raw = flatten(ROOT / "main.tex")
    flat = strip_comments(flat_raw)
    aux = ROOT / "main.aux"
    if aux.exists():
        page = {m.group(1): int(m.group(2))
                for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{[^{}]*\}\{(\d+)\}", aux.read_text(encoding="utf-8", errors="replace"))}
        heads = [(m.start(), m.group(1), (re.search(r"\\label\{([^}]+)\}", flat[m.end():m.end() + 200]) or [None, None])[1])
                 for m in re.finditer(r"\\section\{([^}]*)\}", flat)]
        for m in re.finditer(r"\\begin\{(figure|table|algorithm)\*?\}(.*?)\\end\{\1\*?\}", flat, re.S):
            lab = re.search(r"\\label\{([^}]+)\}", m.group(2))
            nxt = next(((title, sec) for pos, title, sec in heads if pos > m.start()), None)
            if lab and nxt and nxt[1] and page.get(lab.group(1), 0) > page.get(nxt[1], 10 ** 6):
                msg = (f"float {lab.group(1)} is set on page {page[lab.group(1)]}, after Section '{nxt[0]}' has started on "
                       f"page {page[nxt[1]]} -- move its source up to the paragraph that first cites it, or put \\FloatBarrier "
                       f"before that section")
                (notes if 0 <= flat.find("\\appendix") < m.start() else problems).append(msg)      # appendix: a note
    else:
        notes.append("main.aux not found: float positions not checked (run latexmk first)")

    # ---- 4 & 5: citations -------------------------------------------------
    bib_path = ROOT / "refs.bib"
    if not bib_path.exists():
        problems.append("refs.bib not found in the manuscript folder")
    bib = bib_path.read_text(encoding="utf-8") if bib_path.exists() else ""
    bibkeys = set(k.strip() for k in re.findall(r"@(?!comment|string|preamble)\w+\{([^,\s]+),", bib, re.I))
    cited: set[str] = set()
    for group in re.findall(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", body):
        cited.update(k.strip() for k in group.split(","))

    # the cover letter cites refs.bib through {cite:key,...} in submission.yaml (make_submission.py)
    ya_path = ROOT / "submission.yaml"
    letter_keys = set()
    if ya_path.exists():
        # the sentences only: comment lines describe the {cite:key,...} syntax itself
        ya_text = "\n".join(ln for ln in ya_path.read_text(encoding="utf-8").splitlines() if not ln.lstrip().startswith("#"))
        for group in re.findall(r"\{cite:([^}]*)\}", ya_text):
            letter_keys.update(k.strip() for k in group.split(",") if k.strip())

    for k in sorted(cited - bibkeys):
        problems.append(f"citation with no bibliography entry: {k}")
    for k in sorted(letter_keys - bibkeys):
        problems.append(f"cover-letter citation with no bibliography entry: {k}")
    for k in sorted(bibkeys - cited - letter_keys):
        notes.append(f"bibliography entry never cited: {k}")
    if letter_keys - cited:
        notes.append(f"cited only in the cover letter: {', '.join(sorted(letter_keys - cited))}")

    # ---- 4 (cont.): a qualitative claim of the fact lists is guarded by an assertion ----
    fact_files = sorted((ASSETS / "facts").glob("*.md"))
    if not fact_files:
        problems.append("paper_assets/facts/ holds no fact list: every section is written from one (<section>.md)")
    else:
        facts = read(fact_files)
        tables_py = Path(__file__).resolve().parent / "make_tables.py"
        guarded = tables_py.read_text(encoding="utf-8") if tables_py.exists() else ""
        claims = sorted(set(re.findall(r"^\s*[-*]\s*\[(A\d+)\]", facts, re.M)), key=lambda c: int(c[1:]))
        for c in claims:
            if not re.search(r"\b%s\b" % c, guarded):
                problems.append(f"qualitative claim {c} of the fact lists has no assertion in make_tables.py "
                                f"(assert <condition>, \"{c}: <the claim>\")")
        notes.append(f"fact lists: {len(fact_files)} files, {len(claims)} qualitative claims guarded by assertions")
        seen_at = re.search(r"\b(?:HEAD|commit)[ :]+([0-9a-f]{7,40})\b", facts)
        try:
            head = subprocess.run(["git", "-C", str(ASSETS), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        except OSError:
            head = ""
        if seen_at and head and not head.startswith(seen_at.group(1)):
            notes.append(f"fact lists were verified at commit {seen_at.group(1)[:7]}, the code is at {head[:7]}: "
                         f"re-verify the lists that the changed files touch")

    # ---- 7 & 8: the build log ---------------------------------------------
    log_path = ROOT / "main.log"
    if not log_path.exists():
        problems.append("main.log not found; run latexmk first")
    else:
        log = log_path.read_text(errors="replace")
        errors = re.findall(r"^! (.*)$", log, re.M)
        if errors:
            problems.append(f"main.log reports {len(errors)} LaTeX error(s), first: {errors[0][:70]}")
        for m in sorted(set(re.findall(r"Warning: (?:Reference|Citation) `([^']+)' (?:on page \d+ )?undefined", log))):
            problems.append(f"undefined in the last pass: {m}")
        overfull = [float(m) for m in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide", log)]
        bad = [o for o in overfull if o > 2.0]
        if bad:
            notes.append(f"{len(bad)} overfull hboxes worse than 2pt "
                         f"(largest {max(bad):.1f}pt)")

    # ---- 10-13: the venue's hard limits ----------------------------------
    def environment(name: str) -> str | None:
        m = re.search(r"\\begin\{%s\}(.*?)\\end\{%s\}" % (name, name), main, re.S)
        return m.group(1) if m else None

    abstract = environment("abstract")
    if abstract is None:
        problems.append("no abstract found in main.tex")
    else:
        # A macro stands for the one number it expands to, so it counts as one word.
        words = re.sub(r"[{}\\~]|--", " ", re.sub(r"\\[A-Za-z]+", "X", abstract)).split()
        n = len([w for w in words if re.search(r"\w", w)])
        if n > LIMITS["abstract"]:
            problems.append(f"abstract is {n} words, over the {LIMITS['abstract']}-word limit")
        else:
            notes.append(f"abstract {n}/{LIMITS['abstract']} words")
        weak = re.search(r"\blimitations?\b|\b(?:was|were|is|are) not (?:tested|evaluated|examined|validated)\b|\bremains? (?:open|unclear)\b"
                         r"|\bfuture (?:work|research)\b|\bat the (?:cost|expense) of\b", abstract, re.I)
        if weak:
            problems.append(f"abstract states a limitation ('{weak.group(0)}'): limitations belong in one paragraph of the conclusions")
    body_terms = [row["paper_term"] for row in (glossary or []) if row.get("abstract", "").lower() in {"no", "false", "0"} and row.get("paper_term")]

    def body_only(text: str, where: str) -> None:
        for term in body_terms:
            if re.search(r"(?<![A-Za-z])" + re.escape(term) + r"(?![A-Za-z])", re.sub(r"\s+", " ", text), re.I):
                problems.append(f"{where} uses '{term}', which only the body defines: say what it measures in plain words")

    if abstract is not None:
        body_only(abstract, "abstract")

    if LIMITS["highlights"]:
        lo, hi, chars = LIMITS["highlights"]
        hl = environment("highlights")
        if hl is None:
            problems.append(f"no highlights environment in main.tex: {VEN} asks for {lo}-{hi} highlights of at most {chars} characters")
        else:
            items = [visible(i) for i in re.split(r"\\item\b", hl)[1:]]
            if not lo <= len(items) <= hi:
                problems.append(f"{len(items)} highlights, outside the {lo}-{hi} range")
            for it in items:
                if len(it) > chars:
                    problems.append(f"highlight is {len(it)} characters, over {chars}: {it[:48]}...")
            if items:
                notes.append(f"highlights {len(items)} items, longest {max(len(i) for i in items)}/{chars} chars")
            body_only(hl, "highlights")

    # elsarticle: keyword (\sep); Elsevier CAS: keywords (\sep); IEEEtran: IEEEkeywords (commas)
    kw = next((k for k in (environment(n) for n in ("keyword", "keywords", "IEEEkeywords")) if k is not None), None)
    if kw is None:
        problems.append("no keyword environment in main.tex (keyword, keywords or IEEEkeywords)")
    elif LIMITS["keywords"]:
        lo, hi = LIMITS["keywords"]
        kw = re.sub(r"\\(?:MSC|PACS|JEL)\b.*", "", kw, flags=re.S)       # classification codes are not keywords
        n = len([k for k in (re.split(r"\\sep\b", kw) if "\\sep" in kw else kw.split(",")) if k.strip()])
        if not lo <= n <= hi:
            problems.append(f"{n} keywords, outside the {lo}-{hi} range")
        else:
            notes.append(f"keywords {n} (range {lo}-{hi})")

    t = title_of(main)
    if t is None:
        problems.append("no \\title{...} in main.tex")
    else:
        if len(t.split()) > TITLE_WORDS:
            notes.append(f"title is {len(t.split())} words; this field runs 9-15")
        else:
            notes.append(f"title {len(t.split())} words")
        # A root repeated three times reads as clumsy even when each use is correct.
        roots: dict[str, int] = {}
        for w in re.findall(r"[A-Za-z]{6,}", t.lower()):
            roots[w[:8]] = roots.get(w[:8], 0) + 1
        for root, c in sorted(roots.items()):
            if c >= 3:
                notes.append(f"title repeats the root '{root}-' {c} times")

    # ---- 13 (cont.): the layout is the one the author confirmed -------------------
    cut = flat.find("\\appendix")
    heads13 = [(m.start(), {"section": 1, "subsection": 2}[m.group(1)], m.group(2).strip())
               for m in re.finditer(r"\\(section|subsection)\{((?:[^{}]|\{[^{}]*\})*)\}", flat)]
    starred = [m.group(1).strip() for m in re.finditer(r"\\section\*\{([^}]*)\}", flat)]
    outline_path = ASSETS / "outline.md"
    if not outline_path.exists():
        problems.append("paper_assets/outline.md not found: the outline (sections to the second level, back matter, figure, "
                        "table and algorithm plan) is confirmed by the author before drafting")
    else:
        outline = outline_path.read_text(encoding="utf-8")
        if not re.search(r"^status:\s*confirmed\b", outline, re.M | re.I):
            problems.append("paper_assets/outline.md is not marked 'status: confirmed (<date>)': the author has not confirmed the outline")
        part = {k.lower(): v for k, v in re.findall(r"^##\s+(.+?)\s*\n(.*?)(?=^##\s|\Z)", outline, re.M | re.S)}
        want = [(1 if re.match(r"\s*(?:\d+|[A-Z])\.\s", ln) else 2, re.sub(r"^\s*(?:\d+\.\d+|\d+\.|[A-Z]\.\d+|[A-Z]\.)\s+", "", ln).strip())
                for key in ("sections", "appendix") for ln in part.get(key, "").splitlines()
                if re.match(r"\s*(?:\d+\.\d+|\d+\.|[A-Z]\.\d+|[A-Z]\.)\s+\S", ln)]
        have = [(lv, title) for _, lv, title in heads13]
        missing = [f"{'  ' * (lv - 1)}{title}" for lv, title in want if not any(lv == l2 and same_title(t2, title) for l2, t2 in have)]
        extra = [f"{'  ' * (lv - 1)}{title}" for lv, title in have if not any(lv == l2 and same_title(title, t2) for l2, t2 in want)]
        if missing or extra:
            problems.append(f"headings differ from the confirmed outline -- not in the manuscript: {missing or 'none'}; "
                            f"not in the outline: {extra or 'none'} (change the outline with the author, then the manuscript)")
        elif [lv for lv, _ in have] != [lv for lv, _ in want] or any(not same_title(h[1], w[1]) for h, w in zip(have, want)):
            problems.append("headings are those of the confirmed outline but in a different order")
        back = [re.sub(r"^\s*[-*]\s+", "", ln).strip() for ln in part.get("back matter", "").splitlines() if re.match(r"\s*[-*]\s+\S", ln)]
        if sorted({squash(s) for s in starred}) != sorted({squash(b) for b in back}):      # a section printed in two branches counts once
            problems.append(f"back-matter sections {sorted(set(starred))} differ from the outline's list {back}: which declarations the paper "
                            f"carries is the author's decision, recorded in the outline")
    for i, (pos, lv, title) in enumerate(heads13):
        if lv == 1 and (cut < 0 or pos < cut) and re.search(r"experiment|numerical|computational (?:stud|result)|evaluation", title, re.I):
            end = next((p for p, l2, _ in heads13[i + 1:] if l2 == 1), len(flat))
            raw_span = flat_raw[flat_raw.find("\\section{" + title):]
            deep = [ln.strip()[:60] for ln in raw_span.splitlines() if "\\subsubsection" in ln and "layout-exempt" not in ln]
            if "\\subsubsection" in flat[pos:end] and deep:
                problems.append(f"third-level headings in the experiments ({deep[0]} ...): second-level subsections only")
        if lv == 1 and re.search(r"introduction", title, re.I):
            end = next((p for p, l2, _ in heads13[i + 1:] if l2 == 1), len(flat))
            intro = flat[pos:end]
            lst = re.search(r"\\begin\{(itemize|enumerate)\}(.*?)\\end\{\1\}", intro, re.S)
            if "layout-exempt: contributions" in flat_raw:
                pass
            elif not lst:
                problems.append("no contribution list in the introduction: three or four items, each one or two plain sentences")
            else:
                items = [it.strip() for it in re.split(r"\\item\b", lst.group(2))[1:]]
                if not 3 <= len(items) <= 4:
                    problems.append(f"{len(items)} contributions listed: three or four")
                for k, it in enumerate(items, 1):
                    words = len(re.findall(r"[A-Za-z]{2,}", prose_of(it)))
                    bad = [w for w, pat in (("a citation", r"\\cite"), ("a cross-reference", r"\\(?:eq|c|C|auto)?ref\b"),
                                            ("a parenthesis", r"\((?![^)]*\$)")) if re.search(pat, re.sub(r"\$[^$]*\$", "", it))]
                    if bad or words > 70:
                        problems.append(f"contribution {k} carries {', '.join(bad) or 'no markup'} and {words} words: one or two plain "
                                        f"sentences, at most 70 words, without citations, cross-references or parentheses")
    for m in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", flat_raw, re.S):
        if "layout-exempt" in m.group(1):
            continue
        blk = strip_comments(m.group(1))
        lab = (re.findall(r"\\label\{([^}]+)\}", blk) or ["(no label)"])[0]
        for tb in re.finditer(r"\\begin\{(tabular\*?|tabularx)\}(.*?)\\end\{\1\}", blk, re.S):
            rows_part = tb.group(2).split("\\midrule", 1)[-1].split("\\bottomrule")[0]
            rows = len(re.findall(r"\\\\", rows_part))
            if rows <= 3:
                problems.append(f"table {lab} has {rows} data rows: write it into the text or merge it with another table "
                                f"(or mark it % layout-exempt: <reason>)")

# ---- 14-27, 30-33: prose style (stylecheck.py, shared with the paper-polish skill) ----
# Written drafts, not the revision pass, are where style is won: run stylecheck.py on
# every section as soon as it is drafted; this full run is the final sweep.
STYLE_SOURCES = SOURCES if ZH else [p for p in SOURCES if p.parent.name in {"sections", "appendix"}]
# The reverse outline goes to the revision notes in the code repository, not into the manuscript folder; numbered
# displays follow the cited style (no closing punctuation, cited by number, a new sentence after the display).
_sp, _sn = run_style_checks(SOURCES, STYLE_SOURCES, zh=ZH, baseline=args.baseline,
                            root=(ROOT if ZH else ASSETS / "revision"),
                            abstract_text=(abstract if not ZH else None), display_style=("sentence" if ZH else "cited"))
problems += _sp
notes += _sn

# 28: submission package agrees with the manuscript ---------------------------
if args.submission is not None and ZH:
    notes.append("submission: --submission is checked against main.tex, not in --zh mode")
elif args.submission is not None and not args.submission.is_dir():
    problems.append(f"submission: folder {args.submission} not found (run make_submission.py)")
elif args.submission is not None:
    sub = args.submission.resolve()
    tp, cl, hf = sub / "Title_Page.tex", sub / "Cover_Letter.tex", sub / "Highlights.tex"
    package = [f for f in (tp, cl, hf) if f != hf or LIMITS["highlights"]]
    for f in package:
        if not f.exists():
            problems.append(f"submission: {f.name} missing (run make_submission.py)")
    extra = sorted(p.name for p in sub.iterdir() if p.suffix not in {".tex", ".pdf"})
    if extra:
        problems.append(f"submission: stray files {extra} -- the folder holds only .tex and .pdf")
    if all(f.exists() for f in package):
        main_title = title_of(main)
        for f in package:
            txt = f.read_text(encoding="utf-8")
            if main_title and main_title.replace("\\", "") not in re.sub(r"\s+", " ", txt).replace("\\", ""):
                problems.append(f"submission: {f.name} title differs from main.tex")
            if "\\openout\\@mainaux\\jobname.aux" not in txt.split("\\begin{document}")[0]:
                problems.append(f"submission: {f.name} does not empty the auxiliary file that main.tex leaves on Overleaf "
                                "(run make_submission.py)")
        if hf in package:
            listed = re.search(r"\\begin\{itemize\}(.*?)\\end\{itemize\}", hf.read_text(encoding="utf-8"), re.S)
            shown = [visible(i) for i in re.split(r"\\item\b", listed.group(1))[1:]] if listed else []
            printed = [visible(i) for i in re.split(r"\\item\b", environment("highlights") or "")[1:]]
            # a number macro of main.tex stands as its value in the file
            if len(shown) != len(printed) or any(re.sub(r"[\d.%]+", "#", a) != re.sub(r"[\d.%]+", "#", b) for a, b in zip(shown, printed)):
                problems.append("submission: Highlights.tex differs from the highlights of main.tex (run make_submission.py)")
        m = re.search(r"Dear .*?,(.*?)Yours sincerely", cl.read_text(encoding="utf-8"), re.S)
        if m:
            words = len(re.findall(r"[A-Za-z]{2,}", prose_of(m.group(1))))
            if words > 420:
                problems.append(f"submission: cover letter body is {words} words (keep it to one page, <= 420)")
            else:
                notes.append(f"submission: cover letter body {words} words")
            for need, label in (("original", "originality"), ("approved the manuscript", "all-authors-approved"),
                                ("competing", "competing-interests")):
                if need not in m.group(1).lower():
                    problems.append(f"submission: cover letter lacks the {label} statement")
        ya = ROOT / "submission.yaml"
        if ya.exists():
            try:
                import yaml as _y
                cfg = _y.safe_load(ya.read_text(encoding="utf-8"))
                names = [a["name"] for a in cfg["authors"]]
                tptxt = tp.read_text(encoding="utf-8")
                pos = [tptxt.find(n) for n in names]
                if -1 in pos:
                    problems.append(f"submission: author missing from Title_Page: {names[pos.index(-1)]}")
                elif pos != sorted(pos):
                    problems.append("submission: author order in Title_Page differs from submission.yaml")
                corr = [a["name"] for a in cfg["authors"] if a.get("corresponding")]
                for n in corr:
                    if not re.search(re.escape(n) + r"\$\^\{\*\}\$", tptxt):
                        problems.append(f"submission: corresponding author {n} not starred on Title_Page")
                target = LIMITS.get("journal")
                if target and cfg.get("journal") != target:
                    problems.append(f"submission: submission.yaml names the journal {cfg.get('journal')}, the limits checked are those of {target}")
                # the letter argues the fit with papers of the journal it goes to (the authors' request of 2026-12-11)
                for k in sorted(letter_keys):
                    entry = re.search(r"@\w+\{\s*" + re.escape(k) + r"\s*,(.*?)(?=^@|\Z)", bib, re.S | re.M)
                    venue = re.search(r"\bjournal\s*=\s*\{(.*?)\}\s*,?\s*$", entry.group(1), re.M) if entry else None
                    if (venue.group(1).replace("\\&", "&") if venue else "") != cfg.get("journal"):
                        problems.append(f"submission: the letter cites {k} of {venue.group(1) if venue else 'no journal'}: papers of the target journal only")
                if cfg.get("anonymous"):
                    for head in ("CRediT authorship contribution statement", "Declaration of competing interest", "Data availability",
                                 "Acknowledgments"):
                        if f"\\section*{{{head}}}" not in tptxt:
                            problems.append(f"submission: Title_Page lacks the section '{head}', which the anonymized manuscript omits")
                    if cfg.get("repository") and cfg["repository"] not in tptxt:
                        problems.append("submission: Title_Page does not give the address of the repository")
            except ImportError:
                notes.append("submission: pyyaml not installed, author-order check skipped")
    # identity must live in submission.yaml only: templates carry no e-mail or ORCID literals
    for tpl in (Path(__file__).resolve().parents[1] / "templates").glob("*.tpl.tex"):
        tt = tpl.read_text(encoding="utf-8")
        if re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", tt) or re.search(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", tt):
            problems.append(f"submission: template {tpl.name} contains an e-mail or ORCID literal -- identity belongs in submission.yaml")

# 29: an anonymized manuscript leaks no identity ------------------------------
def reviewer_view(src: str) -> str:
    """Keep what a reviewer's PDF prints: the first branch of \\ifanonymous / CAS \\ifnum\\theblind>0,
    drop the \\else branch. Other conditionals are left untouched."""
    out, i = [], 0
    opener = re.compile(r"(?<!\\newif)\\ifanonymous\b|\\ifnum\s*\\theblind\s*>\s*0\s*(?:\\relax)?")
    while True:
        m = opener.search(src, i)
        if not m:
            out.append(src[i:]); break
        out.append(src[i:m.start()])
        depth, j, else_at = 1, m.end(), None
        tok = re.compile(r"(?<!\\newif)\\if[a-zA-Z@]*|\\else\b|\\fi\b")   # \newif\ifx declares, not opens
        while depth:
            t = tok.search(src, j)
            if not t:
                problems.append("anonymity: unbalanced \\ifanonymous ... \\fi"); return "".join(out)
            w = t.group(0)
            if w == "\\fi": depth -= 1
            elif w == "\\else":
                if depth == 1: else_at = t.start()
            else: depth += 1
            j = t.end()
        out.append(src[m.end():else_at if else_at is not None else t.start()])
        i = j
    return "".join(out)


ya = ROOT / "submission.yaml"
if not ZH and ya.exists():
    try:
        import yaml as _y
        ycfg = _y.safe_load(ya.read_text(encoding="utf-8")) or {}
    except ImportError:
        ycfg = {}
        notes.append("anonymity: pyyaml not installed, check 29 skipped")
    if ycfg.get("anonymous"):
        main_src = strip_comments((ROOT / "main.tex").read_text(encoding="utf-8"))
        dc = re.search(r"\\documentclass(?:\[([^\]]*)\])?\{([^}]+)\}", main_src)
        opts, klass = (dc.group(1) or ""), (dc.group(2) if dc else "")
        if klass.startswith("cas-"):
            if not re.search(r"\b(?:double|single)blind\b", opts):
                problems.append(f"anonymity: submission.yaml says anonymous but {klass} lacks the doubleblind option")
        else:
            fm = ROOT / "frontmatter-authors.tex"
            fmt = fm.read_text(encoding="utf-8") if fm.exists() else ""
            if "\\global\\anonymoustrue" not in fmt:
                problems.append("anonymity: frontmatter-authors.tex is not in anonymous mode -- rerun make_submission.py")
            if re.search(r"\\(?:author|ead)\b", strip_comments(fmt)):
                problems.append("anonymity: frontmatter-authors.tex still carries an author block")
        seen = reviewer_view(body)
        if not klass.startswith("cas-") and re.search(r"\\(?:author|ead)\s*[\[{]", seen):
            problems.append("anonymity: main.tex writes \\author or \\ead outside the anonymous switch")
        said = re.sub(r"\s+", " ", str((ycfg.get("declarations") or {}).get("data_availability") or "")).split(" at {repository}")[0]
        if said and "\\section*{Data availability}" in seen and said not in re.sub(r"\s+", " ", seen):
            problems.append("anonymity: the data statement of the anonymized manuscript differs from submission.yaml (declarations.data_availability)")
        uncited = re.sub(r"\\cite\w*\*?(?:\[[^\]]*\])*\{[^}]*\}", "", seen)
        leaks = [
            (r"\\(?:paperrepo|papercredit|paperfunding)\b", "an identity macro is printed outside the \\else branch"),
            (r"(?:github|gitlab|bitbucket|huggingface)\.(?:com|co|io)|zenodo\.org|figshare\.com|osf\.io",
             "a repository address"),
            (r"[\w.+-]+@[\w-]+\.[\w.]+", "an e-mail address"),
            (r"\\section\*?\{\s*Acknowledg", "an acknowledgments section"),
            (r"\b(?:supported|funded|sponsored)\s+by\b|\bgrant\s+(?:no\.|number)", "a funding sentence"),
            (r"\bour\s+(?:previous|prior|earlier|recent)\s+(?:work|paper|study|studies|method)\b"
             r"|\bwe\s+(?:previously|earlier)\s+(?:proposed|showed|developed|introduced)\b",
             "a self-citation in the first person"),
            (r"pdfauthor\s*=\s*\{?\s*[^},\s]", "hyperref pdfauthor metadata"),
        ]
        for pat, what in leaks:
            m = re.search(pat, uncited, re.I)
            if m:
                problems.append(f"anonymity: reviewer copy shows {what}: '{m.group(0)[:50]}'")
        for a in ycfg.get("authors", []):
            name = a.get("name", "").strip()
            if name and not name.startswith("<") and re.search(re.escape(name), uncited):
                problems.append(f"anonymity: reviewer copy names an author: {name}")
            sur = name.split()[-1] if name.split() else ""
            if len(sur) > 2 and not sur.startswith("<") and re.search(rf"\b{re.escape(sur)}\b", uncited):
                notes.append(f"anonymity: surname '{sur}' appears in the reviewer copy -- confirm it is a third-party citation")

# ---- report ---------------------------------------------------------------
print(f"sources : {len(SOURCES)} files" + (" (zh style-only mode)" if ZH else ""))
if not ZH:
    print(f"venue   : {VEN}")
    print(f"labels  : {len(labels)}   references: {len(refs)}")
    print(f"figures : {len(included)} inclusions, closed frame checked on {frames_checked}")
    print(f"bib     : {len(cited)} cited of {len(bibkeys)} entries")
print()
for n in notes:
    print(f"  note   {n}")
for p in problems:
    print(f"  FAIL   {p}")
print()
if problems:
    print(f"{len(problems)} problem(s) found.")
    sys.exit(1)
print("all checks passed.")
