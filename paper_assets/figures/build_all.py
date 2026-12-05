"""figures/build_all.py — run every plot_*.py, compile every fig-*.tex, run the collision and closed-frame check on
each PDF, write the PNG proofs, and send the finished PDFs to the manuscript repository.

    python paper_assets/figures/build_all.py        # manuscript folder: PAPER_ROOT, else the sibling checkout

Main-text figures (fig-*.pdf) go to <paper>/figures, supplementary ones (fig-s-*.pdf) to
<paper>/supplementary/figures. Sources, PNG proofs and check images stay here.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
os.environ.setdefault("SOURCE_DATE_EPOCH", "946684800")   # fixed PDF timestamps: unchanged figures stay byte-identical
OPEN_FRAME_OK: set[str] = set()                          # figures the author keeps open on purpose (none)


def run(cmd, what):
    print("[CMD]", " ".join(cmd), flush=True)
    if subprocess.call(cmd, stdout=subprocess.DEVNULL if cmd[0] == "pdflatex" else None) != 0:
        sys.exit(f"[FAIL] {what}")


def stale(srcs, dst):
    return not dst.exists() or any(dst.stat().st_mtime < s.stat().st_mtime for s in srcs)


shared = [HERE / "scifig_style.py", HERE / "paperdata.py"]
for py in sorted(HERE.glob("plot_*.py")):
    pdf = HERE / f"fig-{py.stem[5:].replace('_', '-')}.pdf"
    if stale([py, *shared], pdf):
        run([sys.executable, py.name], py.name)
for tex in sorted(HERE.glob("fig-*.tex")):
    if stale([tex, HERE / "scifig-preamble.tex"], tex.with_suffix(".pdf")):
        run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], tex.name)
for pdf in sorted(HERE.glob("fig-*.pdf")):
    run([sys.executable, "figcheck.py"] + (["--allow-open"] if pdf.name in OPEN_FRAME_OK else []) + [pdf.name],
        f"{pdf.name} has a collision or an open axes frame, see {pdf.stem}.check.png")
for pdf in sorted(HERE.glob("fig-*.pdf")):
    if stale([pdf], pdf.with_suffix(".png")):
        run(["pdftoppm", "-png", "-r", "130", "-singlefile", pdf.name, pdf.stem], pdf.name)
for junk in HERE.glob("fig-*.*"):
    if junk.suffix in {".aux", ".log"}:
        junk.unlink()

paper = Path(os.environ["PAPER_ROOT"]) if os.environ.get("PAPER_ROOT") else next(
    (c for c in (HERE.parents[2] / "yuhao_zhu_ffjsp_order_gnn_fluid_model", HERE.parents[2] / "paper") if (c / "main.tex").exists()), None)
if paper is not None:
    for pdf in sorted(HERE.glob("fig-*.pdf")):
        target = paper / ("supplementary/figures" if pdf.name.startswith("fig-s-") else "figures")
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf, target / pdf.name)
    print(f"[SYNC] fig-*.pdf -> {paper}/figures, fig-s-*.pdf -> {paper}/supplementary/figures", flush=True)
print("[ALL OK] figures up to date, no collisions, closed axes frames; inspect the PNG proofs", flush=True)
