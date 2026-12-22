"""figures/build_all.py — run every plot_*.py, compile every fig-*.tex, run the collision and closed-frame check on
each PDF, write the PNG proofs, and send the finished PDFs to the manuscript repository.

    python paper_assets/figures/build_all.py        # manuscript folder: PAPER_ROOT, else the sibling checkout

Every figure (fig-*.pdf) goes to <paper>/figures. Sources, derived data (data/fig-*.csv), PNG proofs and
check images stay here.
"""
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
os.environ.setdefault("SOURCE_DATE_EPOCH", "946684800")   # fixed PDF timestamps: unchanged figures stay byte-identical
OPEN_FRAME_OK: set[str] = set()                          # figures the author keeps open on purpose (none)


def run(jobs):
    """Run independent commands side by side, print their output in order and stop after the first batch with a failure."""
    def one(job):
        cmd, what = job
        done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        return cmd, what, done.returncode, done.stdout

    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        results = list(pool.map(one, jobs))
    for cmd, _, code, text in results:
        print("[CMD]", " ".join(cmd), flush=True)
        if cmd[0] != "pdflatex" or code != 0:
            print(text, end="", flush=True)
    failed = [what for _, what, code, _ in results if code != 0]
    if failed:
        sys.exit("[FAIL] " + "; ".join(failed))


def stale(srcs, dst):
    return not dst.exists() or any(dst.stat().st_mtime < s.stat().st_mtime for s in srcs)


shared = [HERE / "scifig_style.py", HERE / "paperdata.py"]
run([([sys.executable, py.name], py.name) for py in sorted(HERE.glob("plot_*.py"))
     if stale([py, *shared], HERE / f"fig-{py.stem[5:].replace('_', '-')}.pdf")])
styles = [HERE / "scifig-preamble.tex", HERE / "scifig-icons.tex", HERE / "scifig-glyphs.tex"]
run([(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], tex.name) for tex in sorted(HERE.glob("fig-*.tex"))
     if stale([tex, *styles], tex.with_suffix(".pdf"))])
run([([sys.executable, "figcheck.py"] + (["--allow-open"] if pdf.name in OPEN_FRAME_OK else []) + [pdf.name],
      f"{pdf.name} has a collision or an open axes frame, see {pdf.stem}.check.png") for pdf in sorted(HERE.glob("fig-*.pdf"))])
run([(["pdftoppm", "-png", "-r", "130", "-singlefile", pdf.name, pdf.stem], pdf.name) for pdf in sorted(HERE.glob("fig-*.pdf"))
     if stale([pdf], pdf.with_suffix(".png"))])
for junk in HERE.glob("fig-*.*"):
    if junk.suffix in {".aux", ".log"}:
        junk.unlink()

paper = Path(os.environ["PAPER_ROOT"]) if os.environ.get("PAPER_ROOT") else next(
    (c for c in (HERE.parents[2] / "yuhao_zhu_ffjsp_order_gnn_fluid_model", HERE.parents[2] / "paper") if (c / "main.tex").exists()), None)
if paper is not None:
    target = paper / "figures"
    target.mkdir(parents=True, exist_ok=True)
    for pdf in sorted(HERE.glob("fig-*.pdf")):
        shutil.copy2(pdf, target / pdf.name)
    print(f"[SYNC] fig-*.pdf -> {target}", flush=True)
print("[ALL OK] figures up to date, no collisions, closed axes frames; inspect the PNG proofs", flush=True)
