#!/usr/bin/env python3
"""Geometric collision and frame check for figure PDFs (TikZ or matplotlib alike).

    python figures/figcheck.py fig-framework.pdf [more.pdf ...]
    python figures/figcheck.py --all            # every fig-*.pdf in this folder
    python figures/figcheck.py --allow-open fig-x.pdf   # a figure the author keeps open on purpose

Reads the PDF's own geometry (PyMuPDF): text boxes and vector paths. Reports
  FAIL  text-text      two labels overlap
  FAIL  line-text      a line is drawn over a label (no backing fill painted after the line)
  FAIL  text-box       a label pokes into a box it does not belong to
  FAIL  line-box       a line runs through a stroked box (group frames are exempt)
  FAIL  overflow       a label sticks out of the box that contains it
  FAIL  open-frame     a data axes shows its left and bottom lines without a top and a right one
  note  near           a foreign line passes within NEAR_MM of a label
  note  grid-text      a light hairline (plot grid) runs behind a label
  note  grid-box       a light hairline (plot grid) is painted over a filled box (bars: set axes.axisbelow)
Draw order decides what is a collision: a label sitting on a filled backing
(white lbl node, group tab) that was painted after the line is a deliberate
mask, not a collision. Clipping decides what exists: a path is cut to the clip
region it is drawn in, so the tiles of a hatch pattern count only inside their
bar and a curve counts only inside its axes.
and writes <name>.check.png with red (FAIL) / orange (note) boxes for the fix loop.
Exit code 1 on any FAIL, so build_all.py can gate on it.
"""
from __future__ import annotations

import itertools
import re
import sys
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:                      # older PyMuPDF
    import fitz

PT2MM = 25.4 / 72
NEAR_MM = 0.5          # closer than this (without touching) is a warning
TOL = 0.5 / PT2MM      # 0.5 mm tolerance for containment, in pt
SHRINK = 0.3           # pt: shrink boxes before testing overlap so touching edges do not count
FAINT: set[int] = set()   # paint indices of light hairlines (plot grids): crossing text is a note, not a FAIL
FRAMES = True          # data axes must be closed boxes; --allow-open switches the check off for one call


def mm(v):                       # pretty-print a pt length in mm
    return f"{v * PT2MM:.1f}"


def rect_mm(r):
    return f"[{mm(r.x0)},{mm(r.y0)}]–[{mm(r.x1)},{mm(r.y1)}] mm"


# ---------------------------------------------------------------- geometry
def seg_intersects_rect(p, q, r: fitz.Rect) -> bool:
    """Liang–Barsky: does segment p–q pass through the interior of r?"""
    x0, y0, x1, y1 = p.x, p.y, q.x, q.y
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for pk, qk in ((-dx, x0 - r.x0), (dx, r.x1 - x0), (-dy, y0 - r.y0), (dy, r.y1 - y0)):
        if pk == 0:
            if qk < 0:
                return False
            continue
        t = qk / pk
        if pk < 0:
            if t > t1: return False
            t0 = max(t0, t)
        else:
            if t < t0: return False
            t1 = min(t1, t)
    return t0 < t1


def seg_rect_distance(p, q, r: fitz.Rect) -> float:
    """Minimum distance between segment p–q and rectangle r (0 if they touch)."""
    if seg_intersects_rect(p, q, r):
        return 0.0
    corners = [fitz.Point(r.x0, r.y0), fitz.Point(r.x1, r.y0), fitz.Point(r.x1, r.y1), fitz.Point(r.x0, r.y1)]
    edges = list(zip(corners, corners[1:] + corners[:1]))

    def pt_seg(a, b, c):
        ab, ac = b - a, c - a
        t = max(0.0, min(1.0, (ab.x * ac.x + ab.y * ac.y) / max(ab.x ** 2 + ab.y ** 2, 1e-9)))
        return abs(c - fitz.Point(a.x + t * ab.x, a.y + t * ab.y))

    d = min(pt_seg(p, q, c) for c in corners)
    for a, b in edges:
        d = min(d, pt_seg(a, b, p), pt_seg(a, b, q))
    return d


# ---------------------------------------------------------------- extraction
def labels_of(page) -> list[tuple[fitz.Rect, str]]:
    """Text lines -> tight ink boxes -> stacked lines of one node label (multi-line node text).

    Font bboxes from get_text() carry the font's full ascender/descender (DejaVu in matplotlib
    is ~2.4x the size); the ink of Latin text lives in [baseline-0.75*size, baseline+0.25*size],
    so horizontal lines are tightened to that band. Rotated lines keep their reported bbox."""
    lines: list[tuple[fitz.Rect, str, float]] = []
    for blk in page.get_text("dict")["blocks"]:
        for ln in blk.get("lines", []):
            spans = [sp for sp in ln["spans"] if sp["text"].strip()]
            if not spans:
                continue
            txt = "".join(sp["text"] for sp in spans).strip()
            size = max(sp["size"] for sp in spans)
            r = fitz.Rect()
            for sp in spans:
                r.include_rect(fitz.Rect(sp["bbox"]))
            if abs(ln["dir"][0] - 1) < 1e-3 and abs(ln["dir"][1]) < 1e-3:      # horizontal text
                base = spans[0]["origin"][1]
                r = fitz.Rect(r.x0, base - 0.75 * size, r.x1, base + 0.25 * size)
            lines.append((r, txt, size))
    # merge vertically stacked, horizontally aligned lines of the same size (one node's text)
    merged: list[list] = []
    for r, t, size in sorted(lines, key=lambda b: (b[0].y0, b[0].x0)):
        for m in merged:
            mr, msize = m[0], m[2]
            overlap = min(r.x1, mr.x1) - max(r.x0, mr.x0)
            if (abs(size - msize) < 0.3 and abs(r.y0 - mr.y1) < 0.5 * size
                    and overlap > 0.6 * min(r.width, mr.width)
                    and min(r.width, mr.width) > 0.35 * max(r.width, mr.width)):   # a tick under an axis label is not one label
                mr.include_rect(r); m[1] = m[1] + " / " + t
                break
        else:
            merged.append([r, t, size])
    return [(r, t) for r, t, _ in merged if r.width > 0.5 and r.height > 0.5]


def _loops(items) -> bool:
    """A stroked path whose last point returns to its first point is a closed outline
    (TikZ rounded rectangles end with a curve back to the start, without an explicit closePath)."""
    if len(items) < 3:
        return False
    first = items[0][1]
    last = items[-1][-1] if items[-1][0] in ("l", "c") else None
    if items[0][0] in ("re", "qu") or last is None:
        return items[0][0] in ("re", "qu")
    return abs(first - last) < 0.05


def _visible(p, q, r):
    """The part of the segment p-q that lies inside the rectangle r (Liang-Barsky), or None."""
    dx, dy, t0, t1 = q.x - p.x, q.y - p.y, 0.0, 1.0
    for den, num in ((-dx, p.x - r.x0), (dx, r.x1 - p.x), (-dy, p.y - r.y0), (dy, r.y1 - p.y)):
        if den == 0:
            if num < 0:
                return None
        elif den < 0:
            t0 = max(t0, num / den)
        else:
            t1 = min(t1, num / den)
    if t0 > t1:
        return None
    return fitz.Point(p.x + t0 * dx, p.y + t0 * dy), fitz.Point(p.x + t1 * dx, p.y + t1 * dy)


def paths_of(page):
    """-> segments [(p, q, path_index)], shapes [(rect, index, closed, filled, stroked)] in draw order.

    Every path is cut to the clip region in force where it is drawn. Without that, the tile of a
    hatch pattern (a 72 pt cell that the PDF repeats inside a bar) and the part of a curve beyond
    the axes limits would be read as shapes lying across the page."""
    segs, shapes = [], []
    clips: dict[int, fitz.Rect] = {}                              # nesting level -> clip rectangle opened there
    for idx, d in enumerate(page.get_drawings(extended=True)):    # list order == paint order
        level = d.get("level", 0)
        for lv in [k for k in clips if k >= level]:               # clips opened at this depth or deeper have ended
            del clips[lv]
        if d["type"] == "clip":
            clips[level] = fitz.Rect(d["scissor"])
            continue
        if d["type"] == "group":
            continue
        prect, cut = fitz.Rect(d["rect"]), None
        if clips:
            cut = fitz.Rect(max(c.x0 for c in clips.values()), max(c.y0 for c in clips.values()),
                            min(c.x1 for c in clips.values()), min(c.y1 for c in clips.values()))
            prect = fitz.Rect(max(prect.x0, cut.x0), max(prect.y0, cut.y0), min(prect.x1, cut.x1), min(prect.y1, cut.y1))
            if prect.x0 > prect.x1 or prect.y0 > prect.y1:        # drawn entirely outside its clip region: not on the page
                continue
        stroked = d.get("color") is not None and (d.get("width") or 0) > 0
        if stroked:
            lum = sum(d["color"][:3]) / 3 if len(d["color"]) >= 3 else d["color"][0]
            if (d.get("width") or 0) <= 0.45 and lum >= 0.55:      # hairline in a light grey: a grid line
                FAINT.add(idx)
        filled = d.get("fill") is not None
        closed = bool(d.get("closePath")) or filled or _loops(d["items"])
        if closed:
            shapes.append((prect, idx, True, filled, stroked))
        if not stroked:
            continue
        new = []
        for it in d["items"]:
            kind = it[0]
            if kind == "l":
                new.append((it[1], it[2], idx))
            elif kind == "re":
                r = it[1]
                cs = [fitz.Point(r.x0, r.y0), fitz.Point(r.x1, r.y0), fitz.Point(r.x1, r.y1), fitz.Point(r.x0, r.y1)]
                new += [(a, b, idx) for a, b in zip(cs, cs[1:] + cs[:1])]
            elif kind == "qu":
                q = it[1]; cs = [q.ul, q.ur, q.lr, q.ll]
                new += [(a, b, idx) for a, b in zip(cs, cs[1:] + cs[:1])]
            elif kind == "c":                        # bezier -> 8-point polyline
                p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
                pts = []
                for i in range(9):
                    t = i / 8
                    x = (1-t)**3*p0.x + 3*(1-t)**2*t*p1.x + 3*(1-t)*t**2*p2.x + t**3*p3.x
                    y = (1-t)**3*p0.y + 3*(1-t)**2*t*p1.y + 3*(1-t)*t**2*p2.y + t**3*p3.y
                    pts.append(fitz.Point(x, y))
                new += [(a, b, idx) for a, b in zip(pts, pts[1:])]
        if cut is None:
            segs += new
        else:                                                     # keep the visible part of each segment
            segs += [(*v, i) for a, b, i in new for v in [_visible(a, b, cut)] if v is not None]
    return segs, shapes


# ---------------------------------------------------------------- checks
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


def check(pdf: Path) -> tuple[list[str], list[str]]:
    doc = fitz.open(pdf); page = doc[0]
    FAINT.clear()
    labels = labels_of(page)
    segs, shapes = paths_of(page)
    fails, notes, marks = [], [], []
    if FRAMES:                                                        # the style contract: all four sides of the axes box
        fails += [f"open-frame {m}" for m in open_frames(pdf)]
    grow = fitz.Rect  # alias

    def center(r):
        return fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)

    def own_box(r):
        """Smallest closed shape around the label centre that is box-sized (not a whole-figure frame)."""
        c = [s for s in shapes if s[0].contains(center(r)) and s[0].get_area() < 40 * r.get_area()]
        return min(c, key=lambda s: s[0].get_area()) if c else None

    def backing_index(r):
        """Paint index of the last filled shape that fully covers the label (its mask), or -1."""
        idx = [s[1] for s in shapes if s[3] and (fitz.Rect(s[0]) + (-TOL, -TOL, TOL, TOL)).contains(r)]
        return max(idx) if idx else -1

    # 1. text–text
    for (ra, ta), (rb, tb) in itertools.combinations(labels, 2):
        a = fitz.Rect(ra) + (SHRINK, SHRINK, -SHRINK, -SHRINK); b = fitz.Rect(rb) + (SHRINK, SHRINK, -SHRINK, -SHRINK)
        if a.intersects(b):
            fails.append(f"text-text  '{ta}' overlaps '{tb}'  {rect_mm(ra & rb)}"); marks.append((ra | rb, "fail"))

    for r, t_ in labels:
        own = own_box(r)
        own_rect = own[0] if own else None
        mask_idx = backing_index(r)
        inner = fitz.Rect(r) + (SHRINK, SHRINK, -SHRINK, -SHRINK)
        grown = fitz.Rect(r) + (-TOL, -TOL, TOL, TOL)

        # 2. line–text (paint-order aware) and 5. near
        near = None; grid_hit = False
        for p, q, idx in segs:
            if own_rect is not None and any(s[1] == idx and s[0] == own_rect for s in shapes):
                continue                                              # its own box border
            if any(s[1] == idx and s[2] and s[0].contains(r) and s[0].get_area() > 4 * r.get_area() for s in shapes):
                continue                                              # a closed frame enclosing the label (group box)
            if grown.contains(p) or grown.contains(q):
                continue                                              # arrow starts/ends at this label: fine
            if seg_intersects_rect(p, q, inner):
                if idx > mask_idx and idx in FAINT and not grid_hit:  # a grid line behind the text: worth a note
                    grid_hit = True
                    notes.append(f"grid-text  a grid line runs behind '{t_}' (give the legend a white frame)  {rect_mm(r)}"); marks.append((r, "note"))
                elif idx > mask_idx and idx not in FAINT:             # line painted after the label's backing
                    fails.append(f"line-text  a line is drawn over '{t_}'  {rect_mm(r)}"); marks.append((r, "fail"))
                    break
            else:
                d = seg_rect_distance(p, q, r) * PT2MM
                if d < NEAR_MM and (near is None or d < near):
                    near = d
        if near is not None:
            notes.append(f"near       '{t_}' is {near:.2f} mm from a line  {rect_mm(r)}"); marks.append((r, "note"))

        # 3. text–box: the label pokes into a box it is not inside of
        for srect, idx, closed, filled, _ in shapes:
            if not closed or srect.contains(center(r)) or srect.get_area() > 40 * r.get_area():
                continue
            if srect.intersects(inner) and idx > mask_idx:
                fails.append(f"text-box   '{t_}' pokes into a box at {rect_mm(srect)}"); marks.append((r, "fail"))
                break

        # 4. overflow: the label sticks out of its own box
        if own_rect is not None and not (fitz.Rect(own_rect) + (-TOL, -TOL, TOL, TOL)).contains(r):
            over = max(own_rect.x0 - r.x0, r.x1 - own_rect.x1, own_rect.y0 - r.y0, r.y1 - own_rect.y1)
            fails.append(f"overflow   '{t_}' sticks out of its box by {mm(over)} mm  {rect_mm(r)}"); marks.append((r, "fail"))

    # 6. line–box: a foreign line runs through a stroked box (not a frame, not a label backing)
    boxes = [s for s in shapes if s[4] and s[0].width > 3 / PT2MM and s[0].height > 3 / PT2MM]     # under 3 mm: a data marker or an icon part, not a box
    frames = {s[1] for s in boxes if any(o[1] != s[1] and s[0].contains(o[0]) for o in boxes)}   # boxes that contain other boxes
    grid_over = False
    for srect, idx, _, filled, _ in boxes:
        if idx in frames:
            continue
        inner = fitz.Rect(srect) + (TOL, TOL, -TOL, -TOL)
        grown = fitz.Rect(srect) + (-TOL, -TOL, TOL, TOL)
        for p, q, sidx in segs:
            if sidx == idx or grown.contains(p) or grown.contains(q):
                continue                                              # own border, or the arrow ends at this box
            if any(s[1] == sidx and s[2] for s in shapes):
                continue                                              # another closed shape (nested box, frame): not a line
            if seg_intersects_rect(p, q, inner):
                if sidx in FAINT:                                     # a plot grid behind or across a bar is background
                    if filled and sidx > idx and not grid_over:       # ... worth a note when it is painted over the bars
                        grid_over = True
                        notes.append(f"grid-box   a grid line is painted over the box at {rect_mm(srect)} (put the grid below the data: axes.axisbelow)"); marks.append((srect, "note"))
                    continue
                fails.append(f"line-box   a line runs through the box at {rect_mm(srect)}"); marks.append((srect, "fail"))
                break

    # annotated PNG for the fix loop
    if marks:
        shape = page.new_shape()
        for r, kind in marks:
            shape.draw_rect(fitz.Rect(r) + (-1, -1, 1, 1))
            shape.finish(color=(0.85, 0, 0) if kind == "fail" else (1, 0.55, 0), width=0.6)
        shape.commit()
    page.get_pixmap(dpi=130).save(pdf.with_suffix(".check.png"))
    return fails, notes


if __name__ == "__main__":
    args = sys.argv[1:]
    FRAMES = "--allow-open" not in args
    files = sorted(Path(".").glob("fig-*.pdf")) if "--all" in args else [Path(a) for a in args if a.endswith(".pdf")]
    if not files:
        sys.exit(__doc__)
    bad = 0
    for f in files:
        fails, notes = check(f)
        print(f"== {f.name}: {len(fails)} FAIL, {len(notes)} note  -> {f.with_suffix('.check.png').name}")
        for m in notes: print(f"   note  {m}")
        for m in fails: print(f"   FAIL  {m}")
        bad += bool(fails)
    sys.exit(1 if bad else 0)
