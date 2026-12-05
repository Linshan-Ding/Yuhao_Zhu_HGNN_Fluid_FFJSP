# figures/scifig_style.py
import matplotlib as mpl

MM = 1 / 25.4                        # mm → inch
# Okabe–Ito 八色,与 scifig-preamble.tex 的 definecolor 完全同值
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "vermilion": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
      "yellow": "#F0E442", "gray": "#6E6E6E"}
# 颜色+线型+marker 三重冗余编码,顺序与 TikZ cycle list `scifig` 一致
CYCLE = [(OI["blue"], "-", "o"), (OI["vermilion"], "--", "s"),
         (OI["green"], ":", "^"), (OI["orange"], "-.", "D"),
         (OI["purple"], (0, (4, 1.5)), "x"), (OI["gray"], (0, (1, 1)), "+")]

def use_scifig(width_mm=84, height_mm=52):
    """默认单栏 84×52mm(高≈宽×0.62);跨栏图传 width_mm=181 等。"""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
        "mathtext.fontset": "stix",              # Times 系数学字体,与正文一致
        "font.size": 8, "axes.labelsize": 8,     # 8pt = \footnotesize
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "legend.frameon": False,
        "axes.linewidth": 0.5, "lines.linewidth": 0.9, "lines.markersize": 2.6,
        # 封闭矩形坐标框:四条脊线全显(风格契约硬要求,勿关 top/right)
        "axes.spines.top": True, "axes.spines.right": True,
        "axes.spines.left": True, "axes.spines.bottom": True,
        "xtick.direction": "in", "ytick.direction": "in",   # 刻度朝内,与闭框风格一致
        "axes.grid": True, "grid.color": "#BFBFBF", "grid.linewidth": 0.3,
        "axes.axisbelow": True,                  # 网格画在数据下面(默认会画在条形之上、穿过柱子)
        "figure.figsize": (width_mm * MM, height_mm * MM),
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,   # 字体内嵌 TrueType,满足期刊 artwork 要求
    })

def save(fig, stem):
    fig.savefig(f"{stem}.pdf")                   # 矢量,进正文
    fig.savefig(f"{stem}.png", dpi=300)          # 位图,仅目检

def drawn_extent_3d(ax, renderer):
    """3D 坐标系实际画出的范围(显示坐标):投影后的立方体八个角 + 三根轴的刻度与轴标题 + 文字。
    Axes3D.get_tightbbox 会把整个坐标区矩形算进去——mplot3d 把它保持成正方形,立方体周围大半是空的。draw 之后调用。"""
    import itertools
    import numpy as np
    from matplotlib.transforms import Bbox
    from mpl_toolkits.mplot3d import proj3d
    corners = np.array(list(itertools.product(ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())))
    xs, ys, _ = proj3d.proj_transform(corners[:, 0], corners[:, 1], corners[:, 2], ax.get_proj())
    box = ax.transData.transform(np.column_stack([xs, ys]))
    parts = [Bbox.from_extents(*box.min(axis=0), *box.max(axis=0))]
    parts += [axis.get_tightbbox(renderer) for axis in (ax.xaxis, ax.yaxis, ax.zaxis)]
    for text in ax.texts:
        if hasattr(text, "_z"):                  # Text3D:按 draw() 实际落笔的位置量
            x, y = text._x, text._y
            text._x, text._y, _ = proj3d.proj_transform(x, y, text._z, ax.get_proj())
            try:
                parts.append(text.get_window_extent(renderer))
            finally:
                text._x, text._y = x, y
        else:
            parts.append(text.get_window_extent(renderer))
    return Bbox.union([b for b in parts if b is not None and b.width > 0])

def save_exact(fig, stem):
    """按 figsize 原样出图,不裁边:手工排版的图(3D 面板)用它。出图前核对没有图元画到画布外(容差 0.3 mm)。"""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [a.get_tightbbox(r) for a in fig.get_children() if a not in fig.axes and a.get_visible()]
    boxes += [drawn_extent_3d(ax, r) if ax.name == "3d" else ax.get_tightbbox(r) for ax in fig.axes if ax.get_visible()]
    used = Bbox.union([b for b in boxes if b is not None and b.width > 0]).transformed(fig.dpi_scale_trans.inverted())
    w, h = fig.get_size_inches()
    slack = 0.3 * MM
    if used.x0 < -slack or used.y0 < -slack or used.x1 > w + slack or used.y1 > h + slack:
        raise SystemExit(f"{stem}: 有图元画到画布外 ({used.x0 / MM:.1f}, {used.y0 / MM:.1f})-({used.x1 / MM:.1f}, {used.y1 / MM:.1f}) mm,"
                         f" 画布 {w / MM:.1f} x {h / MM:.1f} mm")
    full = Bbox.from_bounds(0, 0, w, h)
    fig.savefig(f"{stem}.pdf", bbox_inches=full)
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches=full)
