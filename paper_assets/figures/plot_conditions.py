"""Fig. conditions: PPR-AC in the 18 conditions of the main panel (five instances each).

Rows: due date factor kappa (blocks) and orders per instance; columns: load rho. Condition means from conditions.csv
(factor 'cell'; instance means over the training seeds for learned methods), cells mapped to their levels by the
instance index.
(a) Mean fulfillment rate of PPR-AC.
(b) Advantage of PPR-AC over the strongest dispatching rule or DRL scheduler of the condition, in percentage points; the
    second line names that method.
(c) PPR-AC minus PSL, in percentage points, on a diverging scale centred at 0 (0: equal condition means).
Colour scales are ramps of Okabe-Ito colours (grey, vermilion, blue-white-vermilion); text switches to white on dark
cells. The data drawn are written to data/fig-conditions.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.transforms import blended_transform_factory

from paperdata import INDEX, METHODS, RES, panel_label, signed, write_data
from scifig_style import OI, save, use_scifig

W, H = 160.5, 60                       # mm; with the 0.5 mm save margins the PDF stays within 162 mm
use_scifig(W, H)
KAPPA, ORDERS, RHO = [1.5, 2.0], [24, 48, 96], [1.0, 1.3, 1.6]
ROWS = [(k, o) for k in KAPPA for o in ORDERS]
BASELINES = [k for k, v in METHODS.items() if v[1] in ("Rule", "DRL")]

cond = pd.read_csv(RES / "conditions.csv")
cond = cond[(cond.tier == "main") & (cond.factor == "cell")]
levels = pd.read_csv(INDEX).query("tier == 'main'").drop_duplicates("cell")[["cell", "orders", "rho", "due"]]
cond = cond.merge(levels, left_on="level", right_on="cell")
wide = cond.pivot_table(index=["due", "orders", "rho"], columns="method", values="mean_eta") * 100
wide["best_baseline"] = wide[BASELINES].idxmax(axis=1)
wide["ours"] = wide["paired_ppo"]
wide["lead"] = wide["paired_ppo"] - wide[BASELINES].max(axis=1)
wide["vs_psl"] = wide["paired_ppo"] - wide["six_arrival"]


def grid(col):
    return np.array([[wide.loc[(k, o, r), col] for r in RHO] for k, o in ROWS])


def ramp(*colors):
    return LinearSegmentedColormap.from_list("okabe_ito", colors)


def dark(rgb):                                   # WCAG relative luminance below 0.35: write in white
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(rgb)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] < 0.35


lo, hi = np.floor(grid("ours").min() / 10) * 10, np.ceil(grid("ours").max() / 5) * 5
lead_max = np.ceil(grid("lead").max() / 5) * 5
psl_max = np.ceil(np.abs(grid("vs_psl")).max() * 5) / 5
PANELS = [("ours", "PPR-AC fulfillment rate (%)", ramp("#F4F4F4", OI["gray"]), Normalize(lo, hi),
           lambda v: f"{v:.1f}", np.arange(lo, hi + 1e-9, 10)),
          ("lead", "Advantage over rule or DRL (pp)", ramp("#FFFFFF", OI["vermilion"]), Normalize(0, lead_max),
           lambda v: signed(v), np.arange(0, lead_max + 1e-9, 5)),
          ("vs_psl", r"PPR-AC $-$ PSL (pp)", ramp(OI["blue"], "#FFFFFF", OI["vermilion"]), Normalize(-psl_max, psl_max),
           lambda v: signed(v, 2), np.linspace(-psl_max, psl_max, 5))]

fig = plt.figure()
LEFT, BOTTOM, SIDE_W, HEAT_H, GAP = 11.0, 9.0, 44.5, 38.5, 6.5
CB_H, CB_GAP = 1.8, 1.4
axes, bars = [], []
for p, (col, label, cmap, norm, fmt, ticks) in enumerate(PANELS):
    x0 = LEFT + p * (SIDE_W + GAP)
    ax = fig.add_axes([x0 / W, BOTTOM / H, SIDE_W / W, HEAT_H / H])
    axes.append(ax)
    z = grid(col)
    ax.imshow(z, cmap=cmap, norm=norm, aspect="auto")
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ink = "white" if dark(cmap(norm(z[i, j]))) else "black"
            txt = fmt(z[i, j])
            if col == "lead":
                txt += "\n" + METHODS[wide.loc[(*ROWS[i], RHO[j]), "best_baseline"]][0]
            ax.text(j, i, txt, ha="center", va="center", color=ink, fontsize=7, linespacing=1.0)
    for b in np.arange(0.5, z.shape[1] - 1, 1):
        ax.axvline(b, color="white", lw=0.6)
    for b in np.arange(0.5, z.shape[0] - 1, 1):
        ax.axhline(b, color="white", lw=2.0 if b == len(ORDERS) - 0.5 else 0.6)
    ax.set_xticks(range(len(RHO)), [f"{r:.1f}" for r in RHO])
    ax.set_yticks(range(len(ROWS)), [f"{o}" for _, o in ROWS])
    ax.tick_params(length=0, labelleft=(p == 0))
    ax.set_xlabel(r"Load $\rho$")
    if p == 0:
        ax.set_ylabel("Orders per instance")
    ax.grid(False)
    cax = fig.add_axes([(x0 + 0.3 * SIDE_W) / W, (BOTTOM + HEAT_H + CB_GAP) / H, 0.7 * SIDE_W / W, CB_H / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(direction="in", length=1.8, pad=1.5)
    cb.outline.set_linewidth(0.5)
    cb.set_label(label, labelpad=2)
    bars.append(cb)
    cb.set_ticks(ticks, labels=[signed(t, 1) if col == "vs_psl" else f"{t:.0f}" for t in ticks])
    if p == len(PANELS) - 1:
        side = blended_transform_factory(ax.transAxes, ax.transData)
        for b, k in enumerate(KAPPA):
            ax.text(1.035, b * len(ORDERS) + (len(ORDERS) - 1) / 2, rf"$\kappa$ = {k:.1f}", transform=side,
                    rotation=270, ha="center", va="bottom", rotation_mode="anchor")

fig.canvas.draw()                                # panel labels on the row of the colour bar labels, at the left
row = min(cb.ax.xaxis.label.get_window_extent().y0 for cb in bars)
row = fig.transFigure.inverted().transform((0, row))[1]
for p, ax in enumerate(axes):
    panel_label(fig, ax, "abc"[p], top=row, dy_mm=0)
save(fig, "fig-conditions")
out = wide.reset_index()[["due", "orders", "rho", "ours", "lead", "best_baseline", "vs_psl", "six_arrival"]]
out = out.rename(columns={"due": "kappa", "ours": "ppr_ac_pct", "lead": "lead_over_best_rule_or_drl_pp",
                          "vs_psl": "ppr_ac_minus_psl_pp", "six_arrival": "psl_pct"})
out["best_baseline_name"] = [METHODS[k][0] for k in out.best_baseline]
write_data("fig-conditions", out.sort_values(["kappa", "orders", "rho"]))
