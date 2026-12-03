"""Fig. transfer: transfer to new layouts and fulfillment against decision time.

(a) Mean on-time rate of every method on the main panel (90 shops, hollow) and on the new layouts
    (8 shops with five or seven stages, six products and three machines per stage, filled), from ranking.csv.
(b) Main-panel on-time rate against the median decision time over the same 180 public states
    (latency.csv, latency samples of all seeds pooled).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paperdata import FAMILY_STYLE, METHODS, RES, eta
from scifig_style import save, use_scifig

use_scifig(width_mm=160, height_mm=64)
main, layout = eta("main"), eta("layout")
lat = pd.read_csv(RES / "latency.csv").set_index("method")

fig = plt.figure()
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.08], wspace=0.36, left=0.135, right=0.99, bottom=0.17, top=0.86)

ax = fig.add_subplot(gs[0])
order = layout.sort_values().index.tolist()
for i, k in enumerate(order):
    name, fam, color, marker, _ = METHODS[k]
    ax.plot([main[k], layout[k]], [i, i], color=color, lw=0.8, zorder=1)
    ax.plot(main[k], i, marker=marker, mfc="white", mec=color, ms=3.4, ls="none", zorder=2)
    ax.plot(layout[k], i, marker=marker, color=color, ms=3.6 if k == "paired_ppo" else 3.2, ls="none", zorder=3)
ax.set_yticks(range(len(order)), [METHODS[k][0] for k in order])
for lbl, k in zip(ax.get_yticklabels(), order):
    if k == "paired_ppo":
        lbl.set_fontweight("bold")
ax.set_xlim(30, 82)
ax.set_ylim(-0.7, len(order) - 0.3)
ax.set_xlabel("Fulfillment rate (%)")
ax.grid(axis="y", visible=False)
h1 = ax.plot([], [], marker="o", mfc="white", mec="black", ls="none", ms=3.4, label="Main panel")[0]
h2 = ax.plot([], [], marker="o", color="black", ls="none", ms=3.4, label="New layouts")[0]
ax.legend(handles=[h1, h2], loc="upper left", frameon=True, framealpha=1, edgecolor="white", borderpad=0.3)
ax.text(-0.31, 1.03, "(a)", transform=ax.transAxes, ha="left", va="bottom")

ax = fig.add_subplot(gs[1])
for k, (name, fam, color, marker, _) in METHODS.items():
    ax.plot(lat.loc[k, "median_ms"], main[k], marker=marker, color=color, ls="none",
            ms=4.0 if k == "paired_ppo" else 3.2, zorder=3 if k == "paired_ppo" else 2)
NOTE = {"paired_ppo": ("PPR-AC", (0, 8), "center"), "mean_return_ppo": ("w/o DD", (5, -9), "left"),
        "no_posterior_ppo": ("w/o PE", (0, -9), "center"), "six_arrival": ("PSL", (-5, -7), "right"),
        "legal_rollout": ("KOR", (7, 0), "left")}
for k, (txt, off, ha) in NOTE.items():
    ax.annotate(txt, (lat.loc[k, "median_ms"], main[k]), xytext=off, textcoords="offset points", ha=ha, va="center",
                fontweight="bold" if k == "paired_ppo" else "normal", bbox=dict(fc="white", ec="none", pad=0.4))
ax.set_xscale("log")
ax.set_xlim(0.1, 300)
ax.set_ylim(46, 76)
ax.set_xlabel("Median decision time (ms)")
ax.set_ylabel("Fulfillment rate, main panel (%)")
handles = [plt.Line2D([], [], marker=m, color=c, ls="none", ms=3.4, label=lab) for lab, c, m in FAMILY_STYLE.values()]
ax.legend(handles=handles, loc="lower center", ncol=2, frameon=True, framealpha=1, edgecolor="white", borderpad=0.3, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.9)
ax.text(-0.17, 1.03, "(b)", transform=ax.transAxes, ha="left", va="bottom")
save(fig, "fig-transfer")
