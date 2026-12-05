"""Supplementary figure: PPR-AC minus PSL on the main panel by joint condition and by factor level.

(a) Difference of the condition means (five shops per condition) for the 18 joint conditions.
(b)-(d) Difference at each level of the order count, the load and the due-date factor, with a 95% percentile
interval from 10,000 case resamples drawn within each joint condition (the stratification of the formal
analysis, scripts/paper_study/reporting.py:rank_panel, applied per level; seed 229703 as there).
"""
import matplotlib.pyplot as plt
import numpy as np

from paperdata import METHODS, case_means
from scifig_style import save, use_scifig

use_scifig(width_mm=164, height_mm=62)
cm = case_means()
cm = cm[cm.tier == "main"].pivot_table(index=["case", "cell", "orders", "rho", "due"], columns="method",
                                       values="mean_eta").reset_index()
cm["d"] = 100 * (cm["paired_ppo"] - cm["six_arrival"])
rng = np.random.default_rng(229703)


def boot(sub, n=10_000):
    groups = [g.d.to_numpy() for _, g in sub.groupby("cell")]
    stats = np.empty(n)
    for b in range(n):
        stats[b] = np.concatenate([rng.choice(x, size=len(x), replace=True) for x in groups]).mean()
    return sub.d.mean(), np.percentile(stats, 2.5), np.percentile(stats, 97.5)


fig = plt.figure()
gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1, 1, 0.8], wspace=0.5, left=0.08, right=0.995, bottom=0.2, top=0.95)
ax = fig.add_subplot(gs[0])
cell = cm.groupby(["orders", "rho", "due"]).d.mean()
rows = [(o, r) for o in (24, 48, 96) for r in (1.0, 1.3, 1.6)]
mat = np.array([[cell[(o, r, k)] for k in (1.5, 2.0)] for o, r in rows])
lim = np.abs(mat).max()
im = ax.imshow(mat, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        ax.text(j, i, f"{v:+.2f}".replace("-", "−") if abs(v) > 1e-9 else "0", ha="center", va="center",
                color="white" if abs(v) > 0.6 * lim else "black", fontsize=7)
ax.set_xticks([0, 1], ["1.5", "2.0"])
ax.set_yticks(range(len(rows)), [f"{o}, {r:.1f}" for o, r in rows])
ax.set_xlabel(r"Due date factor $\kappa$")
ax.set_ylabel(r"Orders, load $\rho$")
ax.grid(False)
ax.tick_params(length=0)
ax.text(-0.62, -0.95, "(a)", ha="left", va="bottom")

FACTORS = [("orders", "Orders per shop", [24, 48, 96], "{:d}"),
           ("rho", r"Load $\rho$", [1.0, 1.3, 1.6], "{:.1f}"),
           ("due", r"Due date factor $\kappa$", [1.5, 2.0], "{:.1f}")]
_, _, color, marker, _ = METHODS["paired_ppo"]
for col, (f, label, levels, fmt) in enumerate(FACTORS):
    ax = fig.add_subplot(gs[col + 1])
    for i, v in enumerate(levels):
        m, lo, hi = boot(cm[np.isclose(cm[f], v)])
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt=marker, color=color, ms=3.2, capsize=2.2, lw=0.9)
    ax.axhline(0, color="black", lw=0.5, ls="--", zorder=1)
    ax.set_xticks(range(len(levels)), [fmt.format(v) for v in levels])
    ax.set_xlim(-0.45, len(levels) - 0.55)
    ax.set_ylim(-0.8, 1.7)
    ax.set_xlabel(label)
    if col == 0:
        ax.set_ylabel(r"PPR-AC $-$ PSL (pp)")
    ax.text(0.07, 0.93, f"({'bcd'[col]})", transform=ax.transAxes, ha="left", va="top",
            bbox=dict(fc="white", ec="none", pad=0.8))
save(fig, "fig-s-cells")
