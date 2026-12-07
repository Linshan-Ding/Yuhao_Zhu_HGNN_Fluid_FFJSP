"""Fig. factors: on-time rate by instance factor on the main panel (90 instances).

Mean on-time rate at each level of the order count, the load and the due-date factor, for PPR-AC, the two
lookahead planners and the best rule and DRL scheduler (marginal means of conditions.csv, the table the formal
report uses). The differences to PSL per condition are in fig-conditions (plot_conditions.py).
The data drawn are written to data/fig-factors.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paperdata import METHODS, RES, panel_label, write_data
from scifig_style import MM, save, use_scifig

use_scifig(width_mm=160, height_mm=55)
SHOW = ["paired_ppo", "six_arrival", "legal_rollout", "SPT-mixed", "ppo"]
FACTORS = [("orders", "Orders per instance", [24, 48, 96], "{:d}"),
           ("rho", r"Load $\rho$", [1.0, 1.3, 1.6], "{:.1f}"),
           ("due", r"Due date factor $\kappa$", [1.5, 2.0], "{:.1f}")]

cond = pd.read_csv(RES / "conditions.csv")
cond = cond[cond.tier == "main"]
fig, axes = plt.subplots(1, 3, gridspec_kw=dict(wspace=0.08), sharey=True)
rows = []
for col, (f, label, levels, fmt) in enumerate(FACTORS):
    ax = axes[col]
    x = np.arange(len(levels))
    for k in SHOW:
        name, _, color, marker, ls = METHODS[k]
        s = cond[(cond.method == k) & (cond.factor == f)].set_index("level").mean_eta * 100
        rows += [dict(panel="abc"[col], factor=f, level=float(v), method=name, fulfillment_pct=s[float(v)]) for v in levels]
        ax.plot(x, [s[float(v)] for v in levels], color=color, marker=marker, ls=ls, label=name,
                lw=1.1 if k == "paired_ppo" else 0.9, ms=3.4 if k == "paired_ppo" else 2.8, zorder=3 if k == "paired_ppo" else 2)
    ax.set_xticks(x, [fmt.format(v) for v in levels])
    ax.set_xlabel(label)
    ax.set_xlim(-0.35, len(levels) - 0.65)
    ax.set_ylim(46, 84)
    ax.set_yticks([50, 60, 70, 80])
    if col == 0:
        ax.set_ylabel("Fulfillment rate (%)")


handles, labels = axes[0].get_legend_handles_labels()
fig.subplots_adjust(left=0.07, right=0.995, bottom=0.185, top=0.79)
for col, ax in enumerate(axes):          # "(a)" above the top-left corner, as in the other data figures
    panel_label(fig, ax, "abc"[col])
fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=1.4)
write_data("fig-factors", pd.DataFrame(rows))
save(fig, "fig-factors")
