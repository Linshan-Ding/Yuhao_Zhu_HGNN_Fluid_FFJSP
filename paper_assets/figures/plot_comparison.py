"""Fig. comparison: PPR-AC against each of the other 15 methods on the main panel (90 instances), PPR-AC w/o LC
(the untrained decision rule) from the supplementary ablation included.

(a) Mean difference in fulfillment rate, PPR-AC minus the method, in percentage points, with the 95% stratified
    bootstrap interval (paired_effects.csv of the supplementary ablation, whose rows for the formal methods equal
    those of the formal analysis: delta, ci_low, ci_high), one row per method, sorted by the difference; the column
    at the right edge of the panel repeats the mean difference.
(b) Instances on which PPR-AC is better than, equal to or worse than the method (paired_effects.csv: wins, ties,
    losses, from the instance means over the training seeds), in the row order of (a); the numbers are the counts.
The data drawn are written to data/fig-comparison.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

from paperdata import METHODS_ALL as METHODS, effects_all, panel_label, signed, write_data
from scifig_style import OI, save, use_scifig

W, H = 160.5, 62                       # mm; with the 0.5 mm save margins the PDF stays within 162 mm
use_scifig(W, H)
eff = effects_all()
eff = eff[(eff.tier == "main") & (eff.main == "paired_ppo")].copy()
for col in ("delta", "ci_low", "ci_high"):
    eff[f"{col}_pp"] = 100 * eff[col]
eff = eff.sort_values("delta_pp").reset_index(drop=True)          # row 0 (top): the closest competitor
eff["name"] = [METHODS[k][0] for k in eff.other]
eff["family"] = [METHODS[k][1] for k in eff.other]
rows = np.arange(len(eff))

fig = plt.figure()
BOTTOM, HEIGHT = 9.5, 47.5
ax = fig.add_axes([20.5 / W, BOTTOM / H, 64.5 / W, HEIGHT / H])
bx = fig.add_axes([89.5 / W, BOTTOM / H, 49 / W, HEIGHT / H], sharey=ax)

# (a) forest plot
ax.axvline(0, color="black", lw=0.6, ls="--", zorder=1)
for i, r in eff.iterrows():
    _, _, color, marker, _ = METHODS[r.other]
    ax.plot([r.ci_low_pp, r.ci_high_pp], [i, i], color=color, lw=1.0, solid_capstyle="butt", zorder=2)
    ax.plot(r.delta_pp, i, marker=marker, color=color, mec="white", mew=0.4, ms=4.0, ls="none", zorder=3)
    ax.text(0.975, i, signed(r.delta_pp), transform=blended_transform_factory(ax.transAxes, ax.transData),
            ha="right", va="center", fontsize=7)
ax.set_ylim(len(eff) - 0.4, -0.6)
ax.set_yticks(rows, eff.name)
ax.tick_params(axis="y", length=0)
ax.set_xlim(-1.5, 20.5)
ax.set_xticks([0, 5, 10, 15])
ax.set_xlabel(r"PPR-AC $-$ method (pp)")
ax.grid(axis="y", visible=False)

# (b) wins, ties and losses out of the 90 instances
OUTCOMES = [("wins", "PPR-AC better", dict(color=OI["vermilion"])),
            ("ties", "Equal", dict(color="white", hatch="//////", hatchcolor=OI["gray"])),
            ("losses", "PPR-AC worse", dict(color=OI["blue"], hatch="xxxx", hatchcolor="white"))]
left = np.zeros(len(eff))
for col, _, style in OUTCOMES:
    bx.barh(rows, eff[col], left=left, height=0.64, edgecolor="white", lw=0.5, **style)
    left += eff[col].to_numpy()
cases = int(eff.cases.iloc[0])
bx.set_xlim(0, cases)
bx.set_xticks(np.linspace(0, cases, 4))
bx.set_xlabel("Instances")
bx.tick_params(axis="y", length=0, labelleft=False)
bx.grid(False)
column = blended_transform_factory(bx.transAxes, bx.transData)
for i, r in eff.iterrows():
    bx.text(1.03, i, f"{r.wins}/{r.ties}/{r.losses}", transform=column, ha="left", va="center", fontsize=7)

handles = [Patch(facecolor=s["color"], edgecolor="white", hatch=s.get("hatch"), hatchcolor=s.get("hatchcolor"), label=lab)
           for _, lab, s in OUTCOMES]
top = (BOTTOM + HEIGHT) / H
fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, top), ncol=3, borderaxespad=0.1,
           handlelength=1.5, handleheight=0.9, handletextpad=0.4, columnspacing=1.0)
panel_label(fig, ax, "a")
panel_label(fig, bx, "b")
save(fig, "fig-comparison")
write_data("fig-comparison", eff.assign(row=rows)[["row", "other", "name", "family", "delta_pp", "ci_low_pp",
                                                   "ci_high_pp", "wins", "ties", "losses", "cases",
                                                   "wilcoxon_p_unadjusted"]].rename(columns={"other": "method"}))
