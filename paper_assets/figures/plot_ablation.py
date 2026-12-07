"""Fig. ablation: what each component of PPR-AC adds, on every panel.

(a) Change of the mean fulfillment rate when one component is removed, variant minus PPR-AC in percentage points, with
    the 95% stratified bootstrap interval (paired_effects.csv of the supplementary ablation, sign reversed: delta,
    ci_low, ci_high are PPR-AC minus the method). One row per variant, in the order of Table ablation; within a row
    one marker per panel: main panel, independent panel (PPR-AC w/o LC only, independent/paired_effects.csv), longer
    streams, new layouts and small instances. Colour: the method, as in every figure; marker: the panel.
(b) Instances on which PPR-AC is better than, equal to or worse than the variant on the main panel and, for
    PPR-AC w/o LC, on the independent panel (wins, ties, losses of the same files); the numbers are the counts.
The data drawn are written to data/fig-ablation.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

from paperdata import FIXED, IND_RES, METHODS_ALL as METHODS, effects_all, panel_label, write_data
from scifig_style import OI, save, use_scifig

W, H = 160.5, 58                       # mm; with the 0.5 mm save margins the PDF stays within 162 mm
use_scifig(W, H)
VARIANTS = ["no_posterior_ppo", FIXED, "mean_return_ppo", "six_arrival"]
# panel: (legend label, marker, filled, offset within the row)
PANELS = {"main": ("Main", "o", True, -0.30), "independent": ("Independent", "o", False, -0.15),
          "long": ("Longer", "s", True, 0.0), "layout": ("Layouts", "^", True, 0.15), "small": ("Small", "D", True, 0.30)}

eff = effects_all()
eff = eff[(eff.main == "paired_ppo") & eff.other.isin(VARIANTS)].copy()
ind = pd.read_csv(IND_RES / "paired_effects.csv").assign(tier="independent")
eff = pd.concat([eff, ind[ind.other == FIXED]], ignore_index=True)
# variant minus PPR-AC: the sign of the files reversed, the interval bounds swapped
eff["change_pp"], eff["low_pp"], eff["high_pp"] = -100 * eff.delta, -100 * eff.ci_high, -100 * eff.ci_low
eff["row"] = eff.other.map({k: i for i, k in enumerate(VARIANTS)})
eff["y"] = eff.row + eff.tier.map({p: v[3] for p, v in PANELS.items()})

fig = plt.figure()
BOTTOM, HEIGHT = 9.5, 41.5
ax = fig.add_axes([23.0 / W, BOTTOM / H, 60.0 / W, HEIGHT / H])
bx = fig.add_axes([112.5 / W, BOTTOM / H, 35.5 / W, HEIGHT / H])

# (a) change with its interval, one marker per panel
ax.axvline(0, color="black", lw=0.6, ls="--", zorder=1)
for _, r in eff.iterrows():
    _, _, color, _, _ = METHODS[r.other]
    _, marker, filled, _ = PANELS[r.tier]
    ax.plot([r.low_pp, r.high_pp], [r.y, r.y], color=color, lw=0.9, solid_capstyle="butt", zorder=2)
    ax.plot(r.change_pp, r.y, marker=marker, mfc=color if filled else "white", mec=color, mew=0.8, ms=3.4, ls="none",
            zorder=3)
for i in range(1, len(VARIANTS)):
    ax.axhline(i - 0.5, color="#D0D0D0", lw=0.5, zorder=0)
ax.set_ylim(len(VARIANTS) - 0.5, -0.5)
ax.set_yticks(range(len(VARIANTS)), [METHODS[k][0] for k in VARIANTS])
ax.tick_params(axis="y", length=0)
ax.grid(axis="y", visible=False)
ax.set_xlim(-3.6, 1.6)
ax.set_xticks([-3, -2, -1, 0, 1])
ax.set_xlabel(r"Variant $-$ PPR-AC (pp)")
handles = [Line2D([], [], marker=m, mfc="black" if f else "white", mec="black", mew=0.8, ms=3.4, ls="none", label=lab)
           for lab, m, f, _ in PANELS.values()]
top = (BOTTOM + HEIGHT) / H
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(7.0 / W, top), ncol=5, borderaxespad=0.1, handlelength=1.0,
           handletextpad=0.3, columnspacing=0.9, frameon=False)

# (b) wins, ties and losses of PPR-AC on the main panel and, for PPR-AC w/o LC, on the independent panel
bars = [(k, "main") for k in VARIANTS[:2]] + [(FIXED, "independent")] + [(k, "main") for k in VARIANTS[2:]]
wtl = pd.DataFrame([eff[(eff.other == k) & (eff.tier == p)].iloc[0] for k, p in bars]).reset_index(drop=True)
short = {"no_posterior_ppo": "w/o PE", FIXED: "w/o LC", "mean_return_ppo": "w/o DD", "six_arrival": "PSL"}
labels = [f"{short[k]}, {'independent' if p == 'independent' else 'main'}" for k, p in bars]
OUTCOMES = [("wins", "PPR-AC better", dict(color=OI["vermilion"])),
            ("ties", "Equal", dict(color="white", hatch="//////", hatchcolor=OI["gray"])),
            ("losses", "PPR-AC worse", dict(color=OI["blue"], hatch="xxxx", hatchcolor="white"))]
rows = np.arange(len(bars))
left = np.zeros(len(bars))
for col, _, style in OUTCOMES:
    bx.barh(rows, wtl[col].astype(float), left=left, height=0.62, edgecolor="white", lw=0.5, **style)
    left += wtl[col].astype(float).to_numpy()
cases = int(wtl.cases.iloc[0])
assert (wtl.cases == cases).all()
bx.set_ylim(len(bars) - 0.5, -0.5)
bx.set_yticks(rows, labels)
bx.tick_params(axis="y", length=0)
bx.set_xlim(0, cases)
bx.set_xticks(np.linspace(0, cases, 4))
bx.set_xlabel("Instances")
bx.grid(False)
column = blended_transform_factory(bx.transAxes, bx.transData)
for i, r in wtl.iterrows():
    bx.text(1.04, i, f"{int(r.wins)}/{int(r.ties)}/{int(r.losses)}", transform=column, ha="left", va="center", fontsize=7)
fig.legend(handles=[Patch(facecolor=s["color"], edgecolor="white", hatch=s.get("hatch"), hatchcolor=s.get("hatchcolor"),
                          label=lab) for _, lab, s in OUTCOMES],
           loc="lower right", bbox_to_anchor=(1.0, top), ncol=3, borderaxespad=0.1, handlelength=1.5, handleheight=0.9,
           handletextpad=0.4, columnspacing=0.8)

panel_label(fig, ax, "a")
panel_label(fig, bx, "b")
save(fig, "fig-ablation")
out = eff.assign(name=[METHODS[k][0] for k in eff.other])
write_data("fig-ablation", out[["tier", "other", "name", "row", "y", "change_pp", "low_pp", "high_pp", "wins", "ties",
                                "losses", "cases", "wilcoxon_p_unadjusted"]].rename(columns={"other": "method"}))
