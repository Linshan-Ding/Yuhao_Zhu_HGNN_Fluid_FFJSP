"""Fig. ladder: what each element of the framework adds, on every panel, and the two ablations of PPR-AC.

(a) Mean difference in fulfillment rate of each step of the evidence ladder (docs/paired-paper/revision/ladder.csv,
    scripts/paper_decomposition.py): strongest rule or DRL scheduler of the panel -> KOR (closed-loop rollout of the
    arrived orders) -> PSL (posterior future orders, paired) -> PPR-AC w/o LC (wider paired query, fixed rule) ->
    PPR-AC (learned calibration), upper method minus lower method in percentage points with the 95% stratified
    bootstrap interval; below the rule, PPR-AC minus each ablation (paired_effects.csv of the supplementary
    ablation). One marker per panel: main panel, independent panel (ladder only; its first step starts from the
    strongest rule, as no DRL scheduler was evaluated there), longer streams, new layouts and small instances.
    Colour: the method that the row adds or removes, as in every figure.
(b) Main panel instances on which the upper method of a row is better than, equal to or worse than the lower one
    (wins, ties and losses of the same files); the numbers are the counts.
The data drawn are written to data/fig-ladder.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

from paperdata import CODE, METHODS_ALL as METHODS, effects_all, panel_label, write_data
from scifig_style import OI, save, use_scifig

W, H = 160.5, 66                       # mm; with the 0.5 mm save margins the PDF stays within 162 mm
use_scifig(W, H)
# row: (label, step of ladder.csv or ablated method, method whose colour the row takes)
ROWS = [("+ Closed-loop rollout", "rollout", "legal_rollout"),
        ("+ Posterior future orders", "posterior", "six_arrival"),
        ("+ Wider paired query", "query", "fixed_posterior_head"),
        ("+ Learned calibration", "calibration", "paired_ppo"),
        ("$-$ Paired query (w/o PE)", "no_posterior_ppo", "no_posterior_ppo"),
        ("$-$ Discount (w/o DD)", "mean_return_ppo", "mean_return_ppo")]
# panel: (legend label, marker, filled, offset within the row)
PANELS = {"main": ("Main", "o", True, -0.30), "independent": ("Independent", "o", False, -0.15),
          "long": ("Longer", "s", True, 0.0), "layout": ("Layouts", "^", True, 0.15), "small": ("Small", "D", True, 0.30)}

lad = pd.read_csv(CODE / "docs" / "paired-paper" / "revision" / "ladder.csv")
lad = lad[lad.label != "total"].rename(columns={"label": "key"})
abl = effects_all()
abl = abl[(abl.main == "paired_ppo") & abl.other.isin(["no_posterior_ppo", "mean_return_ppo"])].rename(
    columns={"tier": "panel"}).assign(key=lambda d: d.other, upper="paired_ppo", lower=lambda d: d.other)
data = pd.concat([lad, abl], ignore_index=True)[["panel", "key", "upper", "lower", "delta", "ci_low", "ci_high", "wins",
                                                 "ties", "losses", "cases"]]
data["row"] = data.key.map({key: i for i, (_, key, _) in enumerate(ROWS)})
assert data.row.notna().all() and len(data) == 4 * 5 + 2 * 4
data["y"] = data.row + data.panel.map({p: v[3] for p, v in PANELS.items()})
for c in ("delta", "ci_low", "ci_high"):
    data[f"{c}_pp"] = 100 * data[c]

fig = plt.figure()
BOTTOM, HEIGHT = 9.5, 45.5
ax = fig.add_axes([33.0 / W, BOTTOM / H, 66.0 / W, HEIGHT / H])
bx = fig.add_axes([105.0 / W, BOTTOM / H, 41.0 / W, HEIGHT / H], sharey=ax)

# (a) step differences with their intervals, one marker per panel
ax.axvline(0, color="black", lw=0.6, ls="--", zorder=1)
for _, r in data.iterrows():
    color = METHODS[dict((key, m) for _, key, m in ROWS)[r.key]][2]
    _, marker, filled, _ = PANELS[r.panel]
    ax.plot([r.ci_low_pp, r.ci_high_pp], [r.y, r.y], color=color, lw=0.9, solid_capstyle="butt", zorder=2)
    ax.plot(r.delta_pp, r.y, marker=marker, mfc=color if filled else "white", mec=color, mew=0.8, ms=3.4, ls="none",
            zorder=3)
for i in range(1, len(ROWS)):
    ax.axhline(i - 0.5, color="#D0D0D0" if i != 4 else "#808080", lw=0.5 if i != 4 else 0.7, zorder=0)
ax.set_ylim(len(ROWS) - 0.5, -0.5)
ax.set_yticks(range(len(ROWS)), [label for label, _, _ in ROWS])
ax.tick_params(axis="y", length=0)
ax.grid(axis="y", visible=False)
lo, hi = data.ci_low_pp.min(), data.ci_high_pp.max()
assert -4 < lo and hi < 20, (lo, hi)
ax.set_xlim(-4, 20)
ax.set_xticks([0, 5, 10, 15])
ax.set_xlabel(r"Upper $-$ lower method (pp)")
handles = [Line2D([], [], marker=m, mfc="black" if f else "white", mec="black", mew=0.8, ms=3.4, ls="none", label=lab)
           for lab, m, f, _ in PANELS.values()]
top = (BOTTOM + HEIGHT) / H
row = top + 5.2 / H                    # the legends sit in a row above the panel labels
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(4.0 / W, row), ncol=5, borderaxespad=0.1, handlelength=1.0,
           handletextpad=0.3, columnspacing=0.9, frameon=False)

# (b) wins, ties and losses of the upper method on the main panel
main = data[data.panel == "main"].sort_values("row").reset_index(drop=True)
OUTCOMES = [("wins", "Upper better", dict(color=OI["vermilion"])),
            ("ties", "Equal", dict(color="white", hatch="//////", hatchcolor=OI["gray"])),
            ("losses", "Upper worse", dict(color=OI["blue"], hatch="xxxx", hatchcolor="white"))]
left = np.zeros(len(main))
for col, _, style in OUTCOMES:
    bx.barh(main.row, main[col].astype(float), left=left, height=0.62, edgecolor="white", lw=0.5, **style)
    left += main[col].astype(float).to_numpy()
cases = int(main.cases.iloc[0])
assert (main.cases == cases).all()
bx.set_xlim(0, cases)
bx.set_xticks(np.linspace(0, cases, 4))
bx.set_xlabel("Main panel instances")
bx.tick_params(axis="y", length=0, labelleft=False)
bx.grid(False)
column = blended_transform_factory(bx.transAxes, bx.transData)
for _, r in main.iterrows():
    bx.text(1.04, r.row, f"{int(r.wins)}/{int(r.ties)}/{int(r.losses)}", transform=column, ha="left", va="center",
            fontsize=7)
fig.legend(handles=[Patch(facecolor=s["color"], edgecolor="white", hatch=s.get("hatch"), hatchcolor=s.get("hatchcolor"),
                          label=lab) for _, lab, s in OUTCOMES],
           loc="lower right", bbox_to_anchor=(1.0, row), ncol=3, borderaxespad=0.1, handlelength=1.5, handleheight=0.9,
           handletextpad=0.4, columnspacing=0.8)

panel_label(fig, ax, "a")
panel_label(fig, bx, "b")
save(fig, "fig-ladder")
data["upper_name"] = [METHODS[k][0] for k in data.upper]
data["lower_name"] = [METHODS[k][0] for k in data.lower]
write_data("fig-ladder", data[["panel", "key", "row", "y", "upper", "upper_name", "lower", "lower_name", "delta_pp",
                               "ci_low_pp", "ci_high_pp", "wins", "ties", "losses", "cases"]])
