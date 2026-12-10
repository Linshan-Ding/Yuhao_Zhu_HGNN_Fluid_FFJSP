"""Fig. shift: demand departing from the prior (E1, docs/paired-paper/prior-shift, design configs/prior_shift.json).

120 new instances of one shop (48 orders, three stages of two machines, three products): 20 drawn from the model the
posterior assumes (control) and 20 for each of five departures, paired with the control instances by block and
replicate. Six untrained methods, seed 0: PPR-AC w/o LC, PSL, KOR and the rules SPT-CR, SPT and EDD.
(a) Mean fulfillment rate of each method in each condition (condition_ranking.csv), in percent.
(b) PPR-AC w/o LC minus PSL, minus KOR and minus the strongest rule of the condition (the rule with the smallest
    difference), in percentage points with the 95% stratified bootstrap interval (condition_effects.csv); the last
    row is the pooled departure tier of 100 instances, the registered primary result (paired_effects.csv).
The data drawn are written to data/fig-shift.csv.
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from paperdata import CODE, FIXED, METHODS_ALL as METHODS, panel_label, write_data
from scifig_style import save, use_scifig

E1 = CODE / "docs" / "paired-paper" / "prior-shift" / "paper_assets"
COND = {"control": "Control", "burst": "Bursty\narrivals", "skew": "Skewed\nmix", "load": "Higher\nload",
        "drift": "Load\ndrift", "allowance": "Allowance"}
ROW_LABEL = {"control": "Control", "burst": "Bursty arrivals", "skew": "Skewed mix", "load": "Higher load",
             "drift": "Load drift", "allowance": "Allowance", "departure": "All departures"}
ORDER = [FIXED, "six_arrival", "legal_rollout", "SPT-mixed", "SPT", "EDD"]
OFFSET = dict(zip(ORDER, [-0.25, -0.15, -0.05, 0.08, 0.17, 0.26]))
RULES = ["SPT-mixed", "SPT", "EDD"]
# the rules share their colour; here they are told apart by the marker: SPT-CR filled, SPT open, EDD open and inverted
STYLE = {k: (METHODS[k][2], METHODS[k][3], True) for k in ORDER}
STYLE["SPT"] = (METHODS["SPT"][2], "^", False)
STYLE["EDD"] = (METHODS["EDD"][2], "v", False)


def mark(k: str) -> dict:
    color, marker, filled = STYLE[k]
    return dict(marker=marker, mec=color, mew=0.8, mfc=color if filled else "white", ls="none")

crank = pd.read_csv(E1 / "condition_ranking.csv")
ceff = pd.read_csv(E1 / "condition_effects.csv")
peff = pd.read_csv(E1 / "paired_effects.csv")
assert list(dict.fromkeys(crank.tier)) == list(COND) and set(crank.method) == set(ORDER)
assert (ceff.main == FIXED).all() and (peff.main == FIXED).all()

W, H = 160.5, 66                       # mm; with the 0.5 mm save margins the PDF stays within 162 mm
use_scifig(W, H)
BOTTOM, HEIGHT = 12.5, 42.5
fig = plt.figure()
ax = fig.add_axes([13.0 / W, BOTTOM / H, 70.0 / W, HEIGHT / H])
bx = fig.add_axes([112.0 / W, BOTTOM / H, 46.5 / W, HEIGHT / H])

# (a) mean fulfillment rate per condition and method
rows = []
for i, c in enumerate(COND):
    for k in ORDER:
        v = 100 * float(crank[(crank.tier == c) & (crank.method == k)].mean_eta.iloc[0])
        name = METHODS[k][0]
        ax.plot(i + OFFSET[k], v, ms=3.6, zorder=3, **mark(k))
        rows.append(dict(panel="a", condition=c, method=k, name=name, x=i + OFFSET[k], value=v))
for i in range(1, len(COND)):
    ax.axvline(i - 0.5, color="#D0D0D0", lw=0.5, zorder=0)
ax.axvline(0.5, color="#808080", lw=0.7, zorder=0)
ax.set_xlim(-0.5, len(COND) - 0.5)
ax.set_xticks(range(len(COND)), list(COND.values()))
ax.tick_params(axis="x", length=0)
ax.grid(axis="x", visible=False)
lo = min(r["value"] for r in rows)
hi = max(r["value"] for r in rows)
assert 40 < lo and hi < 80, (lo, hi)
ax.set_ylim(40, 80)
ax.set_ylabel(r"Mean fulfillment rate $\bar\eta$ (%)")

# (b) leads of PPR-AC w/o LC per condition and pooled
ROWS_B = list(COND) + ["departure"]
SERIES = [("six_arrival", -0.2), ("legal_rollout", 0.0), ("rule", 0.2)]
bx.axvline(0, color="black", lw=0.6, ls="--", zorder=1)
for j, c in enumerate(ROWS_B):
    eff = peff[peff.tier == "departure"] if c == "departure" else ceff[ceff.tier == c]
    rule = eff[eff.other.isin(RULES)].sort_values(["delta", "ci_low"]).iloc[0]
    for key, dy in SERIES:
        e = rule if key == "rule" else eff[eff.other == key].iloc[0]
        name, color = METHODS[e.other][0], STYLE[e.other][0]
        bx.plot([100 * e.ci_low, 100 * e.ci_high], [j + dy, j + dy], color=color, lw=0.9, solid_capstyle="butt", zorder=2)
        bx.plot(100 * e.delta, j + dy, ms=3.4, zorder=3, **mark(e.other))
        rows.append(dict(panel="b", condition=c, method=e.other, name=name, x=100 * e.delta, value=j + dy,
                         ci_low=100 * e.ci_low, ci_high=100 * e.ci_high, wins=int(e.wins), ties=int(e.ties),
                         losses=int(e.losses), cases=int(e.cases), series=key))
for j in range(1, len(ROWS_B)):
    strong = j in (1, len(ROWS_B) - 1)          # after the control row and before the pooled row
    bx.axhline(j - 0.5, color="#808080" if strong else "#D0D0D0", lw=0.7 if strong else 0.5, zorder=0)
bx.set_ylim(len(ROWS_B) - 0.5, -0.5)
bx.set_yticks(range(len(ROWS_B)), [ROW_LABEL[c] for c in ROWS_B])
bx.tick_params(axis="y", length=0)
bx.grid(axis="y", visible=False)
blo = min(r["ci_low"] for r in rows if r["panel"] == "b")
bhi = max(r["ci_high"] for r in rows if r["panel"] == "b")
assert -2 < blo and bhi < 16, (blo, bhi)
bx.set_xlim(-2, 16)
bx.set_xticks([0, 5, 10, 15])
bx.set_xlabel(r"PPR-AC w/o LC $-$ method (pp)")

# one legend for both panels: the six methods; in (b) the rule is the strongest of the condition
handles = []
for k in ORDER:
    handles.append(Line2D([], [], ms=3.6, label=METHODS[k][0], **mark(k)))
top = (BOTTOM + HEIGHT) / H
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, top + 5.2 / H), ncol=6, borderaxespad=0.1,
           handlelength=1.0, handletextpad=0.3, columnspacing=1.2, frameon=False)
panel_label(fig, ax, "a")
panel_label(fig, bx, "b")
save(fig, "fig-shift")
write_data("fig-shift", pd.DataFrame(rows))
