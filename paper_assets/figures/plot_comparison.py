"""Fig. comparison: PPR-AC against the 11 external methods and the two fixed-rule versions on the main panel (90 instances).

(a) Mean difference in fulfillment rate, PPR-AC minus the method, in percentage points, with the 95% stratified bootstrap
    interval (paired_effects.csv of the supplementary ablation, whose rows for the formal methods equal those of the
    formal analysis). The methods are grouped by family; the ablations of PPR-AC are in Table ablation.
(b) The same differences instance by instance, sorted by size, for the closest version (PSL), the closest external method
    (KOR), the best rule and the best DRL scheduler (case_means.csv). The counts beside a name are the instances on which
    PPR-AC is better, equal and worse, and every curve is checked against its mean and counts in (a).
This figure merges the former Figs. comparison and instances (2026-12-22). The data drawn are written to
data/fig-comparison.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paperdata import FIXED, METHODS_ALL as METHODS, ROLE, best_of, case_means, effects_all, write_data
from scifig_style import save, use_scifig

W, H = 160.5, 66.0                     # mm; with the 0.5 mm save margins the PDF stays within 162 mm
use_scifig(W, H)
INK, NOTE = ROLE["ink"], ROLE["note"]
eff = effects_all()
eff = eff[(eff.tier == "main") & (eff.main == "paired_ppo")].set_index("other")
rule, drl = best_of("Rule"), best_of("DRL")
FAMILIES = [("fixed-rule versions", "Version"), ("rollout planner", "Planner"), ("dispatching rules", "Rule"), ("DRL schedulers", "DRL")]

fig = plt.figure()
B, T = 9.5, 60.5
ax = fig.add_axes([15.5 / W, B / H, 67.0 / W, (T - B) / H])
y, ticks, out = 0.0, [], []
for g, (label, family) in enumerate(FAMILIES):
    if g:
        ax.axhline(y - 0.3, color="#D5D9DE", lw=0.5, zorder=0)
        y += 0.4
    keys = sorted((k for k in eff.index if METHODS[k][1] == family), key=lambda k: eff.delta[k])
    for i, k in enumerate(keys):
        r, (name, _, color, marker, _) = eff.loc[k], METHODS[k]
        ax.plot([100 * r.ci_low, 100 * r.ci_high], [y, y], color=color, lw=1.0, solid_capstyle="butt", zorder=2)
        ax.plot(100 * r.delta, y, marker=marker, color=color, ms=4.2, mec="white", mew=0.4, ls="none", zorder=3)
        ticks.append((y, name))
        out.append(dict(panel="a", method=k, name=name, family=family, delta_pp=100 * r.delta, ci_low_pp=100 * r.ci_low,
                        ci_high_pp=100 * r.ci_high, wins=int(r.wins), ties=int(r.ties), losses=int(r.losses), cases=int(r.cases)))
        y += 1
    right = family in ("Version", "Planner")
    ax.text(17.0 if right else 0.6, y - 1 - (len(keys) - 1) / 2, label, ha="right" if right else "left", va="center",
            fontsize=7.4, color=NOTE, style="italic", bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
assert len(ticks) == 13
ax.axvline(0, color=INK, lw=0.6, zorder=1)
ax.set_ylim(y - 0.4, -0.7)
ax.set_xlim(-1.2, 17.6)
ax.set_xticks([0, 5, 10, 15])
ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
ax.tick_params(axis="y", length=0)
ax.grid(axis="y", visible=False)
ax.set_xlabel(r"PPR-AC $-$ method, mean difference (pp)")

bx = fig.add_axes([96.0 / W, B / H, 64.0 / W, (T - B) / H])
cm = case_means()
wide = cm[cm.tier == "main"].pivot_table(index="case", columns="method", values="mean_eta") * 100
n = len(wide)
LINES = [(rule, "-", 1.2), (drl, (0, (4, 1.2)), 1.1), ("legal_rollout", "-", 1.5), ("six_arrival", "-", 1.5)]
label = {}
for k, ls, lw in LINES:
    d = (wide["paired_ppo"] - wide[k]).sort_values(ascending=False)
    v, r, color = d.to_numpy(), eff.loc[k], METHODS[k][2]
    assert abs(v.mean() - 100 * r.delta) < 1e-6 and n == r.cases, k
    assert ((v > 1e-9).sum(), (abs(v) <= 1e-9).sum(), (v < -1e-9).sum()) == (r.wins, r.ties, r.losses), k
    bx.step(np.arange(1, n + 1), v, where="mid", color=color, ls=ls, lw=lw, zorder=3)
    if METHODS[k][1] in ("Version", "Planner"):
        bx.fill_between(np.arange(1, n + 1), 0, v, step="mid", color=color, alpha=0.12, lw=0)
    label[k] = f"{METHODS[k][0]}  {r.wins}/{r.ties}/{r.losses}"
    out += [dict(panel="b", method=k, name=METHODS[k][0], family=METHODS[k][1], rank=i + 1, case=c, delta_pp=x) for i, (c, x) in enumerate(d.items())]
bx.axhline(0, color=INK, lw=0.6, zorder=2)
bx.set_xlim(1, n)
bx.set_xticks([1, 30, 60, 90])
bx.set_ylim(-8.5, 35.5)
bx.set_yticks([0, 10, 20, 30])
bx.set_xlabel("Main panel instances, sorted by the difference")
bx.set_ylabel(r"PPR-AC $-$ method (pp)", labelpad=1)
bx.grid(axis="x", visible=False)
kw = dict(fontsize=7.6, color=INK, ha="left", va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
bx.text(27, 21.2, f"{label[rule]} (solid)\n{label[drl]} (dashed)", linespacing=1.15, **kw)
bx.text(32, 3.6, label["legal_rollout"], **kw)
bx.annotate(label["six_arrival"], xy=(14, 1.0), xytext=(18, -6.4), fontsize=7.6, color=INK, ha="left", va="center",
            arrowprops=dict(arrowstyle="-", lw=0.5, color=NOTE, shrinkA=1, shrinkB=1))
fig.text(1.0 / W, (T + 1.4) / H, f"(a) Mean over {n} instances", ha="left", va="bottom")
fig.text(87.5 / W, (T + 1.4) / H, "(b) Every instance, with wins/ties/losses of PPR-AC", ha="left", va="bottom")
save(fig, "fig-comparison")
write_data("fig-comparison", pd.DataFrame(out))
