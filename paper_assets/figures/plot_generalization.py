"""Fig. generalization: new layouts and the distance to the optimum on small instances.

(a) Mean fulfillment rate of every method, PPR-AC w/o LC of the supplementary ablation included, on the 10 main
    panel instances with the same order count, load and due date factors as the new layouts (48 orders, rho = 1.3,
    kappa = 1.5 and 2.0; case_means.csv, hollow) and on the new layouts (8 instances with five or seven stages, six
    products and three machines per stage, ranking.csv, filled); rows sorted by the new-layout mean.
(b) Small instances (8, with 12 or 18 orders): gap between the optimal offline fulfillment rate that CP-SAT proves
    with full information and the online fulfillment rate of the method, in percentage points (offline_gaps.csv:
    optimal_difference; every instance solved to optimality), one point per instance, for PPR-AC, the two lookahead
    planners and the dispatching rule and DRL scheduler with the highest main-panel mean. Points with equal gaps
    are stacked vertically (0.2 row apart); the black bar and the column at the right give the mean gap.
The data drawn are written to data/fig-generalization.csv.
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from paperdata import INDEX, METHODS_ALL, RES, SUP_RES, best_of, eta_all, panel_label, write_data
from scifig_style import save, use_scifig

W, H = 160.5, 58                       # mm; with the 0.5 mm save margins the PDF stays within 162 mm
use_scifig(W, H)
BOTTOM, HEIGHT = 9.5, 43.5
fig = plt.figure()
ax = fig.add_axes([20.5 / W, BOTTOM / H, 56 / W, HEIGHT / H])
bx = fig.add_axes([92.5 / W, BOTTOM / H, 67 / W, HEIGHT / H])

# (a) main panel against new layouts
layout = eta_all("layout")
ix = pd.read_csv(INDEX)
same = ix[(ix.tier == "main") & (ix.orders == 48) & (ix.rho == 1.3)].case
lay_ix = ix[ix.tier == "layout"]
assert len(same) == 10 and set(lay_ix.orders) == {48} and set(lay_ix.rho) == {1.3}
cm = pd.read_csv(SUP_RES / "case_means.csv")
main = cm[(cm.tier == "main") & cm.case.isin(same)].groupby("method").mean_eta.mean() * 100
order = layout.sort_values(ascending=False).index.tolist()
for i, k in enumerate(order):
    _, _, color, marker, _ = METHODS_ALL[k]
    big = k == "paired_ppo"
    ax.plot([main[k], layout[k]], [i, i], color=color, lw=0.9, zorder=1, solid_capstyle="butt")
    ax.plot(main[k], i, marker=marker, mfc="white", mec=color, mew=0.8, ms=3.8 if big else 3.4, ls="none", zorder=2)
    ax.plot(layout[k], i, marker=marker, color=color, mec=color, ms=3.8 if big else 3.4, ls="none", zorder=3)
ax.set_ylim(len(order) - 0.4, -0.6)
ax.set_yticks(range(len(order)), [METHODS_ALL[k][0] for k in order])
for lbl, k in zip(ax.get_yticklabels(), order):
    lbl.set_fontweight("bold" if k == "paired_ppo" else "normal")
ax.tick_params(axis="y", length=0)
ax.set_xlim(30, 82)
ax.set_xticks([30, 40, 50, 60, 70, 80])
ax.set_xlabel("Fulfillment rate (%)")
ax.grid(axis="y", visible=False)
ax.legend(handles=[Line2D([], [], marker="o", mfc="white", mec="black", mew=0.8, ls="none", ms=3.6,
                          label="Main panel, same conditions"),
                   Line2D([], [], marker="o", color="black", ls="none", ms=3.6, label="New layouts")],
          loc="upper left", borderaxespad=0.4, handletextpad=0.2, labelspacing=0.3,
          frameon=True, framealpha=1, facecolor="white", edgecolor="none", borderpad=0.3)

# (b) small instances: gap to the proven optimum
SHOW = ["paired_ppo", "six_arrival", "legal_rollout", best_of("Rule"), best_of("DRL")]
gaps = pd.read_csv(RES / "offline_gaps.csv")
assert (gaps.status == "OPTIMAL").all()
gaps = gaps[gaps.method.isin(SHOW)].copy()
gaps["gap_pp"] = 100 * gaps.optimal_difference
mean = gaps.groupby("method").gap_pp.mean()
rows_b = sorted(SHOW, key=lambda k: (mean[k], SHOW.index(k)))
gaps["row"] = gaps.method.map({k: i for i, k in enumerate(rows_b)})
same = [gaps.method, gaps.gap_pp.round(9)]
gaps["offset"] = (gaps.groupby(same).cumcount() - (gaps.groupby(same).gap_pp.transform("size") - 1) / 2) * 0.2
column = blended_transform_factory(bx.transAxes, bx.transData)
for k in rows_b:
    _, _, color, marker, _ = METHODS_ALL[k]
    g = gaps[gaps.method == k]
    i = g.row.iloc[0]
    bx.plot(g.gap_pp, i + g.offset, marker=marker, color=color, mec="white", mew=0.3, ms=4.0, ls="none", zorder=3)
    bx.plot([mean[k]] * 2, [i - 0.36, i + 0.36], color="black", lw=1.3, zorder=2, solid_capstyle="butt")
    bx.text(0.975, i, f"{mean[k]:.1f}", transform=column, ha="right", va="center", fontsize=7)
bx.text(0.975, -0.68, "Mean", transform=column, ha="right", va="center", fontsize=7)
bx.set_ylim(len(rows_b) - 0.5, -1.05)
bx.set_yticks(range(len(rows_b)), [METHODS_ALL[k][0] for k in rows_b])
for lbl, k in zip(bx.get_yticklabels(), rows_b):
    lbl.set_fontweight("bold" if k == "paired_ppo" else "normal")
bx.tick_params(axis="y", length=0)
bx.set_xlim(-2, 40)
bx.set_xticks([0, 10, 20, 30])
bx.set_xlabel("Gap to the CP-SAT optimum (pp)")
bx.grid(axis="y", visible=False)

panel_label(fig, ax, "a")
panel_label(fig, bx, "b")
save(fig, "fig-generalization")
a = pd.DataFrame({"panel": "a", "method": order, "row": range(len(order)), "main_same_conditions_pct": main[order].to_numpy(),
                  "layout_pct": layout[order].to_numpy()})
b = gaps.assign(panel="b", mean_gap_pp=gaps.method.map(mean), online_pct=100 * gaps.online_eta,
                optimum_pct=100 * gaps.offline_feasible_eta, y_drawn=gaps.row + gaps.offset)
b = b[["panel", "method", "row", "case", "online_pct", "optimum_pct", "gap_pp", "mean_gap_pp", "y_drawn"]]
out = pd.concat([a, b], ignore_index=True)
out.insert(2, "name", [METHODS_ALL[k][0] for k in out.method])
write_data("fig-generalization", out)
