"""Fig. instances: PPR-AC against four methods, instance by instance, on the main panel (90 instances).

Each point is one instance: x is the fulfillment rate of the method, y that of PPR-AC (case_means.csv: mean over the
training seeds for learned methods, the single run otherwise). Panels: (a) PSL and (b) KOR, the two lookahead
planners, (c) SPT-CR, the dispatching rule, and (d) PPO, the DRL scheduler with the highest main-panel mean
(ranking.csv). Points above the dashed diagonal are instances on which PPR-AC is better; the corner counts are the
instances on which PPR-AC is better / equal / worse (W/T/L, as in paired_effects.csv).

Coincident points: instances with identical (x, y) are spread along the diagonal, k-th of n shifted by
(k - (n - 1) / 2) * 0.9 pp on both axes, which keeps every point's vertical distance to the diagonal (the paired
difference) exact; markers are drawn with alpha 0.5 so that remaining overlaps darken.
The data drawn are written to data/fig-instances.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paperdata import METHODS, best_of, case_means, panel_label, write_data
from scifig_style import save, use_scifig

W, H = 160.5, 46                       # mm; with the 0.5 mm save margins the PDF stays within 162 mm
use_scifig(W, H)
SHOW = ["six_arrival", "legal_rollout", best_of("Rule"), best_of("DRL")]
STEP, LIM, TICKS = 0.9, (14, 104), [20, 40, 60, 80, 100]

cm = case_means()
cm = cm[cm.tier == "main"]
wide = cm.pivot_table(index=["case", "orders", "rho", "due"], columns="method", values="mean_eta").reset_index()

fig = plt.figure()
LEFT, BOTTOM, SIDE, GAP = 11.5, 8.5, 33.5, 4.5
rows = []
for col, k in enumerate(SHOW):
    ax = fig.add_axes([(LEFT + col * (SIDE + GAP)) / W, BOTTOM / H, SIDE / W, SIDE / H])
    name, _, color, marker, _ = METHODS[k]
    d = wide[["case", "orders", "rho", "due"]].assign(method=k, x=100 * wide[k], y=100 * wide["paired_ppo"])
    diff = d.y - d.x
    d["outcome"] = np.where(diff > 1e-9, "better", np.where(diff < -1e-9, "worse", "equal"))
    key = [d.x.round(9), d.y.round(9)]
    k_in = d.groupby(key).cumcount()
    n_in = d.groupby(key).x.transform("size")
    d["shift"] = (k_in - (n_in - 1) / 2) * STEP
    rows.append(d)
    ax.plot(LIM, LIM, color="black", lw=0.6, ls="--", zorder=1)
    ax.plot(d.x + d["shift"], d.y + d["shift"], marker=marker, color=color, ms=3.0, mew=0.4, alpha=0.5, ls="none", zorder=2)
    counts = d.outcome.value_counts().reindex(["better", "equal", "worse"], fill_value=0)
    ax.text(0.96, 0.05, "W/T/L\n" + "/".join(str(v) for v in counts), transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, linespacing=1.15, bbox=dict(fc="white", ec="none", pad=0.8))
    ax.set_xlim(LIM)
    ax.set_ylim(LIM)
    ax.set_xticks(TICKS)
    ax.set_yticks(TICKS)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{name} fulfillment rate (%)")
    if col == 0:
        ax.set_ylabel("PPR-AC fulfillment rate (%)")
    else:
        ax.tick_params(labelleft=False)
    panel_label(fig, ax, "abcd"[col])
save(fig, "fig-instances")
out = pd.concat(rows, ignore_index=True)
write_data("fig-instances", out.assign(name=[METHODS[k][0] for k in out.method], x_drawn=out.x + out["shift"],
                                        y_drawn=out.y + out["shift"])
           .rename(columns={"x": "method_pct", "y": "ppr_ac_pct", "shift": "diagonal_shift_pp"})
           [["method", "name", "case", "orders", "rho", "due", "method_pct", "ppr_ac_pct", "outcome",
             "diagonal_shift_pp", "x_drawn", "y_drawn"]])
