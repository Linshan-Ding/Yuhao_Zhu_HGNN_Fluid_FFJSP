"""Fig. efficiency: fulfillment against decision time and the growth of the decision time with the number of orders.

(a) Main-panel mean fulfillment rate (ranking.csv) against the median decision time over the same 180 public states
    of the main panel (latency.csv, the samples of all seeds pooled); PPR from the supplementary ablation,
    timed later on the same states (fixed-head-ablation/published: ranking.csv and latency_samples.csv).
(b) Mean time per decision of a run (seed_scores.csv: decision_seconds / steps) against the orders per instance,
    for instances with load rho = 1.3, the load of the long streams: 24, 48 and 96 orders from the main panel
    (10 instances each), 128 and 192 orders from the long streams (6 instances each); line: median over the runs
    (instances x training seeds), band: interquartile range.
The data drawn are written to data/fig-efficiency.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import LogLocator, NullLocator

from paperdata import FIXED, INDEX, METHODS as FORMAL, METHODS_ALL as METHODS, RES, SUP_RES, best_of, eta_all, panel_label, write_data
from scifig_style import save, use_scifig

W, H = 160.5, 58                       # mm; with the 0.5 mm save margins the PDF stays within 162 mm
use_scifig(W, H)
SHORT = {"mean_return_ppo": "w/o DD", "no_posterior_ppo": "w/o PE", FIXED: "PPR"}     # variant names in tight spots
LOAD, ORDERS = 1.3, [24, 48, 96, 128, 192]
TIME_LIM = (0.05, 3000)
BACK = dict(boxstyle="square,pad=0.15", fc="white", ec="none")      # label backing that masks the grid


def short(k):
    return SHORT.get(k, METHODS[k][0])


fig = plt.figure()
BOTTOM, HEIGHT = 9.0, 44.0
ax = fig.add_axes([11.5 / W, BOTTOM / H, 68 / W, HEIGHT / H])
bx = fig.add_axes([95 / W, BOTTOM / H, 53 / W, HEIGHT / H])

# (a) fulfillment against median decision time
main = eta_all("main")
samples = pd.concat([pd.read_csv(RES / "latency_samples.csv"), pd.read_csv(SUP_RES / "latency_samples.csv")],
                    ignore_index=True)
assert set(samples.method) == set(METHODS)
lat = pd.read_csv(RES / "latency.csv").set_index("method")
lat.loc[FIXED, "median_ms"] = samples.loc[samples.method == FIXED, "milliseconds"].median()
for k, (name, fam, color, marker, _) in METHODS.items():
    big = k == "paired_ppo"
    ax.plot(lat.loc[k, "median_ms"], main[k], marker=marker, color=color, mec="white", mew=0.3, ls="none",
            ms=4.6 if big else 3.8, zorder=3 if big else 2)
# the versions and ablations lie within 0.6 pp of each other: labels set apart, with leader lines where they move far
NOTE = {"paired_ppo": ((0, 11), "center", False), "mean_return_ppo": ((7, 1), "left", False),
        FIXED: ((9, -10), "left", True), "no_posterior_ppo": ((-1, -13), "center", True),
        "six_arrival": ((-9, 5), "right", True), "legal_rollout": ((5, 0), "left", False)}
LEADER = dict(arrowstyle="-", color="#808080", lw=0.4, shrinkA=0, shrinkB=2)
for k, (off, ha, lead) in NOTE.items():
    ax.annotate(short(k), (lat.loc[k, "median_ms"], main[k]), xytext=off, textcoords="offset points", ha=ha,
                va="center", fontsize=7, fontweight="bold" if k == "paired_ppo" else "normal", bbox=BACK,
                arrowprops=LEADER if lead else None)
rules = [k for k, v in METHODS.items() if v[1] == "Rule"]
ax.annotate("Dispatching rules", (lat.loc[rules, "median_ms"].median(), main[rules].max()), xytext=(0, 6),
            textcoords="offset points", ha="center", va="bottom", fontsize=7, bbox=BACK)
drl = [k for k, v in METHODS.items() if v[1] == "DRL"]
ax.annotate("DRL\nschedulers", (lat.loc[drl, "median_ms"].max(), main[drl].mean()), xytext=(6, 0),
            textcoords="offset points", ha="left", va="center", fontsize=7, linespacing=1.0, bbox=BACK)
ax.set_xscale("log")
ax.set_xlim(0.1, 1000)
ax.set_ylim(54, 76)
ax.set_yticks([55, 60, 65, 70, 75])
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlabel("Median decision time (ms)")
ax.set_ylabel("Fulfillment rate, main panel (%)")

# (b) time per decision against orders per instance
runs = pd.read_csv(RES / "seed_scores.csv")
runs = runs.merge(pd.read_csv(INDEX)[["case", "tier", "rho"]], on=["case", "tier"])
runs = runs[runs.tier.isin(["main", "long"]) & np.isclose(runs.rho, LOAD)].copy()
runs["ms_per_decision"] = 1000 * runs.decision_seconds / runs.steps
SCALE = ["paired_ppo", "six_arrival", best_of("DRL"), "legal_rollout"]
assert all(k in FORMAL for k in SCALE)
curves = []
for k in SCALE:
    name, _, color, marker, ls = METHODS[k]
    g = runs[runs.method == k].groupby("orders").ms_per_decision
    c = pd.DataFrame({"median": g.median(), "q25": g.quantile(0.25), "q75": g.quantile(0.75), "runs": g.size(),
                      "mean": g.mean(), "tier": runs[runs.method == k].groupby("orders").tier.first()}).reindex(ORDERS)
    c["method"] = k
    curves.append(c)
    bx.fill_between(ORDERS, c.q25, c.q75, color=color, alpha=0.18, lw=0, zorder=1)
    bx.plot(ORDERS, c["median"], color=color, marker=marker, ls=ls, ms=3.6 if k == "paired_ppo" else 3.2,
            lw=1.1 if k == "paired_ppo" else 0.9, zorder=3)
    bx.annotate(name, (1, c["median"].iloc[-1]), xycoords=("axes fraction", "data"), xytext=(3, 0),
                textcoords="offset points", ha="left", va="center", fontsize=7,
                fontweight="bold" if k == "paired_ppo" else "normal")
bx.set_xlim(0, 210)
bx.set_xticks([0, 50, 100, 150, 200])
bx.set_yscale("log")
bx.set_ylim(TIME_LIM)
bx.set_xlabel("Orders per instance")
bx.set_ylabel("Time per decision (ms)")
bx.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
bx.yaxis.set_minor_locator(NullLocator())

panel_label(fig, ax, "a")
panel_label(fig, bx, "b")
save(fig, "fig-efficiency")
a = pd.DataFrame({"panel": "a", "method": list(METHODS), "median_ms": lat.loc[list(METHODS), "median_ms"].to_numpy(),
                  "main_pct": main[list(METHODS)].to_numpy()})
c = pd.concat(curves).reset_index().rename(columns={"median": "median_ms", "q25": "p25_ms", "q75": "p75_ms",
                                                   "mean": "mean_ms"}).assign(panel="b", rho=LOAD)
out = pd.concat([a, c], ignore_index=True)
out.insert(2, "name", [METHODS[k][0] for k in out.method])
write_data("fig-efficiency", out)
