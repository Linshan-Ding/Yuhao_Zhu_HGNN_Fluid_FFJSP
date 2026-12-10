"""Fig. efficiency: fulfillment against decision time, the distribution of decision times and their growth with
the number of orders.

(a) Main-panel mean fulfillment rate (ranking.csv) against the median decision time over the same 180 public states
    of the main panel (latency.csv, the samples of all seeds pooled); PPR-AC w/o LC from the supplementary ablation,
    timed later on the same states (fixed-head-ablation/published: ranking.csv and latency_samples.csv).
(b) Decision times of every method on those states (latency_samples.csv, all seeds and the five repeats pooled):
    box from the 25th to the 75th percentile with the median, whiskers from the 5th to the 95th percentile;
    methods grouped into the versions of the framework, the ablations of PPR-AC and the external planner, rules and
    DRL schedulers (thin rules between the groups).
(c) Mean time per decision of a run (seed_scores.csv: decision_seconds / steps) against the orders per instance,
    for instances with load rho = 1.3, the load of the long streams: 24, 48 and 96 orders from the main panel
    (10 instances each), 128 and 192 orders from the long streams (6 instances each); line: median over the runs
    (instances x training seeds), band: interquartile range.
The data drawn are written to data/fig-efficiency.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.ticker import LogLocator, NullLocator

from paperdata import FIXED, INDEX, METHODS as FORMAL, METHODS_ALL as METHODS, RES, SUP_RES, best_of, eta_all, panel_label, write_data
from scifig_style import save, use_scifig

W, H = 160.5, 56                       # mm; with the 0.5 mm save margins the PDF stays within 162 mm
use_scifig(W, H)
SHORT = {"mean_return_ppo": "w/o DD", "no_posterior_ppo": "w/o PE", FIXED: "w/o LC"}     # variant names in tight spots
LOAD, ORDERS = 1.3, [24, 48, 96, 128, 192]
TIME_LIM = (0.05, 3000)
BACK = dict(boxstyle="square,pad=0.15", fc="white", ec="none")      # label backing that masks the grid


def short(k):
    return SHORT.get(k, METHODS[k][0])


fig = plt.figure()
BOTTOM, HEIGHT = 9.0, 42.0
ax = fig.add_axes([11.5 / W, BOTTOM / H, 40 / W, HEIGHT / H])
bx = fig.add_axes([62.5 / W, BOTTOM / H, 40 / W, HEIGHT / H])
cx = fig.add_axes([117 / W, BOTTOM / H, 32 / W, HEIGHT / H])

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

# (b) distribution of the decision times, one row per method, families separated by thin rules
GROUPS = [("Proposed", "Version"), ("Ablation",), ("Planner",), ("Rule",), ("DRL",)]
order = [k for g in GROUPS for k, v in METHODS.items() if v[1] in g]
stats = []
for k in order:
    ms = samples.loc[samples.method == k, "milliseconds"]
    q = ms.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_numpy()
    stats.append(dict(label=k, whislo=q[0], q1=q[1], med=q[2], q3=q[3], whishi=q[4], n=len(ms)))
rows = np.arange(len(order))
art = bx.bxp(stats, positions=rows, widths=0.62, orientation="horizontal", showfliers=False, patch_artist=True,
             medianprops=dict(color="black", lw=0.9), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7), capwidths=0.4)
for i, k in enumerate(order):
    color = METHODS[k][2]
    art["boxes"][i].set(facecolor=(*to_rgb(color), 0.35), edgecolor=color, lw=0.7)
    for part in art["whiskers"][2 * i:2 * i + 2] + art["caps"][2 * i:2 * i + 2]:
        part.set_color(color)
edge = 0
for g in GROUPS[:-1]:
    edge += sum(METHODS[k][1] in g for k in order)
    bx.axhline(edge - 0.5, color="#BFBFBF", lw=0.4, zorder=0)
bx.set_xscale("log")
bx.set_xlim(TIME_LIM)
bx.set_ylim(len(order) - 0.45, -0.55)
bx.set_yticks(rows, [short(k) for k in order], fontsize=7)
for lbl, k in zip(bx.get_yticklabels(), order):
    lbl.set_fontweight("bold" if k == "paired_ppo" else "normal")
bx.tick_params(axis="y", length=0, pad=2)
bx.set_xlabel("Decision time (ms)")
bx.grid(axis="y", visible=False)

# (c) time per decision against orders per instance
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
    cx.fill_between(ORDERS, c.q25, c.q75, color=color, alpha=0.18, lw=0, zorder=1)
    cx.plot(ORDERS, c["median"], color=color, marker=marker, ls=ls, ms=3.6 if k == "paired_ppo" else 3.2,
            lw=1.1 if k == "paired_ppo" else 0.9, zorder=3)
    cx.annotate(name, (1, c["median"].iloc[-1]), xycoords=("axes fraction", "data"), xytext=(3, 0),
                textcoords="offset points", ha="left", va="center", fontsize=7,
                fontweight="bold" if k == "paired_ppo" else "normal")
cx.set_xlim(0, 210)
cx.set_xticks([0, 50, 100, 150, 200])
cx.set_yscale("log")
cx.set_ylim(TIME_LIM)
cx.set_xlabel("Orders per instance")
cx.set_ylabel("Time per decision (ms)")
for a, axis in ((bx, bx.xaxis), (cx, cx.yaxis)):
    axis.set_major_locator(LogLocator(base=10, numticks=10))
    axis.set_minor_locator(NullLocator())

panel_label(fig, ax, "a")
panel_label(fig, bx, "b")
panel_label(fig, cx, "c")
save(fig, "fig-efficiency")
a = pd.DataFrame({"panel": "a", "method": list(METHODS), "median_ms": lat.loc[list(METHODS), "median_ms"].to_numpy(),
                  "main_pct": main[list(METHODS)].to_numpy()})
b = pd.DataFrame([{"panel": "b", "method": s["label"], "row": r, "p05_ms": s["whislo"], "p25_ms": s["q1"],
                   "median_ms": s["med"], "p75_ms": s["q3"], "p95_ms": s["whishi"], "samples": s["n"]}
                  for s, r in zip(stats, rows)])
c = pd.concat(curves).reset_index().rename(columns={"median": "median_ms", "q25": "p25_ms", "q75": "p75_ms",
                                                   "mean": "mean_ms"}).assign(panel="c", rho=LOAD)
out = pd.concat([a, b, c], ignore_index=True)
out.insert(2, "name", [METHODS[k][0] for k in out.method])
write_data("fig-efficiency", out)
