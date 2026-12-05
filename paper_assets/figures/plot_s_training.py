"""Supplementary figure: training on the fixed training shop (24 orders), from training_epochs.csv.

(a) PPR-AC: on-time rate of the sampled PPO episodes, of the replayed best schedule found so far (self-imitation
    target) and of the greedy schedule before and after each batch update; mean over the three seeds, sampled
    episodes smoothed over 25 consecutive episodes.
(b) DRL schedulers: on-time rate of their training episodes, mean over the three seeds, smoothed over 25 episodes.
The greedy schedule of PPR-AC stays at 16 of 24 orders throughout (asserted in make_tables.py, claim A13).
"""
import matplotlib.pyplot as plt
import pandas as pd

from paperdata import METHODS, RES
from scifig_style import CYCLE, save, use_scifig

use_scifig(width_mm=164, height_mm=58)
ep = pd.read_csv(RES / "training_epochs.csv")
ep["pct"] = 100 * ep.eta
fig, axes = plt.subplots(1, 2, gridspec_kw=dict(wspace=0.22, left=0.07, right=0.995, bottom=0.2, top=0.82), sharey=True)

ax = axes[0]
ours = ep[ep.method == "paired_ppo"]
ROLES = [("on_policy_ppo", "Sampled episodes", "-", 25), ("witness_replay", "Best schedule found", "--", 1),
         ("greedy_after", "Greedy schedule", ":", 1)]
colors = ["#D55E00", "#0072B2", "#000000"]
for (role, label, ls, w), c in zip(ROLES, colors):
    s = ours[ours.role == role].groupby("epoch").pct.mean().sort_index()
    if w > 1:
        s = s.rolling(w, min_periods=1).mean()
    ax.plot(s.index, s.values, ls=ls, color=c, label=label, lw=0.9)
ax.set_xlabel("Training episode")
ax.set_ylabel("Fulfillment rate on the training shop (%)")
ax.set_xlim(0, 1500)
ax.set_ylim(40, 90)
ax.text(0.03, 1.03, "(a) PPR-AC", transform=ax.transAxes, ha="left", va="bottom")
ax.legend(loc="lower right", frameon=True, framealpha=1, edgecolor="white", borderaxespad=0.8)

ax = axes[1]
for (k, (c, ls, _)) in zip(["ppo", "a2c", "dqn", "ddqn", "hgnn", "dual_attention", "full"], CYCLE + [("#56B4E9", "-", "")]):
    s = ep[ep.method == k].groupby("epoch").pct.mean().sort_index().rolling(25, min_periods=1).mean()
    ax.plot(s.index, s.values, ls=ls, color=c, label=METHODS[k][0], lw=0.8)
ax.set_xlabel("Training episode")
ax.set_xlim(0, 1500)
ax.text(0.03, 1.03, "(b) DRL schedulers", transform=ax.transAxes, ha="left", va="bottom")
ax.legend(loc="upper center", ncol=4, frameon=True, framealpha=1, edgecolor="white", borderaxespad=0.6, columnspacing=0.7, handlelength=1.8, handletextpad=0.4)
save(fig, "fig-s-training")
