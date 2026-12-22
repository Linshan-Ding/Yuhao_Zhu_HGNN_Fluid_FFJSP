"""Fig. training: training on the fixed training instance (24 orders) and what it predicts on the main panel.

(a) PPR-AC on the training instance against the training episode (training_epochs.csv): fulfillment rate of the
    sampled PPO episodes (role on_policy_ppo), of the replayed best schedule found so far (witness_replay) and of the
    greedy schedule after each batch update (greedy_after). Sampled episodes are smoothed per seed over 25
    consecutive episodes (trailing mean, as in the earlier supplementary figure); line: mean over the three seeds,
    band: their minimum to maximum.
(b) PPR-AC optimization diagnostics against the update batch (optimization.csv, 125 batches of 12 episodes):
    critic loss, prefitting loss L_pop and policy entropy, each smoothed per seed over 5 batches (trailing mean);
    line: mean over the seeds, band: minimum to maximum.
(c) DRL schedulers on the training instance (role training), smoothed over 25 episodes per seed, mean over the seeds;
    all in the DRL colour, told apart by line style and the labels at the line ends.
(d) Each learned method: mean fulfillment rate of its last 300 sampled training episodes per seed (PPR-AC and its
    variants: on_policy_ppo, DRL schedulers: training), averaged over the seeds, against its main-panel mean
    (ranking.csv). Dashed: equal values.
The data drawn are written to data/fig-training.csv.
"""
import matplotlib.pyplot as plt
import pandas as pd

from paperdata import METHODS, RES, eta, left_edge, panel_label, write_data, ROLE
from scifig_style import MM, save, use_scifig

W, H = 160.5, 91                       # mm; with the 0.5 mm save margins the PDF stays within 162 mm
use_scifig(W, H)
SMOOTH, DIAG_SMOOTH, LAST = 25, 5, 300
DRL = [k for k, v in METHODS.items() if v[1] == "DRL"]
LEARNED = [k for k, v in METHODS.items() if v[1] in ("Proposed", "Ablation", "DRL")]
SHORT = {"mean_return_ppo": "w/o DD", "no_posterior_ppo": "w/o PE"}
DRL_SHADE = [ROLE["drl"], "#8B939B", ROLE["drl"], "#8B939B", ROLE["drl"], "#8B939B", ROLE["drl"]]      # two greys help to follow the lines
DRL_LS = ["-", "--", ":", "-.", (0, (5, 1.5, 1, 1.5, 1, 1.5)), (0, (6, 2)), (0, (1, 2.5))]
ETA_LIM = (40, 85)

ep = pd.read_csv(RES / "training_epochs.csv")
ep["pct"] = 100 * ep.eta
opt = pd.read_csv(RES / "optimization.csv")
opt = opt[opt.method == "paired_ppo"]


def per_seed(frame, value, index, window):
    """Columns: seeds; rows: index; each seed smoothed by a trailing mean over `window` rows."""
    wide = frame.pivot(index=index, columns="seed", values=value).sort_index()
    return wide.rolling(window, min_periods=1).mean() if window > 1 else wide


fig = plt.figure()
L_X, L_W, R_X, R_W = 14.5, 61.5, 104.0, 53.5
B_Y, T_Y, AX_H = 9.0, 54.0, 32.0
ax = fig.add_axes([L_X / W, T_Y / H, L_W / W, AX_H / H])
bx = fig.add_axes([R_X / W, T_Y / H, R_W / W, AX_H / H])
cx = fig.add_axes([L_X / W, B_Y / H, L_W / W, AX_H / H], sharey=ax)
dx = fig.add_axes([R_X / W, B_Y / H, R_W / W, AX_H / H])
rows = []

# (a) PPR-AC on the training instance
ours = ep[ep.method == "paired_ppo"]
ROLES = [("on_policy_ppo", "Sampled episodes", ROLE["sim"], "-", SMOOTH, "default"),
         ("witness_replay", "Best schedule so far", ROLE["planner"], "--", 1, "steps-post"),
         ("greedy_after", "Greedy schedule", "black", ":", 1, "steps-post")]
for role, label, color, ls, window, draw in ROLES:
    s = per_seed(ours[ours.role == role], "pct", "epoch", window)
    mean, lo, hi = s.mean(axis=1), s.min(axis=1), s.max(axis=1)
    step = "post" if draw == "steps-post" else None
    ax.fill_between(s.index, lo, hi, color=color, alpha=0.18, lw=0, step=step, zorder=1)
    ax.plot(s.index, mean, color=color, ls=ls, lw=1.0, drawstyle=draw, label=label, zorder=2)
    rows.append(pd.DataFrame({"panel": "a", "series": role, "method": "paired_ppo", "x": s.index, "mean": mean,
                              "low": lo, "high": hi}))
ax.set_xlim(0, 1500)
ax.set_ylim(ETA_LIM)
ax.set_xlabel("Training episode")
ax.set_ylabel("Fulfillment rate on the\ntraining instance (%)")
ax.legend(loc="lower right", borderaxespad=0.5, handlelength=2.4, labelspacing=0.3, frameon=True, framealpha=1,
          facecolor="white", edgecolor="none", borderpad=0.3)

# (b) PPR-AC optimization diagnostics
DIAG = [("critic_loss", "Critic loss", ROLE["planner"], "-"), ("population_loss", r"Prefitting loss $\mathcal{L}_{\mathrm{pop}}$", ROLE["learn"], "--"),
        ("entropy", "Policy entropy", ROLE["post"], ":")]
SPAN = (70, 110)                                                  # batches spanned by the curve labels
for (col, label, color, ls), above in zip(DIAG, (False, True, True)):
    s = per_seed(opt, col, "batch", DIAG_SMOOTH)
    mean, lo, hi = s.mean(axis=1), s.min(axis=1), s.max(axis=1)
    bx.fill_between(s.index, lo, hi, color=color, alpha=0.18, lw=0, zorder=1)
    bx.plot(s.index, mean, color=color, ls=ls, lw=1.0, zorder=2)
    y = hi.max() + 0.04 if above else lo.min() - 0.04              # clear of the whole band
    bx.text(sum(SPAN) / 2, y, label, ha="center", va="bottom" if above else "top", fontsize=7,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    rows.append(pd.DataFrame({"panel": "b", "series": col, "method": "paired_ppo", "x": s.index, "mean": mean,
                              "low": lo, "high": hi}))
bx.set_xlim(0, opt.batch.max())
bx.set_ylim(0, 1.6)
bx.set_xlabel("Update batch")
bx.set_ylabel("Loss or entropy")

# (c) DRL schedulers on the training instance, labelled at the line ends
ends = {}
for k, ls, shade in zip(DRL, DRL_LS, DRL_SHADE):
    s = per_seed(ep[(ep.method == k) & (ep.role == "training")], "pct", "epoch", SMOOTH)
    mean = s.mean(axis=1)
    cx.plot(s.index, mean, color=shade, ls=ls, lw=1.0, zorder=2)
    ends[k] = (s.index[-1], mean.iloc[-1])
    rows.append(pd.DataFrame({"panel": "c", "series": "training", "method": k, "x": s.index, "mean": mean,
                              "low": s.min(axis=1), "high": s.max(axis=1)}))
gap = 2.9 * MM / (AX_H * MM) * (ETA_LIM[1] - ETA_LIM[0])          # 2.9 mm between labels, in data units
order = sorted(DRL, key=lambda k: -ends[k][1])
ys = [ends[k][1] for k in order]
for _ in range(200):                                              # push labels apart, keep them centred on the ends
    for i in range(1, len(ys)):
        if ys[i - 1] - ys[i] < gap:
            mid = (ys[i - 1] + ys[i]) / 2
            ys[i - 1], ys[i] = mid + gap / 2, mid - gap / 2
for k, y in zip(order, ys):
    x_end, y_end = ends[k]
    cx.annotate(METHODS[k][0], (x_end, y_end), xytext=(1.04, y), textcoords=("axes fraction", "data"), ha="left",
                va="center", fontsize=7, annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color=METHODS[k][2], lw=0.5, shrinkA=0, shrinkB=0, relpos=(0, 0.5)))
cx.set_xlim(0, 1500)
cx.set_xlabel("Training episode")
cx.set_ylabel("Fulfillment rate on the\ntraining instance (%)")

# (d) training instance against main panel
main = eta("main")
x_train = {}
for k in LEARNED:
    role = "training" if METHODS[k][1] == "DRL" else "on_policy_ppo"
    d = ep[(ep.method == k) & (ep.role == role)].sort_values("epoch")
    x_train[k] = d.groupby("seed").tail(LAST).groupby("seed").pct.mean().mean()
X_LIM, Y_LIM = (50, 74), (53, 75)
assert X_LIM[0] < min(x_train.values()) and max(x_train.values()) < X_LIM[1]
assert Y_LIM[0] < main[LEARNED].min() and main[LEARNED].max() < Y_LIM[1]
dx.plot([Y_LIM[0], X_LIM[1]], [Y_LIM[0], X_LIM[1]], color="#808080", lw=0.6, ls="--", zorder=1)
# PPR-AC and its variants: labels beside the markers; the dense DRL group: labels in free space with leader lines
NOTE = {"paired_ppo": (-5, 0, "right"), "mean_return_ppo": (1.5, 6.5, "left"), "no_posterior_ppo": (6, 1.5, "left")}
LEADER = {"ppo": (71.6, 63.4), "a2c": (66.8, 63.4), "dual_attention": (71.8, 57.4), "hgnn": (69.6, 55.4),
          "full": (65.6, 54.6), "dqn": (62.2, 55.4), "ddqn": (58.5, 55.6)}
for k in LEARNED:
    name, _, color, marker, _ = METHODS[k]
    big = k == "paired_ppo"
    dx.plot(x_train[k], main[k], marker=marker, color=color, mec="white", mew=0.3, ms=4.6 if big else 3.8, ls="none",
            zorder=3)
    text = dict(ha="center", va="center", fontsize=7, fontweight="bold" if big else "normal",
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    if k in NOTE:
        ox, oy, ha = NOTE[k]
        dx.annotate(SHORT.get(k, name), (x_train[k], main[k]), xytext=(ox, oy), textcoords="offset points",
                    **{**text, "ha": ha})
    else:
        dx.annotate(name, (x_train[k], main[k]), xytext=LEADER[k], textcoords="data", **text,
                    arrowprops=dict(arrowstyle="-", color="#808080", lw=0.4, shrinkA=1.5, shrinkB=2.5))
dx.set_xlim(X_LIM)
dx.set_ylim(Y_LIM)
dx.set_xlabel("Fulfillment rate on the training instance (%)")
dx.set_ylabel("Fulfillment rate on the\nmain panel (%)")
rows.append(pd.DataFrame({"panel": "d", "series": f"last_{LAST}_sampled_vs_main", "method": LEARNED,
                          "x": [x_train[k] for k in LEARNED], "mean": main[LEARNED].to_numpy()}))

x_left, x_right = left_edge(fig, ax, cx), left_edge(fig, bx, dx)
for a, letter, x in ((ax, "a", x_left), (bx, "b", x_right), (cx, "c", x_left), (dx, "d", x_right)):
    panel_label(fig, a, letter, x=x)
save(fig, "fig-training")
write_data("fig-training", pd.concat(rows, ignore_index=True).assign(name=lambda f: f.method.map(lambda k: METHODS[k][0])))
