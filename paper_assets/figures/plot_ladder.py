"""Fig. ladder: how the advantage over the strongest rule or DRL scheduler builds up, step by step, on every panel.

Each bar is one step of docs/paired-paper/revision/ladder.csv (scripts/paper_decomposition.py), drawn from the level that
the steps before it have reached: strongest rule or DRL scheduler of the panel (zero) -> KOR (closed-loop rollout of the
arrived orders) -> PSL (posterior future orders, paired) -> PPR (wider paired query, fixed rule) -> PPR-AC (learned
calibration). The line in each bar is the 95% stratified bootstrap interval of the step.
(a) Main panel, with the method and the mean fulfillment rate that each step reaches.
(b) The other four panels on one common scale; the number is the total advantage of PPR-AC. On the independent panel no
    DRL scheduler was evaluated, so its zero is the strongest rule.
Colour: the element that the step adds, in the role palette of the schematics. The ablations of PPR-AC are in Table
ablation. The data drawn are written to data/fig-ladder.csv.
"""
import matplotlib.pyplot as plt
import pandas as pd

from paperdata import CODE, METHODS_ALL as METHODS, ROLE, write_data
from scifig_style import save, use_scifig

W, H = 160.5, 58.0                     # mm; with the 0.5 mm save margins the PDF stays within 162 mm
use_scifig(W, H)
KEYS = ["rollout", "posterior", "query", "calibration"]
COLOR = dict(zip(KEYS, [ROLE["sim"], ROLE["post"], ROLE["sim2"], ROLE["learn"]]))
STEP = ["Closed-loop\nrollout", "Posterior\nscenarios", "Wider paired\nquery", "Learned\ncalibration"]
INK, NOTE = ROLE["ink"], ROLE["note"]
lad = pd.read_csv(CODE / "docs" / "paired-paper" / "revision" / "ladder.csv")
WHITE = dict(facecolor="white", edgecolor="none", pad=0.4)      # keeps grid lines out of the value labels
drawn = []


def name(key: str) -> str:
    return METHODS[key][0]


def waterfall(ax, panel: str, width: float):
    """Draw the four steps of a panel; return its rows, the (low, high, top of the interval) of each bar and the total."""
    p = lad[lad.panel == panel].set_index("label")
    level, bars = 0.0, []
    for i, k in enumerate(KEYS):
        r = p.loc[k]
        step, lo, hi = 100 * r.delta, level + 100 * r.ci_low, level + 100 * r.ci_high
        new = level + step
        ax.bar(i, step, bottom=level, width=width, color=COLOR[k], lw=0, zorder=3)
        if abs(step) < 0.12:           # a step of almost zero keeps a visible trace
            ax.plot([i - width / 2, i + width / 2], [level, level], color=COLOR[k], lw=1.6, solid_capstyle="butt", zorder=3)
        ax.plot([i, i], [lo, hi], color=INK, lw=0.7, zorder=4, solid_capstyle="butt")
        if i < 3:
            ax.plot([i + width / 2, i + 1 - width / 2], [new, new], color="#8A9099", lw=0.5, zorder=2)
        drawn.append(dict(panel=panel, step=k, lower=name(r.lower), upper=name(r.upper), bar_from=level, bar_to=new, delta_pp=step,
                          ci_low_pp=100 * r.ci_low, ci_high_pp=100 * r.ci_high, eta_upper_pct=100 * r.eta_upper,
                          wins=int(r.wins), ties=int(r.ties), losses=int(r.losses), cases=int(r.cases)))
        bars.append((level, new, max(hi, new)))
        level = new
    total = 100 * p.loc["total"].delta
    assert abs(total - level) < 1e-6, (panel, total, level)
    return p, bars, total


fig = plt.figure()
B, T = 12.0, 52.0
ax = fig.add_axes([11.5 / W, B / H, 73.0 / W, (T - B) / H])
p, bars, total = waterfall(ax, "main", 0.66)
for i, k in enumerate(KEYS):
    ax.text(i, bars[i][2] + 0.4, f"+{100 * p.loc[k].delta:.2f}", ha="center", va="bottom", fontsize=8, color=INK, bbox=WHITE)
    ax.text(i, -0.215, f"{name(p.loc[k].upper)} {100 * p.loc[k].eta_upper:.2f}%", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=7.2, color=NOTE)
ax.set_xlim(-0.55, 3.55)
ax.set_ylim(0, 14.4)
ax.set_yticks([0, 2, 4, 6, 8, 10, 12])
ax.set_xticks(range(4), STEP, linespacing=0.95)
ax.tick_params(axis="x", length=0, pad=3)
ax.grid(axis="x", visible=False)
ax.set_ylabel("Advantage over the strongest\nrule or DRL scheduler (pp)", labelpad=2)
for x0, x1, text in ((-0.33, 2.33, f"no policy training  +{sum(100 * p.loc[k].delta for k in KEYS[:3]):.2f} pp"),
                     (2.67, 3.33, "learned")):
    ax.plot([x0, x0, x1, x1], [12.5, 12.75, 12.75, 12.5], color=INK, lw=0.6)
    ax.text((x0 + x1) / 2, 13.0, text, ha="center", va="bottom", fontsize=7.6, color=INK)
base = p.loc["rollout"]
ax.text(3.45, 0.35, f"zero = {name(base.lower)}, {100 * base.eta_lower:.2f}%", ha="right", va="bottom", fontsize=7.2, color=NOTE)
fig.text(1.0 / W, (T + 1.4) / H, f"(a) Main panel, {int(base.cases)} instances", ha="left", va="bottom")

X0, GAP, w = 97.0, 1.6, 14.35          # small multiples: left edge, gap and width in mm
TITLE = {"independent": "Independent", "long": "Longer", "layout": "New layouts", "small": "Small"}
first = None
for j, (panel, title) in enumerate(TITLE.items()):
    bx = fig.add_axes([(X0 + j * (w + GAP)) / W, B / H, w / W, (T - B) / H], sharey=first)
    q, bars, total = waterfall(bx, panel, 0.72)
    bx.set_xlim(-0.6, 3.6)
    bx.set_xticks([])
    bx.grid(axis="x", visible=False)
    bx.text(3.42, max(b[2] for b in bars[2:]) + 0.7, f"+{total:.1f}", ha="right", va="bottom", fontsize=7.6, color=INK, bbox=WHITE)
    base = q.loc["rollout"]
    bx.text(0.5, 0.975, f"{title}\n({int(base.cases)})", transform=bx.transAxes, ha="center", va="top", fontsize=7.2, linespacing=1.0)
    bx.text(0.5, -0.03, f"zero =\n{name(base.lower)}\n{100 * base.eta_lower:.2f}%", transform=bx.transAxes, ha="center", va="top",
            fontsize=7, color=NOTE, linespacing=1.05)
    if first is None:
        first = bx
        bx.set_ylim(0, 31)
        bx.set_yticks([0, 5, 10, 15, 20, 25])
    else:
        bx.tick_params(labelleft=False)
fig.text((X0 - 7.0) / W, (T + 1.4) / H, "(b) Other panels, same steps and colors", ha="left", va="bottom")
save(fig, "fig-ladder")
write_data("fig-ladder", pd.DataFrame(drawn))
