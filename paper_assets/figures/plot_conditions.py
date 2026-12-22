"""Fig. conditions: PPR-AC in the 18 conditions of the main panel (five instances each), with marginal means.

Rows: due date factor kappa (blocks) and orders per instance; columns: load rho. Condition means from conditions.csv
(factor 'cell'; instance means over the training seeds for learned methods), cells mapped to their levels by the
instance index. The column and the row set apart at the edges are means over the loads and over the rows; they replace the
former Fig. factors (2026-12-22).
(a) Mean fulfillment rate of PPR-AC.
(b) Advantage of PPR-AC over the strongest dispatching rule or DRL scheduler of the condition, or of the pooled conditions at
    the edges, in percentage points; the second line names that method.
(c) PPR-AC minus PSL, in percentage points, on the colour scale of (b), so that equal colours mean equal differences.
The data drawn are written to data/fig-conditions.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.transforms import blended_transform_factory

from paperdata import INDEX, METHODS, RES, ROLE, signed, write_data
from scifig_style import save, use_scifig

W, H = 160.5, 62                       # mm; with the 0.5 mm save margins the PDF stays within 162 mm
use_scifig(W, H)
KAPPA, ORDERS, RHO = [1.5, 2.0], [24, 48, 96], [1.0, 1.3, 1.6]
ROWS = [(k, o) for k in KAPPA for o in ORDERS]
BASELINES = [k for k, v in METHODS.items() if v[1] in ("Rule", "DRL")]

cond = pd.read_csv(RES / "conditions.csv")
cond = cond[cond.tier == "main"]
levels = pd.read_csv(INDEX).query("tier == 'main'").drop_duplicates("cell")[["cell", "orders", "rho", "due"]]
cells = cond[cond.factor == "cell"].merge(levels, left_on="level", right_on="cell")
cells = cells.pivot_table(index=["due", "orders", "rho"], columns="method", values="mean_eta") * 100


def summary(means):                    # one row of method means -> the three quantities of the panels
    best = means[BASELINES].idxmax()
    return dict(ppr_ac_pct=means["paired_ppo"], strongest=best, advantage_pp=means["paired_ppo"] - means[best],
                psl_pct=means["six_arrival"], minus_psl_pp=means["paired_ppo"] - means["six_arrival"])


rows = [dict(kappa=k, orders=o, rho=r, **summary(cells.loc[(k, o, r)])) for k, o in ROWS for r in RHO]
rows += [dict(kappa=k, orders=o, rho="mean", **summary(cells.loc[(k, o)].mean())) for k, o in ROWS]
rows += [dict(kappa="mean", orders="mean", rho=r, **summary(cells.xs(r, level="rho").mean())) for r in RHO]
rows += [dict(kappa="mean", orders="mean", rho="mean", **summary(cells.mean()))]
out = pd.DataFrame(rows)
for r in RHO:                          # the load margins equal the factor rows of the formal analysis
    f = cond[(cond.factor == "rho") & (cond.level.astype(float) == r) & (cond.method == "paired_ppo")].mean_eta.iloc[0] * 100
    assert abs(out[(out.kappa == "mean") & (out.rho == r)].ppr_ac_pct.iloc[0] - f) < 1e-9


def ramp(*colors):
    return LinearSegmentedColormap.from_list("role", colors)


def dark(rgb):                         # WCAG relative luminance below 0.35: write in white
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(rgb)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] < 0.35


TOP = np.ceil(out.advantage_pp.max() / 5) * 5
assert out.minus_psl_pp.min() > -TOP
GAIN, GAIN_NORM = ramp("#7D858F", "#FFFFFF", ROLE["sim"]), Normalize(-TOP, TOP)      # shared by (b) and (c), grey = lower
PANELS = [("ppr_ac_pct", "(a) Fulfillment rate of PPR-AC (%)", ramp("#F6F7F8", "#8C949E"), Normalize(50, 95), lambda v: f"{v:.1f}"),
          ("advantage_pp", "(b) Advantage over rule or DRL (pp)", GAIN, GAIN_NORM, signed),
          ("minus_psl_pp", r"(c) PPR-AC $-$ PSL (pp), scale of (b)", GAIN, GAIN_NORM, lambda v: signed(v, 2))]
CW, RH, GAP = 10.9, 6.35, 1.0          # cell width and height and the gap before the margins, in mm
LEFT, TOPY, STEP = 11.5, 56.5, 51.0
fig = plt.figure()
xs = [0, 1, 2, 3 + GAP / CW]
ys = [0, 1, 2, 3 + 0.5 * GAP / RH, 4 + 0.5 * GAP / RH, 5 + 0.5 * GAP / RH, 6 + 1.5 * GAP / RH]
width, height = xs[-1] + 1, ys[-1] + 1
for p, (col, title, cmap, norm, fmt) in enumerate(PANELS):
    x0 = LEFT + p * STEP
    ax = fig.add_axes([x0 / W, (TOPY - height * RH) / H, width * CW / W, height * RH / H])
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            k, o = ROWS[i] if i < len(ROWS) else ("mean", "mean")
            r = RHO[j] if j < len(RHO) else "mean"
            q = out[(out.kappa == k) & (out.orders == o) & (out.rho == r)].iloc[0]
            fill = cmap(norm(q[col]))
            ax.add_patch(plt.Rectangle((x + 0.01, y + 0.018), 0.98, 0.964, facecolor=fill, edgecolor="none"))
            txt = fmt(q[col]) + ("\n" + METHODS[q.strongest][0] if col == "advantage_pp" else "")
            ax.text(x + 0.5, y + 0.5, txt, ha="center", va="center", color="white" if dark(fill) else "black", fontsize=7, linespacing=0.95)
    for (x, w) in ((0, 3), (xs[-1], 1)):
        for (y, h) in ((0, 3), (ys[3], 3), (ys[-1], 1)):
            ax.add_patch(plt.Rectangle((x, y), w, h, facecolor="none", edgecolor=ROLE["note"], lw=0.5, clip_on=False, zorder=4))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_xticks([x + 0.5 for x in xs], [f"{r:.1f}" for r in RHO] + ["mean"])
    ax.set_yticks([y + 0.5 for y in ys], [f"{o}" for _, o in ROWS] + ["mean"])
    ax.tick_params(length=0, labelleft=(p == 0))
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(r"Load $\rho$")
    if p == 0:
        ax.set_ylabel("Orders per instance")
    if p == len(PANELS) - 1:
        side = blended_transform_factory(ax.transAxes, ax.transData)
        for b, k in enumerate(KAPPA):
            ax.text(1.03, ys[3 * b] + 1.5, rf"$\kappa$ = {k:.1f}", transform=side, rotation=270, ha="center", va="bottom", rotation_mode="anchor")
    fig.text((x0 if p else 1.0) / W, (TOPY + 1.2) / H, title, ha="left", va="bottom")
save(fig, "fig-conditions")
write_data("fig-conditions", out.assign(strongest_name=[METHODS[k][0] for k in out.strongest]))
