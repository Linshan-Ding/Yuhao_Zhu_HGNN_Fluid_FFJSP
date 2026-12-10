"""Shared data access and method styling for the data figures.

Every data figure reads the frozen formal results in docs/paired-paper/formal/paper_assets (the same files
make_tables.py reads), so a figure and the tables can never disagree. One method keeps one colour, marker and
name in every figure; the colours are the Okabe-Ito values of scifig_style.py.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from scifig_style import OI

CODE = Path(__file__).resolve().parents[2]
RES = CODE / "docs" / "paired-paper" / "formal" / "paper_assets"
INDEX = CODE / "data" / "instances" / "paired_paper" / "index.csv"

# key: (name in the paper, family, colour, marker, line style)
METHODS = {
    "paired_ppo": ("PPR-AC", "Proposed", OI["vermilion"], "o", "-"),
    "mean_return_ppo": ("PPR-AC w/o DD", "Ablation", OI["orange"], "P", "--"),
    "no_posterior_ppo": ("PPR-AC w/o PE", "Ablation", OI["purple"], "X", "--"),
    "six_arrival": ("PSL", "Version", OI["blue"], "s", "-."),
    "legal_rollout": ("KOR", "Planner", OI["sky"], "D", ":"),
    "SPT-mixed": ("SPT-CR", "Rule", OI["gray"], "^", (0, (4, 1.5))),
    "SPT": ("SPT", "Rule", OI["gray"], "^", (0, (4, 1.5))),
    "EDD": ("EDD", "Rule", OI["gray"], "^", (0, (4, 1.5))),
    "ppo": ("PPO", "DRL", OI["green"], "v", (0, (1, 1))),
    "a2c": ("A2C", "DRL", OI["green"], "v", (0, (1, 1))),
    "dqn": ("DQN", "DRL", OI["green"], "v", (0, (1, 1))),
    "ddqn": ("DDQN", "DRL", OI["green"], "v", (0, (1, 1))),
    "hgnn": ("HGNN", "DRL", OI["green"], "v", (0, (1, 1))),
    "dual_attention": ("DAN", "DRL", OI["green"], "v", (0, (1, 1))),
    "full": ("SA-GRL", "DRL", OI["green"], "v", (0, (1, 1))),
}
# The supplementary ablation adds PPR-AC w/o LC, the decision rule of the untrained network, to the four panels
# (docs/paired-paper/fixed-head-ablation/published: the formal tables with its rows added, every formal row unchanged)
# and evaluates it with PPR-AC on an independent panel of 90 new instances (.../independent). Figures that show every
# method read these tables with METHODS_ALL; the others keep the formal methods.
SUPPLEMENT = CODE / "docs" / "paired-paper" / "fixed-head-ablation"
SUP_RES = SUPPLEMENT / "published" / "paper_assets"
IND_RES = SUPPLEMENT / "independent" / "paper_assets"
# E2 (round 9): PSL, KOR and the three rules on the same independent panel, next to the published rows of PPR-AC and
# PPR-AC w/o LC (docs/paired-paper/independent-planners, scripts/run_prior_shift.py)
E2_RES = CODE / "docs" / "paired-paper" / "independent-planners" / "paper_assets"
FIXED = "fixed_posterior_head"
METHODS_ALL = {**METHODS, FIXED: ("PPR-AC w/o LC", "Version", "#000000", "h", "--")}
FAMILY_STYLE = {  # legend entries by family
    "Proposed": ("PPR-AC (ours)", OI["vermilion"], "o"),
    "Version": ("Fixed-rule versions", OI["blue"], "s"),
    "Ablation": ("Ablations of PPR-AC", OI["orange"], "P"),
    "Planner": ("External planner", OI["sky"], "D"),
    "Rule": ("Dispatching rules", OI["gray"], "^"),
    "DRL": ("DRL schedulers", OI["green"], "v"),
}


def ranking() -> pd.DataFrame:
    return pd.read_csv(RES / "ranking.csv")


def eta(panel: str) -> pd.Series:
    r = ranking()
    return r[r.tier == panel].set_index("method").mean_eta * 100


def ranking_all() -> pd.DataFrame:
    """Ranking of the four panels with PPR-AC w/o LC added."""
    return pd.read_csv(SUP_RES / "ranking.csv")


def eta_all(panel: str) -> pd.Series:
    r = ranking_all()
    return r[r.tier == panel].set_index("method").mean_eta * 100


def effects_all() -> pd.DataFrame:
    """Paired effects of PPR-AC against every other method on the four panels, PPR-AC w/o LC included."""
    return pd.read_csv(SUP_RES / "paired_effects.csv")


def case_means() -> pd.DataFrame:
    c = pd.read_csv(RES / "case_means.csv")
    ix = pd.read_csv(INDEX)[["case", "tier", "cell", "orders", "rho", "due"]]
    return c.merge(ix, on=["case", "tier"], how="left")


# ---- helpers for the data figures (appended; the definitions above are unchanged) --------------------------------
def name(key: str) -> str:
    """Name of a method in the paper."""
    return METHODS[key][0]


def best_of(family: str, panel: str = "main") -> str:
    """Key of the member of a family ('Rule', 'DRL', ...) with the highest mean fulfillment rate on a panel."""
    e = eta(panel)
    return max((k for k, v in METHODS.items() if v[1] == family), key=lambda k: e[k])


def write_data(stem: str, frame: pd.DataFrame) -> Path:
    """Write the exact numbers a figure draws to data/<stem>.csv, relative to the working folder as save() is."""
    out = Path("data") / f"{stem}.csv"
    out.parent.mkdir(exist_ok=True)
    frame.to_csv(out, index=False, float_format="%.6g")
    return out


def signed(v: float, digits: int = 1) -> str:
    """Value label with an explicit sign and a typographic minus ('+1.2', '−0.3'); an exact zero is '0'."""
    return "0" if abs(v) < 1e-9 else f"{v:+.{digits}f}".replace("-", "−")


def left_edge(fig, *axes) -> float:
    """Figure-fraction x of the leftmost element drawn for these axes (tick labels, axis label, texts)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    x0 = min(ax.get_tightbbox(renderer).x0 for ax in axes)
    return fig.transFigure.inverted().transform((x0, 0))[0]


def panel_label(fig, ax, letter: str, x: float | None = None, top: float | None = None, dy_mm: float = 1.4):
    """'(a)' above the top-left corner of a panel, left-aligned with the panel's leftmost element (x in figure
    fraction, default left_edge(fig, ax)) and dy_mm above the axes frame (or above `top`, in figure fraction)."""
    from scifig_style import MM
    x = left_edge(fig, ax) if x is None else x
    y = (ax.get_position().y1 if top is None else top) + dy_mm * MM / fig.get_figheight()
    return fig.text(x, y, f"({letter})", ha="left", va="bottom")
