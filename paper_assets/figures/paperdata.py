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
    "mean_return_ppo": ("PPR-AC w/o DD", "Variant", OI["orange"], "P", "--"),
    "no_posterior_ppo": ("PPR-AC w/o PE", "Variant", OI["purple"], "X", "--"),
    "six_arrival": ("PSL", "Planner", OI["blue"], "s", "-."),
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
FAMILY_STYLE = {  # legend entries by family
    "Proposed": ("PPR-AC (ours)", OI["vermilion"], "o"),
    "Variant": ("PPR-AC variants", OI["orange"], "P"),
    "Planner": ("Lookahead planners", OI["blue"], "s"),
    "Rule": ("Dispatching rules", OI["gray"], "^"),
    "DRL": ("DRL schedulers", OI["green"], "v"),
}


def ranking() -> pd.DataFrame:
    return pd.read_csv(RES / "ranking.csv")


def eta(panel: str) -> pd.Series:
    r = ranking()
    return r[r.tier == panel].set_index("method").mean_eta * 100


def case_means() -> pd.DataFrame:
    c = pd.read_csv(RES / "case_means.csv")
    ix = pd.read_csv(INDEX)[["case", "tier", "cell", "orders", "rho", "due"]]
    return c.merge(ix, on=["case", "tier"], how="left")
