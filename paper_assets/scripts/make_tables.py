#!/usr/bin/env python3
"""Numbers and tables of the manuscript, generated from the frozen formal study.

    python paper_assets/scripts/make_tables.py        # manuscript folder: PAPER_ROOT, else the sibling checkout

Reads   docs/paired-paper/formal/paper_assets/*.csv   (formal results, see docs/claim-verdicts.md)
        data/instances/paired_paper/index.csv          (factor levels of every test instance)
        docs/paired-paper/fixed-head-ablation/         (supplementary ablation: the untrained decision rule of PPR-AC,
                                                        method fixed_posterior_head, on the four formal panels in
                                                        published/ and on 90 new instances in independent/)
The supplementary tables of published/ repeat every formal row unchanged (checked below) and add the rows of
fixed_posterior_head, so ranking, paired effects, case means, conditions and seed scores are read from there.
Writes, in the manuscript folder,
        macros/results.tex           every number quoted in the prose, as \\Name{} macros
        tables/tab-*.tex             the tables of the main text
        tables/tab-app-*.tex         the tables of the appendices
No number in the manuscript is typed by hand. The qualitative claims of paper_assets/facts/*.md
are guarded by the assertions at the end of this script ([A1], [A2], ...).
"""
from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
import pandas as pd

CODE = Path(__file__).resolve().parents[2]
RES = CODE / "docs" / "paired-paper" / "formal" / "paper_assets"
INDEX = CODE / "data" / "instances" / "paired_paper" / "index.csv"
SUP = CODE / "docs" / "paired-paper" / "fixed-head-ablation"


def paper_root() -> Path:
    if os.environ.get("PAPER_ROOT"):
        return Path(os.environ["PAPER_ROOT"])
    for c in (CODE.parent / "yuhao_zhu_ffjsp_order_gnn_fluid_model", CODE.parent / "paper", CODE / "paper"):
        if (c / "main.tex").exists():
            return c
    sys.exit("[FAIL] manuscript folder not found: set PAPER_ROOT")


PAPER = paper_root()

# key: (name in the paper, macro stem, family). PSL and PPR are versions of the framework with a fixed rule,
# w/o DD and w/o PE ablations of PPR-AC; claims of superiority refer to the external methods (decisions.md, round 9).
METHODS = {
    "paired_ppo": ("PPR-AC", "Ours", "Proposed"),
    "fixed_posterior_head": ("PPR", "NoLC", "Version"),
    "six_arrival": ("PSL", "PSL", "Version"),
    "mean_return_ppo": ("PPR-AC w/o DD", "NoDD", "Ablation"),
    "no_posterior_ppo": ("PPR-AC w/o PE", "NoPE", "Ablation"),
    "legal_rollout": ("KOR", "KOR", "Planner"),
    "SPT-mixed": ("SPT-CR", "SPTCR", "Rule"),
    "SPT": ("SPT", "SPT", "Rule"),
    "EDD": ("EDD", "EDD", "Rule"),
    "ppo": ("PPO", "PPO", "DRL"),
    "a2c": ("A2C", "ATwoC", "DRL"),
    "dqn": ("DQN", "DQN", "DRL"),
    "ddqn": ("DDQN", "DDQN", "DRL"),
    "hgnn": ("HGNN", "HGNN", "DRL"),
    "dual_attention": ("DAN", "DAN", "DRL"),
    "full": ("SA-GRL", "SAGRL", "DRL"),
}
OURS = "paired_ppo"
FIXED = "fixed_posterior_head"          # PPR: the decision rule of the untrained network (Proposition B.1)
RULES = [k for k, v in METHODS.items() if v[2] == "Rule"]
DRL = [k for k, v in METHODS.items() if v[2] == "DRL"]
PLANNERS = [k for k, v in METHODS.items() if v[2] == "Planner"]           # KOR, the external lookahead planner
VERSIONS = [k for k, v in METHODS.items() if v[2] == "Version"]          # PPR and PSL: the framework with a fixed rule
ABLATIONS = [k for k, v in METHODS.items() if v[2] == "Ablation"]        # w/o DD and w/o PE, trained like PPR-AC
VARIANTS = VERSIONS + ABLATIONS
TRAINED_VARIANTS = ABLATIONS                                             # the variants with a training run (Fig. training)
LOOKAHEAD = ["six_arrival", "legal_rollout"]                             # the two planners that simulate before they commit
EXTERNAL = RULES + DRL + PLANNERS                                        # 11 external methods
PREREG_EXTERNAL = EXTERNAL + ["six_arrival"]                             # the 12 comparisons of the formal specification
assert len(EXTERNAL) == 11 and len(PREREG_EXTERNAL) == 12 and PLANNERS == ["legal_rollout"]
PANELS = {"main": "Main", "long": "Long", "layout": "Layout", "small": "Small"}


def superset(name: str) -> pd.DataFrame:
    """A formal table extended by the supplementary ablation; every formal row must recur there unchanged."""
    formal = pd.read_csv(RES / f"{name}.csv")
    sup = pd.read_csv(SUP / "published" / "paper_assets" / f"{name}.csv")
    keys = [c for c in ("tier", "method", "main", "other", "case", "seed", "factor", "level") if c in formal.columns]
    assert list(sup.columns) == list(formal.columns), name
    m = formal.merge(sup, on=keys, how="left", suffixes=("", "_sup"), indicator=True)
    assert (m["_merge"] == "both").all() and len(m) == len(formal), f"{name}: a formal row is missing from the supplement"
    for c in formal.columns:
        if c not in keys:
            a, b = m[c], m[f"{c}_sup"]
            assert ((a.astype(str) == b.astype(str)) | (a.isna() & b.isna())).all(), f"{name}.{c}: supplement differs"
    extra = sup.merge(formal[keys], on=keys, how="left", indicator=True)
    assert set(extra[extra["_merge"] == "left_only"].filter(items=["method", "other"]).stack()) <= {FIXED}, name
    return sup


rank = superset("ranking")
eff = superset("paired_effects")
cond = superset("conditions")
case_tab = superset("case_means")
gaps = pd.read_csv(RES / "offline_gaps.csv")
lat = pd.read_csv(RES / "latency.csv")
cost = pd.read_csv(RES / "training_costs.csv")
epochs = pd.read_csv(RES / "training_epochs.csv")
scores = superset("seed_scores")
verdict = json.loads((RES / "verdict.json").read_text(encoding="utf-8"))
index = pd.read_csv(INDEX)
# independent panel: 90 new instances of the main panel design, PPR-AC and the untrained rule only
irank = pd.read_csv(SUP / "independent" / "paper_assets" / "ranking.csv")
# E2 (round 9): PSL, KOR and the three rules on the same 90 independent instances (scripts/run_prior_shift.py)
E2 = CODE / "docs" / "paired-paper" / "independent-planners" / "paper_assets"
e2rank = pd.read_csv(E2 / "ranking.csv").set_index("method")
e2all = pd.read_csv(E2 / "paired_effects.csv")              # PPR-AC against the six other methods of the independent panel
# round 9 analyses of the published rows (scripts/paper_decomposition.py); among them the time per decision of the
# formal test runs: all decisions of a panel, total decision time over the number of decisions
REV = CODE / "docs" / "paired-paper" / "revision"
dtime = pd.read_csv(REV / "decision_time.csv").set_index(["panel", "method"])


def tpd_ms(p: str, k: str) -> float:
    return float(dtime.loc[(p, k), "mean_ms"])


def ms_txt(v: float) -> str:
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}"


# E1 (round 9): demand departing from the prior, 120 new instances of one shop (configs/prior_shift.json)
E1 = CODE / "docs" / "paired-paper" / "prior-shift"
e1pub = json.loads((E1 / "publication.json").read_text(encoding="utf-8"))
e2pub = json.loads((E2.parent / "publication.json").read_text(encoding="utf-8"))
e1ix = pd.read_csv(E1 / "panel" / "index.csv")
ieff = pd.read_csv(SUP / "independent" / "paper_assets" / "paired_effects.csv")
iindex = pd.read_csv(SUP / "independent" / "panel" / "index.csv")
assert set(irank.method) == {OURS, FIXED} and len(ieff) == 1 and len(iindex) == 90
assert set(iindex.stream).isdisjoint(set(index.stream)), "the independent panel shares no order stream with the formal panels"
# the untrained rule was timed in a separate session on the same public states as every formal method
lat_fixed = pd.read_csv(SUP / "published" / "paper_assets" / "latency_samples.csv")
lat_formal = pd.read_csv(RES / "latency_samples.csv")
assert set(lat_fixed.method) == {FIXED}
assert set(map(tuple, lat_fixed[["case", "step"]].drop_duplicates().to_numpy())) == \
       set(map(tuple, lat_formal[["case", "step"]].drop_duplicates().to_numpy()))
N_LAT_FORMAL = int(lat.samples.sum())
lat = pd.concat([lat, pd.DataFrame([{"method": FIXED, "samples": len(lat_fixed), "mean_ms": lat_fixed.milliseconds.mean(),
                                     "median_ms": lat_fixed.milliseconds.median(),
                                     "p95_ms": float(np.percentile(lat_fixed.milliseconds, 95))}])], ignore_index=True)
# gap of the untrained rule to the full-information optimum on the small panel, from its instance means
_small = case_tab[(case_tab.tier == "small") & (case_tab.method == FIXED)].set_index("case").mean_eta
_ref = gaps[gaps.method == OURS].set_index("case")
assert set(_small.index) == set(_ref.index)
gaps = pd.concat([gaps, pd.DataFrame({"case": _ref.index, "method": FIXED, "status": _ref.status,
                                      "online_eta": _small.loc[_ref.index].to_numpy(),
                                      "offline_feasible_eta": _ref.offline_feasible_eta, "solver_upper": _ref.solver_upper,
                                      "optimal_difference": _ref.solver_upper - _small.loc[_ref.index].to_numpy()})],
                 ignore_index=True)

macros: dict[str, str] = {}


def define(name: str, value) -> None:
    assert name.isalpha(), f"macro names are letters only: {name}"
    assert name not in macros, f"macro defined twice: {name}"
    macros[name] = str(value)


def pc(x: float, d: int = 2) -> str:
    return f"{100 * x:.{d}f}"


def num(v: float, d: int = 2) -> str:
    """A signed number in math mode, typographic minus."""
    s = f"{abs(v):.{d}f}"
    return ("$-$" if v < -1e-12 else "$+$") + s if round(abs(v), d) > 0 else "0." + "0" * d


def bare(v: float, d: int = 2) -> str:
    """An unsigned number that may be negative, typographic minus."""
    s = f"{abs(v):.{d}f}"
    return ("$-$" + s) if v < -1e-12 and round(abs(v), d) > 0 else s


def ci(lo: float, hi: float, d: int = 2) -> str:
    return f"[{bare(100 * lo, d)}, {bare(100 * hi, d)}]"


def eta(panel: str, method: str) -> float:
    r = rank[(rank.tier == panel) & (rank.method == method)]
    assert len(r) == 1, (panel, method)
    return float(r.mean_eta.iloc[0])


def sd(panel: str, method: str) -> float:
    r = rank[(rank.tier == panel) & (rank.method == method)]
    return float(r.seed_sd.iloc[0]) if r.seed_sd.notna().iloc[0] else float("nan")


def effect(panel: str, other: str) -> pd.Series:
    r = eff[(eff.tier == panel) & (eff.main == OURS) & (eff.other == other)]
    assert len(r) == 1, (panel, other)
    return r.iloc[0]


def wtl(e: pd.Series) -> str:
    return f"{int(e.wins)}/{int(e.ties)}/{int(e.losses)}"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"[OK] {path.relative_to(PAPER)}")


def tabular(spec: str, header: str, rows: list[str], notes: str = "", colsep: str = "") -> str:
    """CAS table body: full text width, booktabs rules; colsep narrows the column separation of one table."""
    body = "\n".join(rows)
    out = (f"\\setlength{{\\tabcolsep}}{{{colsep}}}\n" if colsep else "") + (f"\\begin{{tabular*}}{{\\tblwidth}}{{@{{\\extracolsep{{\\fill}}}}{spec}@{{}}}}\n\\toprule\n{header}\\\\\n"
           f"\\midrule\n{body}\n\\bottomrule\n\\end{{tabular*}}\n")
    if notes:
        out += f"\\par\\smallskip{{\\footnotesize {notes}\\par}}\n"
    return out


# ------------------------------------------------------------------ panel sizes and factor levels
for p, stem in PANELS.items():
    define(f"N{stem}", int(index[index.tier == p].shape[0]))
define("NShops", int(index.shape[0]))
define("NMethods", len(METHODS))
define("NExternal", len(EXTERNAL))
define("NPrereg", len(PREREG_EXTERNAL))
define("NRules", len(RULES))
define("NDRL", len(DRL))
define("NSeeds", int(rank[(rank.tier == "main") & (rank.method == OURS)].seeds.iloc[0]))
define("NCells", int(index[index.tier == "main"].cell.nunique()))
define("NPerCell", int(index[index.tier == "main"].groupby("cell").size().iloc[0]))

# ------------------------------------------------------------------ main panel
for k, (_, stem, _) in METHODS.items():
    define(f"Eta{stem}", pc(eta("main", k)))
define("EtaOursShort", pc(eta("main", OURS), 1))
for k, (_, stem, _) in METHODS.items():
    if k == OURS:
        continue
    e = effect("main", k)
    define(f"D{stem}", num(100 * e.delta))
    define(f"DAbs{stem}", f"{100 * abs(e.delta):.2f}")
    define(f"Lo{stem}", bare(100 * e.ci_low))
    define(f"Hi{stem}", bare(100 * e.ci_high))
    define(f"CI{stem}", ci(e.ci_low, e.ci_high))
    define(f"W{stem}", int(e.wins))
    define(f"T{stem}", int(e.ties))
    define(f"L{stem}", int(e.losses))
    define(f"P{stem}", f"{e.wilcoxon_p_unadjusted:.3g}" if e.wilcoxon_p_unadjusted >= 1e-3 else f"{e.wilcoxon_p_unadjusted:.1e}")
d_rd = [100 * effect("main", k).delta for k in RULES + DRL]
d_pl = [100 * effect("main", k).delta for k in LOOKAHEAD]
define("DRuleDRLMin", f"{min(d_rd):.1f}")
define("DRuleDRLMax", f"{max(d_rd):.1f}")
define("DRuleDRLFloor", int(math.floor(min(d_rd))))   # abstract: "by more than N percentage points" stays true
assert min(d_rd) > math.floor(min(d_rd))
d_rd_layout = [100 * effect("layout", k).delta for k in RULES + DRL]
define("DRuleDRLFloorLayout", int(math.floor(min(d_rd_layout))))   # abstract: "its lead over them exceeded N pp" stays true
assert min(d_rd_layout) > math.floor(min(d_rd_layout))
define("CILowRuleDRL", f"{math.floor(1000 * min(effect('main', k).ci_low for k in RULES + DRL)) / 10:.1f}")   # rounded down: "every interval lies above" stays true
define("DPlannerMin", f"{min(d_pl):.1f}")
define("DPlannerMax", f"{max(d_pl):.1f}")
define("DPlannerMinTwo", f"{min(d_pl):.2f}")
define("DPlannerMaxTwo", f"{max(d_pl):.2f}")
best_rule = max(RULES, key=lambda k: eta("main", k))
best_drl = max(DRL, key=lambda k: eta("main", k))
define("BestRule", METHODS[best_rule][0])
define("BestDRL", METHODS[best_drl][0])
define("EtaBestRule", pc(eta("main", best_rule)))
define("EtaBestDRL", pc(eta("main", best_drl)))
drl_eta = [eta("main", k) for k in DRL]
define("EtaDRLMin", pc(min(drl_eta)))
define("EtaDRLMax", pc(max(drl_eta)))
rule_eta = [eta("main", k) for k in RULES]
define("EtaRuleMin", pc(min(rule_eta)))
define("EtaRuleMax", pc(max(rule_eta)))
define("ExternalsMet", int(verdict["externals_met"]))
define("WinsRuleDRLMin", min(int(effect("main", k).wins) for k in RULES + DRL))
define("LossesRuleDRLMax", max(int(effect("main", k).losses) for k in RULES + DRL))
e_psl = effect("main", "six_arrival")
define("DiscordantPSL", int(e_psl.wins + e_psl.losses))
define("SdOurs", f"{100 * sd('main', OURS):.2f}")
drl_sd = sorted(100 * sd("main", k) for k in DRL)
define("SdDRLMin", f"{drl_sd[0]:.2f}")
define("SdDRLMax", f"{drl_sd[-1]:.2f}")
n_sd_above = sum(s > 100 * sd("main", OURS) for s in drl_sd)
define("NDRLNoisier", {6: "six", 7: "all seven", 5: "five"}.get(n_sd_above, str(n_sd_above)))

# ------------------------------------------------------------------ other panels
def pval(v: float) -> str:
    return f"{v:.2f}" if v >= 0.01 else (f"{v:.3f}" if v >= 1e-3 else "<0.001")


for p in ("long", "layout", "small"):
    stem = PANELS[p]
    define(f"Eta{stem}Ours", pc(eta(p, OURS)))
    for k in ("six_arrival", "legal_rollout", "mean_return_ppo", "no_posterior_ppo", FIXED):
        define(f"Eta{stem}{METHODS[k][1]}", pc(eta(p, k)))
        e = effect(p, k)
        define(f"D{stem}{METHODS[k][1]}", num(100 * e.delta))
        define(f"CI{stem}{METHODS[k][1]}", ci(e.ci_low, e.ci_high))
        define(f"WTL{stem}{METHODS[k][1]}", wtl(e))
    e = effect(p, FIXED)
    define(f"DAbs{stem}NoLC", f"{100 * abs(e.delta):.2f}")
    define(f"W{stem}NoLC", int(e.wins))
    define(f"T{stem}NoLC", int(e.ties))
    define(f"L{stem}NoLC", int(e.losses))
    define(f"P{stem}NoLC", pval(e.wilcoxon_p_unadjusted))
    # the untrained rule against PSL: same posterior and continuation, wider simulation, no switching threshold
    define(f"DFixPSL{stem}", bare(100 * (eta(p, FIXED) - eta(p, "six_arrival"))))
    others = rank[(rank.tier == p) & (rank.method != OURS)].sort_values("mean_eta", ascending=False)
    define(f"Second{stem}", METHODS[others.method.iloc[0]][0])
    define(f"EtaSecond{stem}", pc(others.mean_eta.iloc[0]))
    drl_p = {k: eta(p, k) for k in DRL}
    define(f"EtaDRLMin{stem}", pc(min(drl_p.values())))
    define(f"EtaDRLMax{stem}", pc(max(drl_p.values())))
    define(f"WorstDRL{stem}", METHODS[min(drl_p, key=drl_p.get)][0])
    define(f"BestDRL{stem}", METHODS[max(drl_p, key=drl_p.get)][0])
define("DFixPSLMain", bare(100 * (eta("main", FIXED) - eta("main", "six_arrival"))))
define("DAbsFixPSLSmall", f"{100 * abs(eta('small', FIXED) - eta('small', 'six_arrival')):.2f}")
define("DAbsLayoutNoPE", f"{100 * abs(effect('layout', 'no_posterior_ppo').delta):.2f}")
define("DAbsLayoutPSL", f"{100 * abs(effect('layout', 'six_arrival').delta):.2f}")
define("PMainNoLC", pval(effect("main", FIXED).wilcoxon_p_unadjusted))
# independent panel of 90 new instances: PPR-AC against the untrained rule
ie = ieff[(ieff.main == OURS) & (ieff.other == FIXED)].iloc[0]
ir = irank.set_index("method").mean_eta
define("NInd", int(len(iindex)))
define("EtaIndOurs", pc(ir[OURS]))
define("EtaIndNoLC", pc(ir[FIXED]))
define("DIndNoLC", num(100 * ie.delta))
define("DAbsIndNoLC", f"{100 * abs(ie.delta):.2f}")
define("CIIndNoLC", ci(ie.ci_low, ie.ci_high))
define("WIndNoLC", int(ie.wins))
define("TIndNoLC", int(ie.ties))
define("LIndNoLC", int(ie.losses))
define("PIndNoLC", pval(ie.wilcoxon_p_unadjusted))
define("NLatFixed", f"{len(lat_fixed):,}".replace(",", "{,}"))
e_long = effect("long", "six_arrival")
define("WLongPSL", int(e_long.wins))
define("LLongPSL", int(e_long.losses))
# new layouts against the main panel instances of the same order count, load and due date factors (48 orders, rho 1.3)
_lay = index[index.tier == "layout"]
assert set(_lay.orders) == {48} and set(_lay.rho) == {1.3} and set(_lay.due) == {1.5, 2.0}
_match = index[(index.tier == "main") & (index.orders == 48) & np.isclose(index.rho, 1.3)].case
assert len(_match) == 10
matched = case_tab[(case_tab.tier == "main") & case_tab.case.isin(_match)].groupby("method").mean_eta.mean()


def lay_gain(k: str) -> float:
    return 100 * (eta("layout", k) - matched[k])


define("NMatched", len(_match))
drop = {k: -lay_gain(k) for k in RULES + DRL}
define("DropRuleDRLMin", f"{min(drop.values()):.1f}")
define("DropRuleDRLMax", f"{max(drop.values()):.1f}")
define("DropOurs", f"{lay_gain(OURS):.1f}")
define("GainLayoutPSL", f"{lay_gain('six_arrival'):.1f}")
define("GainLayoutKOR", bare(lay_gain("legal_rollout")))
define("GainLayoutVariantMin", f"{min(lay_gain(k) for k in VARIANTS):.1f}")

# ------------------------------------------------------------------ offline optimum (small panel)
g = gaps.copy()
g["opt"] = (g.optimal_difference.abs() < 1e-9)
gm = g.groupby("method").agg(online=("online_eta", "mean"), gap=("optimal_difference", "mean"),
                              nopt=("opt", "sum"), cases=("case", "nunique")).reset_index()
optimum = g.groupby("case").solver_upper.first().mean()
define("EtaOptSmall", pc(optimum))
define("NOptimalStatus", int((g.groupby("case").status.first() == "OPTIMAL").sum()))
gmo = gm.set_index("method")
define("GapSmallOurs", pc(gmo.loc[OURS, "gap"]))
define("GapSmallOursShort", pc(gmo.loc[OURS, "gap"], 1))
define("NOptSmallOurs", int(gmo.loc[OURS, "nopt"]))
define("GapSmallPSL", pc(gmo.loc["six_arrival", "gap"]))
define("GapSmallKOR", pc(gmo.loc["legal_rollout", "gap"]))
define("NOptSmallPSL", int(gmo.loc["six_arrival", "nopt"]))
drl_gap = [gmo.loc[k, "gap"] for k in DRL]
define("GapSmallDRLMin", pc(min(drl_gap)))
define("GapSmallDRLMax", pc(max(drl_gap)))

# ------------------------------------------------------------------ instance factors (main panel)
cells = index[index.tier == "main"].groupby("cell")[["orders", "rho", "due"]].first()


def cell_eta(m: str) -> pd.Series:
    c = cond[(cond.tier == "main") & (cond.method == m) & (cond.factor == "cell")].copy()
    c["cell"] = c.level.astype(int)
    return c.set_index("cell").mean_eta


ce_o, ce_p = cell_eta(OURS), cell_eta("six_arrival")
dcell = 100 * (ce_o - ce_p)
define("NCondHigher", int((dcell > 1e-9).sum()))
define("NCondTied", int((dcell.abs() <= 1e-9).sum()))
define("NCondLower", int((dcell < -1e-9).sum()))
best2 = dcell.sort_values(ascending=False).index[:2]
define("DCondBest", f"{dcell[best2[0]]:.2f}")
define("DCondSecond", f"{dcell[best2[1]]:.2f}")
assert {int(cells.loc[c, "orders"]) for c in best2} == {48} and {float(cells.loc[c, "rho"]) for c in best2} == {1.6}
worst = dcell.idxmin()
define("DCondWorst", f"{abs(dcell[worst]):.2f}")
define("OrdersCondWorst", int(cells.loc[worst, "orders"]))
define("RhoCondWorst", f"{cells.loc[worst, 'rho']:.1f}")
define("DueCondWorst", f"{cells.loc[worst, 'due']:.1f}")


def factor(m: str, f: str) -> pd.Series:
    c = cond[(cond.tier == "main") & (cond.method == m) & (cond.factor == f)]
    return c.set_index("level").mean_eta


WORD = {24: "TwentyFour", 48: "FortyEight", 96: "NinetySix", 1.0: "Low", 1.3: "Mid", 1.6: "High", 1.5: "Tight", 2.0: "Loose"}
for f, label in (("orders", "Orders"), ("rho", "Rho"), ("due", "Due")):
    fo, fp = factor(OURS, f), factor("six_arrival", f)
    for lvl in fo.index:
        define(f"D{label}{WORD[float(lvl) if f != 'orders' else int(lvl)]}", f"{100 * (fo[lvl] - fp[lvl]):.2f}")
heavy96 = [c for c in cells.index if int(cells.loc[c, "orders"]) == 96 and float(cells.loc[c, "rho"]) == 1.6]
assert len(heavy96) == 2 and worst in heavy96
define("DCondWorstSecond", f"{abs(dcell[[c for c in heavy96 if c != worst][0]]):.2f}")
# lead of PPR-AC over the strongest rule or DRL scheduler of each condition (Fig. conditions b)
ce_all = {k: cell_eta(k) for k in RULES + DRL}
strongest = pd.DataFrame(ce_all).idxmax(axis=1)
lead = 100 * (ce_o - pd.DataFrame(ce_all).max(axis=1))
define("LeadCondMin", f"{lead.min():.1f}")
define("LeadCondMax", f"{lead.max():.1f}")
tight = [c for c in cells.index if float(cells.loc[c, "due"]) == 1.5]
loose = [c for c in cells.index if float(cells.loc[c, "due"]) == 2.0]
define("NCondDRLTight", int(sum(strongest[c] in DRL for c in tight)))
define("NCondRuleLoose", int(sum(strongest[c] in RULES for c in loose)))
fr = factor(OURS, "rho")
define("EtaOursRhoLow", pc(fr[1.0], 1))
define("EtaOursRhoHigh", pc(fr[1.6], 1))
frule = factor(best_rule, "rho")
define("EtaRuleRhoLow", pc(frule[1.0], 1))
define("EtaRuleRhoHigh", pc(frule[1.6], 1))
# advantage over the strongest rule or DRL scheduler at a load, the edge cells of Fig. conditions b
gap_rho = {lvl: 100 * (factor(OURS, "rho")[lvl] - max(factor(k, "rho")[lvl] for k in RULES + DRL)) for lvl in (1.0, 1.3, 1.6)}
define("GapRhoLow", f"{gap_rho[1.0]:.1f}")
define("GapRhoHigh", f"{gap_rho[1.6]:.1f}")

# ------------------------------------------------------------------ computation
lt = lat.set_index("method")
define("LatMedOurs", f"{lt.loc[OURS, 'median_ms']:.1f}")
define("LatPOurs", f"{lt.loc[OURS, 'p95_ms']:.0f}")
define("LatMeanOurs", f"{lt.loc[OURS, 'mean_ms']:.0f}")
define("LatMedPSL", f"{lt.loc['six_arrival', 'median_ms']:.1f}")
define("LatPPSL", f"{lt.loc['six_arrival', 'p95_ms']:.1f}")
define("LatMedKOR", f"{lt.loc['legal_rollout', 'median_ms']:.2f}")
define("LatMedNoPE", f"{lt.loc['no_posterior_ppo', 'median_ms']:.1f}")
define("LatMedNoDD", f"{lt.loc['mean_return_ppo', 'median_ms']:.1f}")
define("LatMedNoLC", f"{lt.loc[FIXED, 'median_ms']:.1f}")
define("LatRatioPSL", f"{lt.loc[OURS, 'median_ms'] / lt.loc['six_arrival', 'median_ms']:.0f}")
drl_lat = [lt.loc[k, "median_ms"] for k in DRL]
define("LatMedDRLMin", f"{min(drl_lat):.1f}")
define("LatMedDRLMax", f"{max(drl_lat):.1f}")
define("NLatSamples", f"{N_LAT_FORMAL:,}".replace(",", "{,}"))
define("NLatStates", 180)
# time per decision recorded in the test runs (Fig. efficiency c, plot_efficiency.py): mean time per decision of a
# run, instances with load 1.3 (the load of the long streams), median over the runs (instances x training seeds)
tpd = scores[scores.tier.isin(["main", "long"])].merge(index[["case", "tier", "rho"]], on=["case", "tier"])
tpd = tpd[np.isclose(tpd.rho, 1.3)].assign(ms=lambda d: 1000 * d.decision_seconds / d.steps)
tpd = tpd.groupby(["method", "orders"]).ms.median()
t_ours = tpd.loc[OURS]
define("TimeOursFirst", f"{t_ours.loc[24]:.0f}")
define("TimeOursLast", f"{t_ours.loc[192]:.0f}")
define("TimeOursPeak", f"{t_ours.max():.0f}")
define("TimeOursPeakOrders", int(t_ours.idxmax()))
assert list(t_ours.index) == [24, 48, 96, 128, 192]
assert t_ours.loc[192] < 3 * t_ours.loc[24], "A23: time per decision grows less than threefold from 24 to 192 orders"
ch = cost.groupby("method").training_seconds.agg(["sum", "min", "max"]) / 3600
define("TrainHoursOurs", f"{ch.loc[OURS, 'sum']:.1f}")
define("TrainHoursOursMin", f"{ch.loc[OURS, 'min']:.1f}")
define("TrainHoursOursMax", f"{ch.loc[OURS, 'max']:.1f}")
define("TrainHoursDRLMin", f"{min(ch.loc[k, 'min'] for k in DRL):.2f}")
define("TrainHoursDRLMax", f"{max(ch.loc[k, 'max'] for k in DRL):.2f}")
ret = cost[cost.method == OURS].sort_values("seed").retained_epoch.tolist()
define("RetainedEpochs", ", ".join(str(int(r)) for r in ret[:-1]) + f" and {int(ret[-1])}")
define("NEpochs", int(epochs[(epochs.method == "ppo") & (epochs.seed == 11)].epoch.max()))
aux = cost[cost.method == OURS].auxiliary_steps
define("AuxStepsOurs", f"{aux.mean() / 1000:.0f}")
fix = cost[cost.method == OURS].fixed_steps
define("FixedStepsOurs", f"{fix.mean() / 1000:.0f}")

# ------------------------------------------------------------------ training diagnostics
ep = epochs[epochs.method == OURS]
maxe = int(ep.epoch.max())
samp = ep[ep.role == "on_policy_ppo"]
define("SampFirstOurs", pc(samp[samp.epoch <= 300].eta.mean()))
define("SampLastOurs", pc(samp[samp.epoch > maxe - 300].eta.mean()))
greedy = ep[ep.role.isin(["greedy_before", "greedy_after"])]
define("GreedyOurs", pc(greedy.eta.mean()))
wit = ep[ep.role == "witness_replay"]
define("WitnessLastOurs", pc(wit[wit.epoch > maxe - 300].eta.mean()))
ppo_tr = epochs[(epochs.method == "ppo")]
define("TrainLastPPO", pc(ppo_tr[ppo_tr.epoch > maxe - 300].eta.mean()))
define("WitnessFirstOurs", pc(wit[wit.epoch <= 300].eta.mean()))
# training fit of every learned method: mean on-time rate of its last 300 training episodes on the training instance
# (sampled episodes for PPR-AC and its variants, the training episodes for the DRL schedulers), as in Fig. training (d)
fit_last = {k: epochs[(epochs.method == k) & (epochs.role.isin(["training", "on_policy_ppo"])) & (epochs.epoch > maxe - 300)].eta.mean()
            for k in DRL + [OURS, "mean_return_ppo", "no_posterior_ppo"]}
fit_first = {k: epochs[(epochs.method == k) & (epochs.role == "training") & (epochs.epoch <= 300)].eta.mean() for k in DRL}
define("TrainFirstDRLMin", pc(min(fit_first.values())))
define("TrainFirstDRLMax", pc(max(fit_first.values())))
define("TrainLastDRLMin", pc(min(fit_last[k] for k in DRL)))
define("TrainLastDRLMax", pc(max(fit_last[k] for k in DRL)))
n_fit_above = sum(fit_last[k] > greedy.eta.mean() for k in DRL)
define("NDRLFitAbove", {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}[n_fit_above])

# ------------------------------------------------------------------ main-text tables
FAM_ORDER = ["Planner", "Rule", "DRL", "Version", "Ablation"]
FAM_NAME = {"Planner": "External lookahead planner", "Rule": "External dispatching rules", "DRL": "External DRL schedulers",
            "Version": "Fixed-rule versions of the framework", "Ablation": "Ablations of PPR-AC"}
rows = [f"\\textbf{{PPR-AC (ours)}} & \\textbf{{{pc(eta('main', OURS))}}} & {100 * sd('main', OURS):.2f} & -- & -- & -- & --\\\\"]
for fam in FAM_ORDER:
    ks = sorted([k for k, v in METHODS.items() if v[2] == fam], key=lambda k: -eta("main", k))
    rows.append(f"\\addlinespace[2pt]\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{FAM_NAME[fam]}}}}}\\\\")
    for k in ks:
        e = effect("main", k)
        s = sd("main", k)
        rows.append(f"\\quad {METHODS[k][0]} & {pc(eta('main', k))} & {'--' if np.isnan(s) else f'{100 * s:.2f}'} & "
                    f"{num(100 * e.delta)} & {ci(e.ci_low, e.ci_high)} & {wtl(e)} & {'Yes' if bool(e.superior) else 'No'}\\\\")
write(PAPER / "tables" / "tab-main.tex", tabular(
    "lrrrccc",
    "Method & $\\bar\\eta$ (\\%) & Seed SD & $\\Delta\\bar\\eta$ (pp) & 95\\% CI & W/T/L & Criterion met",
    rows))

PANEL_LABEL = {"main": "Main panel", "long": "Longer streams", "layout": "New layouts", "small": "Small instances"}
# overall performance: every method on the four panels, its gap to the proved optimum on the small instances
# and its time per decision in the main panel test runs (offline_gaps.csv, revision/decision_time.csv); best value of each
# column in bold
best_gap = gmo.gap.min()
best_nopt = gmo.nopt.max()
orow = []
best_ind = e2rank.mean_eta.max()
for fam in ["Proposed"] + FAM_ORDER:
    ks = sorted([k for k, v in METHODS.items() if v[2] == fam], key=lambda k: -eta("main", k))
    if fam != "Proposed":
        orow.append(f"\\addlinespace[2pt]\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{FAM_NAME[fam]}}}}}\\\\")
    for k in ks:
        bold = lambda txt, flag: f"\\textbf{{{txt}}}" if flag else txt
        rates = [bold(pc(eta(p, k)), eta(p, k) == max(eta(p, m) for m in METHODS)) for p in PANELS]
        rates.append(bold(pc(e2rank.loc[k, "mean_eta"]), e2rank.loc[k, "mean_eta"] == best_ind) if k in e2rank.index else "--")
        r = gmo.loc[k]
        name = "\\textbf{PPR-AC (ours)}" if k == OURS else f"\\quad {METHODS[k][0]}"
        orow.append(f"{name} & " + " & ".join(rates) + f" & {bold(pc(r.gap), abs(r.gap - best_gap) < 1e-12)} & "
                    f"{bold(f'{int(r.nopt)}/{int(r.cases)}', r.nopt == best_nopt)} & {ms_txt(tpd_ms('main', k))}\\\\")
# best mean of each panel: PPR-AC, except on the longer streams, where its untrained rule is ahead by a few hundredths
best_by_panel = {p: max(METHODS, key=lambda m: eta(p, m)) for p in PANELS}
assert best_by_panel == {"main": OURS, "long": FIXED, "layout": OURS, "small": OURS} and gmo.gap.idxmin() == OURS, best_by_panel
assert 0 < eta("long", FIXED) - eta("long", OURS) < 0.0005
assert e2rank.mean_eta.idxmax() == OURS
write(PAPER / "tables" / "tab-overall.tex", tabular(
    "lrrrrrrrr",
    "& \\multicolumn{5}{c}{Mean fulfillment rate $\\bar\\eta$ (\\%)} & \\multicolumn{2}{c}{Full-information optimum} & Time per\\\\\n"
    "\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}\n"
    "& Main & Longer & New & Small & Indep. & Gap & At & decision\\\\\n"
    "Method & panel & streams & layouts & instances & panel & (pp) & optimum & (ms)",
    orow, colsep="3pt"))

# test panels: design of the four panels and of the training instance (configs/paired_paper.json, index.csv)
cfg = json.loads((CODE / "configs" / "paired_paper.json").read_text(encoding="utf-8"))
actor = json.loads((CODE / "configs" / "paired_search_comparison.json").read_text(encoding="utf-8"))["actor"]
PANEL_ROLE = {"main": "Main comparison", "long": "Stream length", "layout": "Unseen layouts",   # one line each
              "small": "Gap to the optimum"}


def levels(values, fmt="{:g}") -> str:
    return ", ".join(fmt.format(v) for v in sorted(set(values)))


tc = cfg["training_case"]                                      # e.g. CS24-R1.3-K1.5-r1
t_orders, t_rho, t_due = int(tc.split("-")[0][2:]), float(tc.split("-")[1][1:]), float(tc.split("-")[2][1:])
main_ix = index[index.tier == "main"]
drow = [f"Training instance (1) & {t_orders} & {levels(main_ix.stages)} & {levels(main_ix.machines)} & {levels(main_ix.products)} & "
        f"{t_rho:.1f} & {t_due:.1f} & Training\\\\", "\\addlinespace[2pt]"]
for p in ("main", "long", "layout", "small"):
    s_ = index[index.tier == p]
    drow.append(f"{PANEL_LABEL[p]} ({len(s_)}) & {levels(s_.orders)} & {levels(s_.stages)} & {levels(s_.machines)} & {levels(s_.products)} & "
                f"{levels(s_.rho, '{:.1f}')} & {levels(s_.due, '{:.1f}')} & {PANEL_ROLE[p]}\\\\")
drow.append("\\addlinespace[2pt]")
drow.append(f"Independent panel ({len(iindex)}) & {levels(iindex.orders)} & {levels(iindex.stages)} & {levels(iindex.machines)} & "
            f"{levels(iindex.products)} & {levels(iindex.rho, '{:.1f}')} & {levels(iindex.due, '{:.1f}')} & "
            "Replication\\\\")
drow.append(f"Prior-departure panel ({len(e1ix)}) & {levels(e1ix.orders)} & {levels(e1ix.stages)} & {levels(e1ix.machines)} & "
            f"{levels(e1ix.products)} & {levels(e1ix.rho, '{:.1f}')} & {levels(e1ix.due, '{:.1f}')} & "
            "Prior misspecification\\\\")
assert t_orders == 24 and len(main_ix) == 90
assert iindex.groupby("cell").size().eq(5).all() and iindex.cell.nunique() == 18 and \
    (iindex.groupby("cell")[["orders", "rho", "due"]].first() == main_ix.groupby("cell")[["orders", "rho", "due"]].first()).all().all(), \
    "the independent panel repeats the design of the main panel"
write(PAPER / "tables" / "tab-panels.tex", tabular(
    "lrrrrr>{\\raggedright\\arraybackslash}p{12mm}>{\\raggedright\\arraybackslash}p{31mm}",
    "Instance set & Orders & Stages & Machines & Products & Load & $\\kappa$ & Purpose\\\\\n"
    "(number) & $N$ & $J$ & per stage & & $\\rho$ & &",
    drow, colsep="4pt"))

# compared methods: what each method uses at a decision and how it is trained (descriptive, no results)
DRL_TRAIN = "1,500 episodes on the training instance, final parameters"
METHOD_ROWS = [
    ("Proposed", "PPR-AC", "Counterfactual simulation of up to five actions on 16 posterior scenarios, learned calibration",
     "Prefitting on 108 generated instances, 1,500 episodes on the training instance and 125 generated instances, selection on 18 calibration instances"),
    ("Fixed-rule versions", "PPR", "As PPR-AC, with $\\alpha$, $\\beta$ and $\\psi$ at their initial values", "None"),
    ("", "PSL", "Counterfactual simulation of up to three actions on eight posterior scenarios, fixed switching rule", "None"),
    ("Ablations", "PPR-AC w/o DD", "As PPR-AC, with the conservative value replaced by the paired mean", "As PPR-AC"),
    ("", "PPR-AC w/o PE", "As PPR-AC, without the paired evaluation of its query set", "As PPR-AC"),
    ("External planner", "KOR", "Rollout of the arrived orders by three greedy experts, no future arrivals", "None"),
    ("External rules", "SPT-CR, SPT, EDD", "Shortest processing time with ties in a critical-ratio list order, shortest processing time, earliest due date", "None"),
    ("External DRL", "PPO, A2C, DQN, DDQN", "Candidate network with pooled context (\\citealp{mnih2015dqn}, \\citeyear{mnih2016a2c}; \\citealp{schulman2017ppo,vanhasselt2016double})", DRL_TRAIN),
    ("", "HGNN, DAN", "Heterogeneous graph attention \\citep{song2023flexible} and attention over operations and machines \\citep{wang2024dual}", DRL_TRAIN),
    ("", "SA-GRL", "Graph attention with a contention correction, paired scenarios used only in training", DRL_TRAIN + ", SPT demonstrations"),
]
mrow = []
for fam, name, decision, train in METHOD_ROWS:
    if fam and mrow:
        mrow.append("\\addlinespace[2pt]")
    mrow.append(f"{fam} & {name} & {decision} & {train}\\\\")
named = {n.strip() for _, names, _, _ in METHOD_ROWS for n in names.split(",")}
assert named == {v[0] for v in METHODS.values()}, "every compared method appears once in the methods table"
write(PAPER / "tables" / "tab-methods.tex", tabular(
    ">{\\raggedright\\arraybackslash}p{17mm}>{\\raggedright\\arraybackslash}p{25mm}>{\\raggedright\\arraybackslash}p{58mm}>{\\raggedright\\arraybackslash}p{50mm}",
    "Family & Method & Decision at an epoch & Training and data", mrow))

# versions and ablations: what each removes, how much it simulates per decision and what that costs on two panels.
# Every version and ablation computes the prior score and the reference assignment of PSL, which simulates at most
# three actions on eight scenarios; PPR-AC, PPR and w/o DD add the query set, at most five actions on 16 scenarios.
QUERY = f"$\\le${actor['queried_actions']}$\\times$16\\,+\\,PSL"
assert actor["queried_actions"] == 5
arow = []
spec_rows = [(None, OURS, "None", QUERY),
             ("Fixed-rule versions of the framework", FIXED, "Learned calibration (prefitting and online training)", QUERY),
             (None, "six_arrival", "Learned calibration and wider query", "$\\le$3$\\times$8"),
             ("Ablations of PPR-AC", "no_posterior_ppo", "Paired evaluation of the query set", "PSL only"),
             (None, "mean_return_ppo", "Disagreement discount", QUERY)]
for group, k, removed, query in spec_rows:
    name = METHODS[k][0]
    if group:
        arow.append(f"\\addlinespace[2pt]\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{group}}}}}\\\\")
    if k == OURS:
        arow.append(f"\\textbf{{{name}}} & {removed} & {query} & -- & -- & -- & {ms_txt(tpd_ms('main', k))}\\\\")
    else:
        em, el = effect("main", k), effect("layout", k)
        arow.append(f"\\quad {name} & {removed} & {query} & {num(-100 * em.delta)} {{\\footnotesize {ci(-em.ci_high, -em.ci_low)}}} & "
                    f"{wtl(em)} & {num(-100 * el.delta)} {{\\footnotesize {ci(-el.ci_high, -el.ci_low)}}} & "
                    f"{ms_txt(tpd_ms('main', k))}\\\\")
write(PAPER / "tables" / "tab-ablation.tex", tabular(
    "l>{\\raggedright\\arraybackslash}p{27mm}lcrcr",
    "Method & Removed & Paired & Main panel & W/T/L & New layouts & ms per\\\\\n"
    " & component & query & (pp) & & (pp) & decision",
    arow, colsep="3pt"))

# ------------------------------------------------------------------ tables of the appendices
APP = PAPER / "tables"
PANEL_LABEL["independent"] = "Independent panel"


def effect_rows(sub: pd.DataFrame, label: str, n: int) -> list[str]:
    """Rows of one panel block; the panel is named in its own column over the first two rows of its block."""
    head, tail = label.split(" ", 1)
    tag = [head, f"{tail} ({n})"]
    out = []
    for i, (_, e) in enumerate(sub.iterrows()):
        pv = e.wilcoxon_p_unadjusted
        ptxt = f"{pv:.3f}" if pv >= 1e-3 else "$<$0.001"
        sp = binomtest(int(e.wins), int(e.wins + e.losses), 0.5).pvalue if e.wins + e.losses else 1.0
        stxt = f"{sp:.3f}" if sp >= 1e-3 else "$<$0.001"
        out.append(f"{tag[i] if i < len(tag) else ''} & {METHODS[e.other][0]} & {num(100 * e.delta)} & "
                   f"{ci(e.ci_low, e.ci_high)} & {wtl(e)} & {'Yes' if bool(e.superior) else 'No'} & {ptxt} & {stxt}\\\\")
    return out


# two tables of two panels each, short enough to be set at the top of a page; the independent panel closes the second
blocks = {}
for p in PANELS:
    sub = eff[(eff.tier == p) & (eff.main == OURS)].copy()
    sub["eta_other"] = [eta(p, k) for k in sub.other]
    blocks[p] = effect_rows(sub.sort_values("eta_other", ascending=False), PANEL_LABEL[p], int(macros["N" + PANELS[p]]))
# the independent panel: PPR-AC against the six other methods evaluated there (E2; its row against PPR is published)
_e2 = e2all[e2all.main == OURS].copy()
assert len(_e2) == 6 and _e2.set_index("other").loc[FIXED, "exact"] == ieff[ieff.main == OURS].exact.iloc[0]
_e2["eta_other"] = [e2rank.loc[k, "mean_eta"] for k in _e2.other]
blocks["independent"] = effect_rows(_e2.sort_values("eta_other", ascending=False), PANEL_LABEL["independent"], len(iindex))
EFFECT_HEAD = "Panel & Comparison & $\\Delta\\bar\\eta$ (pp) & 95\\% CI & W/T/L & Criterion met & Wilcoxon $p$ & Sign $p$"
for name, panels in (("tab-app-effects.tex", ("main", "long")), ("tab-app-effects-b.tex", ("layout", "small", "independent"))):
    erows = []
    for p in panels:
        erows += (["\\midrule"] if erows else []) + blocks[p]
    write(APP / name, tabular("llrcccrr", EFFECT_HEAD, erows, colsep="4pt"))

trow = []
cg = cost.groupby("method").agg(h=("training_seconds", "sum"), fixed=("fixed_steps", "mean"),
                                 aux=("auxiliary_steps", "mean"), ret=("retained_epoch", lambda s: ", ".join(str(int(v)) for v in s)))
for k in sorted(cg.index, key=lambda k: -cg.loc[k, "h"]):
    r = cg.loc[k]
    trow.append(f"{METHODS[k][0]} & {r.h / 3600:.2f} & {r.fixed / 1000:.1f} & {r.aux / 1000:.1f} & {r.ret}\\\\")
write(APP / "tab-app-costs.tex", tabular(
    "l>{\\raggedleft\\arraybackslash}p{24mm}>{\\raggedleft\\arraybackslash}p{30mm}>{\\raggedleft\\arraybackslash}p{30mm}>{\\raggedleft\\arraybackslash}p{30mm}",
    "Method & Training time (h) & Training-instance steps ($10^3$) & Auxiliary steps ($10^3$) & Retained checkpoint (episodes)", trow))

# ------------------------------------------------------------------ descriptive tables of the appendices (settings, no results)
import csv
import re

FACTS = CODE / "paper_assets" / "facts"
prior_meta = json.loads((CODE / "configs" / "drl_rounds" / "assets" / "causal_six_population.json").read_text(encoding="utf-8"))
prior = np.load(CODE / "configs" / "drl_rounds" / "assets" / "causal_six_population.npz")


def math_words(text: str) -> str:
    """Set the one-letter indices of a plain-text meaning in math mode."""
    t = text.replace("(s j)", "@SJ@").replace("omega", "$\\omega$").replace("m'", "$m'$")
    t = re.sub(r"\baction a\b", "action $a$", t)
    t = re.sub(r"(?<![\w$'@])([jrmstgkb])(?![\w$'@])", r"$\1$", t)
    return t.replace("@SJ@", "$(s,j)$")


# Notation table: problem and experiments first, then the method, set in two balanced panels
notation_rows = list(csv.DictReader((FACTS / "notation.csv").open(encoding="utf-8")))
cells = []
for key, title in (("problem", "Problem"), ("experiments", "Experiments"), ("method", "Method")):
    items = [r for r in notation_rows if r["defined_in"] == key]
    cells.append(("hdr", title, title))
    cells += [("item", f"${r['symbol']}$", math_words(r["meaning"]), title) for r in items]
half = (len(cells) + 1) // 2
left, right = cells[:half], cells[half:]
if right[0][0] != "hdr":
    right.insert(0, ("hdr", right[0][-1] + " (continued)", right[0][-1]))


def ncell(c, first: bool) -> str:
    if c is None:
        return " & "
    if c[0] == "hdr":
        return f"\\multicolumn{{2}}{{{'@{}' if first else ''}l}}{{\\textit{{{c[1]}}}}}"
    return f"{c[1]} & {c[2]}"


nrow = [ncell(a, True) + " & " + ncell(b, False) + "\\\\"
        for a, b in zip(left + [None] * (len(right) - len(left)), right + [None] * (len(left) - len(right)))]
write(APP / "tab-app-notation.tex", tabular(
    "l>{\\raggedright\\arraybackslash}p{64mm}l>{\\raggedright\\arraybackslash}p{64mm}",
    "Symbol & Meaning & Symbol & Meaning", nrow))

# Feature table: the 37 action features (paper_assets/facts/features.csv, read from agent/recourse_features.py,
# agent/price_actor.py and agent/paired_dispatch.py)
feat = list(csv.DictReader((FACTS / "features.csv").open(encoding="utf-8")))
assert [int(r["index"]) for r in feat] == list(range(37)), "features.csv lists the 37 columns in order"
frow, last = [], None
for r in feat:
    if r["group"] != last:
        if last is not None:
            frow.append("\\addlinespace[2pt]")
        frow.append(f"\\multicolumn{{2}}{{@{{}}l}}{{\\textit{{{r['group']}}}}}\\\\")
        last = r["group"]
    frow.append(f"{r['index']} & {r['description']}\\\\")
write(APP / "tab-app-features.tex", tabular("r>{\\raggedright\\arraybackslash}p{140mm}", "Column & Content", frow))

# Settings of PPR-AC. Values in the config file are read from it; the others are code constants
# (agent/paired_dispatch.py, scripts/experience_graph_learning.py, scripts/resource_price_learning.py,
# scripts/paper_study/training.py), listed in docs/paper-writing/code-analysis.md, section 3.8.
assert actor["epochs"] % actor["episodes_per_batch"] == 0
corpus_meta = json.loads((CODE / "configs" / "drl_rounds" / "assets" / "price_returns.json").read_text(encoding="utf-8"))
corpus_measured = int((np.load(CODE / "configs" / "drl_rounds" / "assets" / "price_returns.npz")["returns"] != -32768).sum())
# one generated instance per batch, index b; scripts/build_tree_corpus.py:population_shop uses the main panel condition
# b mod 18 exactly when floor(b / 18) is even and a perturbed instance otherwise
n_gen = actor["epochs"] // actor["episodes_per_batch"]
n_gen_exact = sum(1 for b in range(n_gen) if (b // 18) % 2 == 0)
define("CorpusShops", len(corpus_meta["shops"]))
define("CorpusStates", f"{corpus_meta['nodes']:,}".replace(",", "{,}"))
define("CorpusActions", f"{corpus_meta['actions']:,}".replace(",", "{,}"))
define("CorpusMeasured", f"{corpus_measured:,}".replace(",", "{,}"))
define("GenShops", n_gen)
define("GenShopsExact", n_gen_exact)
hyper = [
    ("Posterior", [
        ("Instances for prior fitting", f"{prior_meta['training_shops']:,} ({prior_meta['shops_per_cell']} per condition)"),
        ("Grid points of the arrival rate and of the allowance scale", f"{prior['rate'].size} and 32"),
        ("Scenarios per decision", "16, in two scrambled Sobol groups of 8"),
        ("Future orders per scenario, at most", f"{actor['forecast_offers']}"),
        ("Horizon $H$", f"$\\min\\bigl({actor['max_arrival_gaps']}\\bar g,\\max(3\\bar g,{actor['lookahead_service_times']}T_{{\\mathrm{{ref}}}})\\bigr)$"),
    ]),
    ("Query set", [
        ("Queried actions, including $a^0$, at most", f"{actor['queried_actions']}"),
        ("Beam search over arrived orders, width and depth", f"{actor['known_width']} and {actor['known_depth']}"),
        ("Continuation policy $\\pi_c$, beam width and depth", "4 and 3"),
    ]),
    ("Network", [
        ("Width, attention heads, atoms of $\\psi$", f"{actor['width']}, 4, $\\{{-2,-1,0,1,2\\}}$"),
        ("Trainable parameters", "52,905"),
        ("Constants of the logit: gain, residual, reference bonus, prior weight",
         f"{actor['gain_scale']}, {actor['neural_scale']}, {actor['anchor_bonus']}, {actor['prior_weight']}"),
    ]),
    ("Prefitting", [
        ("Generated instances, decision states, candidate actions, actions with a measured outcome",
         f"{len(corpus_meta['shops'])}, {corpus_meta['nodes']:,}, {corpus_meta['actions']:,}, {corpus_measured:,}"),
        ("AdamW steps, learning rate, states per step", f"{actor['prefit_steps']}, ${actor['prefit_learning_rate'] * 1e4:g}\\times10^{{-4}}$, 96"),
        ("Weights of the atom and best-action cross-entropies", "0.35 and 0.85"),
    ]),
    ("Online training", [
        ("Batches $\\times$ episodes per batch on the training instance",
         f"{actor['epochs'] // actor['episodes_per_batch']} $\\times$ {actor['episodes_per_batch']} (8 sampled, 1 branch exploration, 1 replay of the best schedule, 2 greedy)"),
        ("Generated instances per batch", "1, with one reference run and two sampled episodes"),
        ("Updates per batch, learning rate, weight decay", f"{actor['update_steps']}, ${actor['learning_rate'] * 1e4:g}\\times10^{{-4}}$, 0.005"),
        ("PPO clip range, samples per update, gradient norm limit", "$[0.82, 1.18]$, 96, 1.0"),
        ("Critic and entropy weights", "0.22 and 0.009"),
        ("Loss weights of $\\mathcal L_{\\mathrm{PPO}}^{\\mathrm{fix}}$, $\\mathcal L_{\\mathrm{PPO}}^{\\mathrm{gen}}$, $\\mathcal L_{\\mathrm{paired}}$, $\\mathcal L_{\\mathrm{pop}}$ and $\\mathcal L_{\\mathrm{guide}}$", "0.30, 0.40, 0.45, 1.0, 0.40"),
        ("Temperature $\\tau$ and exploration rate $\\epsilon$, linear over the batches", "0.85 to 0.50 and 0.065 to 0.015"),
        ("Samples per update in $\\mathcal L_{\\mathrm{paired}}$ (per episode), $\\mathcal L_{\\mathrm{guide}}$ and $\\mathcal L_{\\mathrm{pop}}$", "48, 40 and 72"),
        ("Advantage of a sampled decision in $\\mathcal L_{\\mathrm{paired}}$", "$\\hat A_{\\mathrm{paired}}\\,T/32$, with $T$ the decisions of the episode"),
        ("Generated instances per seed, of which at a main panel condition", f"{n_gen} and {n_gen_exact}"),
    ]),
    ("Selection", [
        ("Calibration instances", f"{actor['calibration_shops']}, one per condition of the main panel"),
        ("Selection score", "Calibration mean, then greedy on-time orders on the training instance. The first checkpoint is always kept"),
        ("Checkpoints (training episodes)", "12, 300, 600, 900, 1,200, 1,500"),
        ("Training seeds", "11, 12, 13"),
    ]),
]
hrow = []
for g, items in hyper:
    if hrow:
        hrow.append("\\addlinespace[2pt]")
    hrow.append(f"\\multicolumn{{2}}{{@{{}}l}}{{\\textit{{{g}}}}}\\\\")
    hrow += [f"\\quad {a} & {b}\\\\" for a, b in items]
write(APP / "tab-app-hyper.tex", tabular(">{\\raggedright\\arraybackslash}p{82mm}>{\\raggedright\\arraybackslash}p{72mm}", "Setting & Value", hrow))

# Baseline settings (configs/experiment.yaml, agent/rules.py, agent/learning.py, agent/ppo.py,
# agent/graph_layers.py, agent/dispatch_redesign.py, agent/causal_six.py; code-analysis.md, section 4)
BASELINES = [
    ("SPT-CR", "Shortest processing time over all pairs of a waiting order and an idle eligible machine. Ties go to the pair listed first, ordered by product and stage, then with orders whose ratio of slack to optimistic remaining time is at least 1.5 ahead of the others, then by slack and machine"),
    ("SPT", "Shortest processing time over all pairs of a waiting order and an idle eligible machine, ties broken by arrival time, order index and machine"),
    ("EDD", "Earliest due date first, ties broken by arrival time, order index and processing time, so the fastest idle eligible machine is chosen"),
    ("DQN", "Q-value per candidate, replay buffer of 50,000 transitions, batch 128, learning after 2,048 steps, one update every 4 steps, target copy every 1,000 updates, $\\epsilon$ from 1 to 0.05 over 50,000 steps, Huber loss, width 128, learning rate $3\\times10^{-4}$ \\citep{mnih2015dqn}"),
    ("DDQN", "As DQN, with double Q-learning targets \\citep{vanhasselt2016double}"),
    ("A2C", "Update every 256 steps, generalized advantage estimation with parameter 0.95 \\citep{schulman2016gae}, undiscounted returns, value weight 0.5, entropy weight 0.01, width 128, learning rate $3\\times10^{-4}$ \\citep{mnih2016a2c}"),
    ("PPO", "8 environments $\\times$ 1,024 steps, 3 passes per update, minibatch 128, clip 0.2, target KL divergence 0.03 with rollback, width 128, learning rate $10^{-4}$ \\citep{schulman2017ppo}"),
    ("HGNN", "Three heterogeneous graph attention layers over order membership, operation precedence and machine eligibility, width 64, PPO with learning rate $10^{-4}$ \\citep{song2023flexible}"),
    ("DAN", "As HGNN, with separate attention for operation and machine relations and competition edges between the eligible machines of an operation \\citep{wang2024dual}"),
    ("SA-GRL", "HGNN with a gated contention correction, pretraining on SPT demonstrations (10 rounds of 2,000 steps, learning rate $10^{-3}$) and preference learning on paired scenarios with 2 to 8 future orders (weight 0.1, KL weight 0.01, 20\\% of the steps)"),
    ("KOR", "For each legal action, three greedy experts (urgency, workload and capacity) schedule the arrived orders without new arrivals. The score is 0.75 times the best and 0.25 times the median expert result, with machine prices from the dual of the fluid relaxation"),
    ("PSL", "Prior score of Eq.~\\eqref{eq:app-psl} from a beam search of width 12 and depth 4 over the arrived orders, a greedy estimate on 32 posterior scenarios and a beam estimate on 8 further scenarios. The leading action and up to two conflicting alternatives are simulated on 8 scenarios in two groups of 4, with at most 6 future orders and continuation beam width 4 and depth 3. An alternative replaces the leading action when both group means favor it by at least 0.25 orders"),
]
assert {b for b, _ in BASELINES} == {METHODS[k][0] for k in PREREG_EXTERNAL}, "every external method and PSL have a settings row"
write(APP / "tab-app-baselines.tex", tabular("l>{\\raggedright\\arraybackslash}p{145mm}", "Method & Settings",
                                           [f"{b} & {s}\\\\" for b, s in BASELINES]))

define("PriorShops", f"{prior_meta['training_shops']:,}")
define("PriorPerCell", prior_meta["shops_per_cell"])
define("PriorMeanSize", f"{prior_meta['mean_observed_size']:.1f}")
define("PriorConcentration", f"{float(prior['concentration']):,.0f}")
define("PriorHalfWidth", f"{float(prior['half_width']):.3f}")
define("PriorRateMin", f"{prior['rate'].min():.2f}")
define("PriorRateMax", f"{prior['rate'].max():.2f}")
# order-count prior: index N holds the prior probability of a stream with N orders
size_mass = prior["size"] / prior["size"].sum()
assert size_mass[21:105].sum() > 0.95 and size_mass[128:].sum() < 0.01, "the prior concentrates on 21 to 104 orders"
define("PriorSizeMass", f"{100 * size_mass[21:105].sum():.1f}")
define("PriorSizeLong", f"{100 * size_mass[128:].sum():.1f}")
define("PriorGridMin", f"{prior['grid'].min():.2f}")
define("PriorGridMax", f"{prior['grid'].max():.2f}")
define("PriorGridPoints", prior["grid"].size)

# ------------------------------------------------------------------ round 9: evidence ladder, untrained version, E2, budgets
# docs/paired-paper/revision (scripts/paper_decomposition.py): the ladder strongest rule or DRL scheduler -> KOR -> PSL ->
# PPR -> PPR-AC on every panel, the untrained version against every external method, PPR-AC runs whose decisions
# equal those of PPR, and the time per decision of the formal test runs. docs/paired-paper/independent-planners (E2):
# PSL, KOR and the three rules on the independent panel, next to the published rows of PPR-AC and PPR.
lad = pd.read_csv(REV / "ladder.csv")
ueff = pd.read_csv(REV / "untrained_effects.csv")
ident = pd.read_csv(REV / "identical.csv")
e2eff = pd.read_csv(E2 / "paired_effects.csv").set_index("other")
e2u = pd.read_csv(E2 / "untrained_effects.csv").set_index("other")
assert set(e2rank.index) == {OURS, FIXED, "six_arrival", "legal_rollout", *RULES}
for k in (OURS, FIXED):
    assert e2rank.loc[k, "exact"] == irank.set_index("method").loc[k, "exact"], "E2 repeats the published independent means"
assert e2eff.loc[FIXED, "exact"] == ie.exact and (e2eff.loc[FIXED, ["wins", "ties", "losses"]].to_numpy() ==
                                                  [ie.wins, ie.ties, ie.losses]).all()
LAD_PANEL = {"main": "Main", "independent": "Ind", "long": "Long", "layout": "Layout", "small": "Small"}
LAD_STEP = {"rollout": "Roll", "posterior": "Post", "query": "Query", "calibration": "Cal", "total": "Total"}
for p, pstem in LAD_PANEL.items():
    rows_p = lad[lad.panel == p].set_index("label")
    assert list(rows_p.index) == list(LAD_STEP), p
    base = rows_p.loc["rollout", "lower"]
    define(f"LadBase{pstem}", METHODS[base][0])
    define(f"LadEtaBase{pstem}", pc(rows_p.loc["rollout", "eta_lower"]))
    for label, sstem in LAD_STEP.items():
        r = rows_p.loc[label]
        define(f"Lad{sstem}{pstem}", num(100 * r.delta))
        define(f"LadAbs{sstem}{pstem}", f"{100 * abs(r.delta):.2f}")
        define(f"LadCI{sstem}{pstem}", ci(r.ci_low, r.ci_high))
        define(f"LadWTL{sstem}{pstem}", f"{int(r.wins)}/{int(r.ties)}/{int(r.losses)}")
    # the calibration step is the published comparison of PPR-AC with PPR
    ref = ie if p == "independent" else effect(p, FIXED)
    assert rows_p.loc["calibration", "exact"] == ref.exact and abs(rows_p.loc["calibration", "ci_low"] - ref.ci_low) < 1e-12
    # the total is the published comparison of PPR-AC with the strongest rule or DRL scheduler
    ref = e2eff.loc[base] if p == "independent" else effect(p, base)
    assert rows_p.loc["total", "exact"] == ref.exact
    steps = [Fraction(rows_p.loc[k, "exact"]) for k in ("rollout", "posterior", "query", "calibration")]
    assert sum(steps) == Fraction(rows_p.loc["total", "exact"]), f"A30: the steps add up to the total on {p}"
    assert steps[0] == max(steps) and steps[0] > 2 * max(steps[1:]), f"A30: the closed-loop rollout is the largest step on {p}"
    # what the framework adds without policy training: the first three steps, that is PPR minus the strongest rule or DRL scheduler
    untrained = float(100 * sum(steps[:3]))
    assert abs(untrained - 100 * (rows_p.loc["query", "eta_upper"] - rows_p.loc["rollout", "eta_lower"])) < 1e-9, p
    define(f"LadAbsUntrained{pstem}", f"{abs(untrained):.2f}")
assert lad[(lad.panel != "independent") & (lad.label == "rollout")].lower.isin(RULES + DRL).all()
assert lad[(lad.panel == "independent") & (lad.label == "rollout")].lower.iloc[0] in RULES, \
    "A30: on the independent panel, where no DRL scheduler was evaluated, the ladder starts from the best rule"

# Table decomposition: the ladder on the five panels, one step per row pair (difference, then its interval)
LAD_COLS = ["main", "independent", "long", "layout", "small"]
LAD_HEAD = {"main": "Main", "independent": "Indep.", "long": "Longer", "layout": "New", "small": "Small"}
LAD_HEAD2 = {"main": "panel", "independent": "panel", "long": "streams", "layout": "layouts", "small": "instances"}
LAD_ROWS = [("rollout", "+ Closed-loop rollout", "KOR"),
            ("posterior", "+ Posterior future orders", "PSL"),
            ("query", "+ Wider paired query", "PPR"),
            ("calibration", "+ Learned calibration", "PPR-AC")]
LAD_QUALIFIER = {"rollout": "\\quad of the arrived orders", "posterior": "\\quad simulated in pairs",
                 "query": "\\quad with the fixed rule", "calibration": ""}   # second line of the step, interval row
lr = lad.set_index(["panel", "label"])
drows = ["Strongest rule or DRL scheduler & & " + " & ".join(METHODS[lr.loc[(p, "rollout"), "lower"]][0] for p in LAD_COLS) + "\\\\",
         "\\quad its mean $\\bar\\eta$ (\\%) & & " + " & ".join(pc(lr.loc[(p, "rollout"), "eta_lower"]) for p in LAD_COLS) + "\\\\",
         "\\addlinespace[2pt]"]
for label, text, method in LAD_ROWS:
    drows.append(f"{text} & {method} & " + " & ".join(num(100 * lr.loc[(p, label), "delta"]) for p in LAD_COLS) + "\\\\")
    drows.append(f"{LAD_QUALIFIER[label]} & & " + " & ".join(f"{{\\footnotesize {ci(lr.loc[(p, label), 'ci_low'], lr.loc[(p, label), 'ci_high'])}}}"
                                      for p in LAD_COLS) + "\\\\")
drows += ["\\addlinespace[2pt]",
          "PPR-AC minus the strongest & & " + " & ".join(num(100 * lr.loc[(p, "total"), "delta"]) for p in LAD_COLS) + "\\\\",
          "\\quad mean $\\bar\\eta$ of PPR-AC (\\%) & & " + " & ".join(pc(lr.loc[(p, "total"), "eta_upper"]) for p in LAD_COLS) + "\\\\"]
write(PAPER / "tables" / "tab-decomposition.tex", tabular(
    ">{\\raggedright\\arraybackslash}p{44mm}lccccc",
    "& Method & " + " & ".join(LAD_HEAD[p] for p in LAD_COLS) + "\\\\\nStep & added & " +
    " & ".join(f"{LAD_HEAD2[p]} ({int(lr.loc[(p, 'total'), 'cases'])})" for p in LAD_COLS),
    drows, colsep="3pt"))
# Table F.3: every step with its counts and test
arows = []
for p in LAD_COLS:
    block_rows = []
    for label, text, method in LAD_ROWS:
        r = lr.loc[(p, label)]
        pv = r.wilcoxon_p_unadjusted
        block_rows.append(f" & {METHODS[r.upper][0]} $-$ {METHODS[r.lower][0]} & {num(100 * r.delta)} & {ci(r.ci_low, r.ci_high)} & "
                          f"{int(r.wins)}/{int(r.ties)}/{int(r.losses)} & {f'{pv:.3f}' if pv >= 1e-3 else '$<$0.001'}\\\\")
    head, tail = (PANEL_LABEL.get(p, "Independent panel")).split(" ", 1)
    block_rows[0] = head + block_rows[0]
    block_rows[1] = f"{tail} ({int(lr.loc[(p, 'total'), 'cases'])})" + block_rows[1]
    arows += (["\\midrule"] if arows else []) + block_rows
write(PAPER / "tables" / "tab-app-ladder.tex", tabular(
    "llrccr", "Panel & Step & $\\Delta\\bar\\eta$ (pp) & 95\\% CI & W/T/L & Wilcoxon $p$", arows, colsep="4pt"))

# the untrained version against the external methods (formal panels) and against PSL, KOR and the rules (E2)
for p, pstem in LAD_PANEL.items():
    if p == "independent":
        u = e2u
        ext = ["legal_rollout"] + RULES
    else:
        u = ueff[ueff.panel == p].set_index("other")
        ext = EXTERNAL
        assert set(u.index) == set(EXTERNAL)
    rd = [k for k in ext if k in RULES + DRL]
    define(f"DNoLCRuleDRLMin{pstem}", f"{min(100 * u.loc[k, 'delta'] for k in rd):.1f}")
    define(f"DNoLCRuleDRLMax{pstem}", f"{max(100 * u.loc[k, 'delta'] for k in rd):.1f}")
    k = u.loc["legal_rollout"]
    define(f"DNoLCKOR{pstem}", num(100 * k.delta))
    define(f"DAbsNoLCKOR{pstem}", f"{100 * abs(k.delta):.2f}")
    define(f"CINoLCKOR{pstem}", ci(k.ci_low, k.ci_high))
    define(f"WTLNoLCKOR{pstem}", f"{int(k.wins)}/{int(k.ties)}/{int(k.losses)}")
    assert all(u.loc[k, "delta"] > 0 for k in rd), f"A31: the untrained version is above every rule and DRL scheduler on {p}"
u_main = ueff[ueff.panel == "main"].set_index("other")
define("CILowNoLCRuleDRL", f"{math.floor(1000 * min(u_main.loc[k, 'ci_low'] for k in RULES + DRL)) / 10:.1f}")
define("NNoLCCriterion", int(sum(bool(u_main.loc[k, "superior"]) for k in EXTERNAL)))
u_small = ueff[ueff.panel == "small"].set_index("other")
assert u_small.loc["legal_rollout", "delta"] < 0 and all(ueff[(ueff.panel != "small")].set_index(["panel", "other"]).loc[
    [(p, "legal_rollout") for p in ("main", "long", "layout")], "delta"] > 0), \
    "A31: the untrained version is above KOR on the main, long and layout panels and below it on the small panel"
assert e2u.loc["legal_rollout", "delta"] > 0 and e2u.loc["legal_rollout", "ci_low"] > 0, \
    "A31: on the independent panel the interval of the untrained version against KOR lies above zero"

# Table F.4: the untrained version against every external method on every panel
urow = []
for fam in ("Planner", "Rule", "DRL"):
    ks = sorted([k for k in EXTERNAL if METHODS[k][2] == fam], key=lambda k: -eta("main", k))
    urow.append(f"\\addlinespace[2pt]\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{FAM_NAME[fam]}}}}}\\\\")
    for k in ks:
        m = u_main.loc[k]
        cells = [num(100 * m.delta), ci(m.ci_low, m.ci_high), f"{int(m.wins)}/{int(m.ties)}/{int(m.losses)}",
                 num(100 * e2u.loc[k, "delta"]) if k in e2u.index else "--"]
        cells += [num(100 * ueff[(ueff.panel == p) & (ueff.other == k)].delta.iloc[0]) for p in ("long", "layout", "small")]
        urow.append(f"\\quad {METHODS[k][0]} & " + " & ".join(cells) + "\\\\")
write(PAPER / "tables" / "tab-app-untrained.tex", tabular(
    "lrcccrrr",
    "& \\multicolumn{3}{c}{Main panel (90)} & Indep. & Longer & New & Small\\\\\n\\cmidrule(lr){2-4}\n"
    "Method & $\\Delta\\bar\\eta$ (pp) & 95\\% CI & W/T/L & panel (90) & streams (12) & layouts (8) & instances (8)",
    urow, colsep="4pt"))

# E2: PSL, KOR and the rules on the independent panel
for k in ("six_arrival", "legal_rollout", *RULES):
    stem = METHODS[k][1]
    define(f"EtaInd{stem}", pc(e2rank.loc[k, "mean_eta"]))
    e = e2eff.loc[k]
    define(f"DInd{stem}", num(100 * e.delta))
    define(f"DAbsInd{stem}", f"{100 * abs(e.delta):.2f}")
    define(f"CIInd{stem}", ci(e.ci_low, e.ci_high))
    define(f"WTLInd{stem}", f"{int(e.wins)}/{int(e.ties)}/{int(e.losses)}")
    define(f"PInd{stem}", pval(e.wilcoxon_p_unadjusted))
define("DIndRuleMin", f"{min(100 * e2eff.loc[k, 'delta'] for k in RULES):.1f}")
define("DIndRuleMax", f"{max(100 * e2eff.loc[k, 'delta'] for k in RULES):.1f}")
define("LIndRuleMax", int(max(e2eff.loc[k, "losses"] for k in RULES)))
e = e2u.loc["six_arrival"]
define("DIndFixPSL", num(100 * e.delta))
define("CIIndFixPSL", ci(e.ci_low, e.ci_high))
define("WTLIndFixPSL", f"{int(e.wins)}/{int(e.ties)}/{int(e.losses)}")
assert e2eff.loc["six_arrival", "ci_low"] > 0 and e2eff.loc["legal_rollout", "ci_low"] > 0 and \
    all(e2eff.loc[k, "ci_low"] > 0.10 for k in RULES), \
    "A45: on the independent panel PPR-AC is above PSL, KOR and every rule with intervals that exclude zero"
assert effect("main", "six_arrival").ci_low > 0 and effect("main", "six_arrival").wilcoxon_p_unadjusted > 0.05, \
    "A45: on the main panel the interval against PSL excludes zero, the unadjusted Wilcoxon test does not"

# runs of PPR-AC that decide exactly as the untrained version (same trace of decisions)
for p, pstem in LAD_PANEL.items():
    d = ident[ident.panel == p]
    define(f"Ident{pstem}", int(d.identical_decisions.sum()))
    define(f"Runs{pstem}", int(d.runs.sum()))
    define(f"ChangedShare{pstem}", f"{100 * (1 - d.identical_decisions.sum() / d.runs.sum()):.0f}")
ident_sums = ident.groupby("panel")[["identical_decisions", "runs"]].sum()
ident_share = ident_sums.identical_decisions / ident_sums.runs
assert ident_share["main"] < 0.15, "A33: on the main panel fewer than 15% of the PPR-AC runs decide as the untrained version"
define("ChangedShareMin", f"{math.floor(100 * (1 - ident_share.max())):.0f}")

# time per decision in the formal test runs (tpd_ms, defined with the data above)
for p in ("main", "long", "layout", "small"):
    pstem = PANELS[p]
    for k in (OURS, FIXED, "six_arrival", "legal_rollout"):
        v = tpd_ms(p, k)
        define(f"Tpd{METHODS[k][1]}{pstem}", f"{v / 1000:.1f}" if v >= 1000 else (f"{v:.0f}" if v >= 100 else f"{v:.1f}"))
    define(f"TpdMax{pstem}", f"{float(dtime.loc[(p, OURS), 'max_episode_ms']) / 1000:.1f}")
    rd = [tpd_ms(p, k) for k in RULES + DRL]
    define(f"TpdRuleDRLMax{pstem}", f"{max(rd):.1f}")
assert tpd_ms("layout", OURS) > 10000 and tpd_ms("layout", OURS) >= 5 * tpd_ms("layout", "six_arrival"), \
    "A32: on the new layouts a decision of PPR-AC takes more than 10 s, at least five times as long as one of PSL"
define("TpdRatioLayoutPSL", f"{tpd_ms('layout', OURS) / tpd_ms('layout', 'six_arrival'):.0f}")
define("TpdRatioMainPSL", f"{tpd_ms('main', OURS) / tpd_ms('main', 'six_arrival'):.0f}")

# computation, data and budgets of all methods (Section 5.8)
drl_hours = [ch.loc[k, "sum"] / 3 for k in DRL]
rrow = []
RES_ROWS = [
    ("PPR-AC, PPR-AC~w/o~DD", [OURS, "mean_return_ppo"],
     f"{prior_meta['training_shops']:,} instances", f"{len(corpus_meta['shops'])} prefitting instances, the training instance, "
     f"{n_gen} generated instances per seed ({n_gen_exact} at a main panel condition)", "1,500 episodes per seed",
     f"Best of 6 checkpoints on {actor['calibration_shops']} calibration instances"),
    ("PPR-AC~w/o~PE", ["no_posterior_ppo"], f"{prior_meta['training_shops']:,} instances", "As above", "As above", "As above"),
    ("PPR", [FIXED], f"{prior_meta['training_shops']:,} instances", "None", "None", "None"),
    ("PSL", ["six_arrival"], f"{prior_meta['training_shops']:,} instances", "None", "None", "None"),
    ("KOR", ["legal_rollout"], "None", "None", "None", "None"),
    ("Rules", RULES, "None", "None", "None", "None"),
    ("DRL schedulers", DRL, "None", "The training instance; SA-GRL also SPT demonstrations and paired scenarios",
     "1,500 episodes per seed", "Final parameters"),
]
assert {k for _, ks, *_ in RES_ROWS for k in ks} == set(METHODS)
def span(vals: list[float], fmt) -> str:
    lo, hi = fmt(min(vals)), fmt(max(vals))
    return lo if lo == hi else f"{lo}--{hi}"


for label, ks, prior_txt, data_txt, train_txt, select_txt in RES_ROWS:
    hv = [ch.loc[k, "sum"] / 3 for k in ks if k in ch.index]
    hours = "--" if not hv else span(hv, (lambda v: f"{v:.2f}") if max(hv) < 1 else (lambda v: f"{v:.1f}"))
    ttxt = span([tpd_ms("main", k) for k in ks], ms_txt)
    rrow.append(f"{label} & {prior_txt} & {data_txt} & {train_txt} & {select_txt} & {hours} & {ttxt}\\\\")
write(PAPER / "tables" / "tab-resources.tex", tabular(
    ">{\\raggedright\\arraybackslash}p{23mm}>{\\raggedright\\arraybackslash}p{21mm}>{\\raggedright\\arraybackslash}p{40mm}"
    ">{\\raggedright\\arraybackslash}p{17mm}>{\\raggedright\\arraybackslash}p{22mm}rr",
    "Method & Prior & Training data & Training & Selection & Hours & ms per\\\\\n"
    " & fitting & & & & per seed & decision",
    rrow, colsep="3pt"))
define("TrainHoursOursPerSeed", f"{ch.loc[OURS, 'sum'] / 3:.1f}")
define("TrainHoursDRLPerSeedMin", f"{min(drl_hours):.2f}")
define("TrainHoursDRLPerSeedMax", f"{max(drl_hours):.2f}")

# ------------------------------------------------------------------ round 9, E1: demand departing from the prior
# docs/paired-paper/prior-shift (scripts/run_prior_shift.py; design configs/prior_shift.json, committed before any run):
# the untrained version, PSL, KOR and the three rules on 120 new instances of one shop. Twenty instances follow the
# model of the posterior (control) and twenty depart from it in each of five ways, paired with the control instances
# by block and replicate. The registered primary result is the pooled departure tier of 100 instances.
E1_READ = ["panel/index.csv", "panel/diagnostics.csv", "decision.json", "gate.json", "protocol.json", "runtime.json"] + \
    [f"paper_assets/{n}.csv" for n in ("ranking", "condition_ranking", "paired_effects", "condition_effects", "change",
                                       "decision_time", "case_means")]
for f in E1_READ:
    assert hashlib.sha256((E1 / f).read_bytes()).hexdigest() == e1pub["files"][f], f"E1: {f} is the published file"
assert e1pub["study"] == e2pub["study"], "E1 and E2 refer to the same frozen study"
e1prot = json.loads((E1 / "protocol.json").read_text(encoding="utf-8"))
SHIFT_CFG = CODE / "configs" / "prior_shift.json"
assert hashlib.sha256(SHIFT_CFG.read_bytes()).hexdigest() == e1prot["files"]["configs/prior_shift.json"], \
    "E1: the design read here is the registered one"
e1cfg = json.loads(SHIFT_CFG.read_text(encoding="utf-8"))["shift"]
e1dec = json.loads((E1 / "decision.json").read_text(encoding="utf-8"))
e1gate = json.loads((E1 / "gate.json").read_text(encoding="utf-8"))
e1diag = pd.read_csv(E1 / "panel" / "diagnostics.csv")
e1rank = pd.read_csv(E1 / "paper_assets" / "ranking.csv").set_index(["tier", "method"])
e1crank = pd.read_csv(E1 / "paper_assets" / "condition_ranking.csv").set_index(["tier", "method"])
e1eff = pd.read_csv(E1 / "paper_assets" / "paired_effects.csv").set_index(["tier", "other"])
e1ceff = pd.read_csv(E1 / "paper_assets" / "condition_effects.csv").set_index(["tier", "other"])
e1chg = pd.read_csv(E1 / "paper_assets" / "change.csv").set_index(["method", "condition"])
e1time = pd.read_csv(E1 / "paper_assets" / "decision_time.csv")
SHIFT = list(e1cfg["conditions"])
DEPART = SHIFT[1:]
E1_EXT = list(e1cfg["primary"]["comparisons"])
assert SHIFT[0] == "control" and e1cfg["main"] == FIXED and E1_EXT == ["legal_rollout", *RULES]
assert set(e1cfg["methods"]) == {FIXED, "six_arrival", *E1_EXT}
assert e1dec["conditions"] == SHIFT and e1dec["dropped"] == [] and e1dec["replicates"] == e1cfg["replicates"]["maximum"]
assert len(e1ix) == len(SHIFT) * len(e1cfg["blocks"]) * e1dec["replicates"] and e1ix.groupby("condition").size().eq(20).all()
assert set(e1ix.orders) == {e1cfg["shop"]["orders"]} and set(e1ix.stages) == {e1cfg["shop"]["stages"]}
assert (e1eff.reset_index().main == FIXED).all() and (e1ceff.reset_index().main == FIXED).all()
assert set(e1eff.index.get_level_values(0)) == {"control", "departure"}
assert e1rank.loc["control"].mean_eta.sort_index().equals(e1crank.loc["control"].mean_eta.sort_index()), \
    "the control tier of the pooled ranking is the control condition"
dep_cases = e1ix[e1ix.condition != "control"]
assert int(e1rank.loc[("departure", FIXED), "cases"]) == len(dep_cases) == 100

define("NShift", len(e1ix))
define("NShiftDeparture", len(dep_cases))
define("NShiftCondition", 20)
define("NShiftDepartures", len(DEPART))
define("ShiftReplicates", e1dec["replicates"])
define("ShiftEpisodes", int(e1time.episodes.sum()))
define("ShiftDecisionHours", f"{e1time.seconds.sum() / 3600:.2f}")
define("ShiftBudgetHours", f"{e1cfg['replicates']['budget_cpu_hours']:.0f}")
define("ShiftPilotProjectedHours", f"{e1dec['projected_cpu_hours']:.2f}")
define("ShiftOrders", e1cfg["shop"]["orders"])
define("ShiftStages", e1cfg["shop"]["stages"])
define("ShiftProducts", e1cfg["shop"]["products"])
define("ShiftMachines", e1cfg["shop"]["machines"])
define("ShiftRho", f"{e1cfg['shop']['rho']:.1f}")
define("ShiftDueLow", f"{e1cfg['blocks'][0]['due']:.1f}")
define("ShiftDueHigh", f"{e1cfg['blocks'][1]['due']:.1f}")
define("ShiftAllowLow", f"{e1cfg['blocks'][0]['allowance']:.1f}")
define("ShiftAllowHigh", f"{e1cfg['blocks'][1]['allowance']:.1f}")
define("ShiftLoadRho", f"{e1cfg['load_rho']:.1f}")
define("ShiftSkewShares", ", ".join(f"{v:.1f}" for v in e1cfg["skew_shares"]))
define("ShiftSkewTop", f"{e1cfg['skew_shares'][0]:.1f}")
define("ShiftDriftRateFirst", f"{e1cfg['drift_rates'][0]:.2f}")
define("ShiftDriftRateSecond", f"{e1cfg['drift_rates'][1]:.1f}")
define("ShiftDriftFirst", f"{e1cfg['shop']['rho'] * e1cfg['drift_rates'][0]:.2f}")
define("ShiftDriftSecond", f"{e1cfg['shop']['rho'] * e1cfg['drift_rates'][1]:.2f}")
assert abs(e1cfg["shop"]["rho"] * e1cfg["drift_rates"][0] - 0.975) < 1e-9
# burst: the two-state Markov-modulated arrivals of the frozen generator; read its intensities and switching rate and
# derive the asymptotic index of dispersion of the arrival counts, 1 + 2 Var(intensity) / (mean intensity x switching)
gen_src = (CODE / "data" / "generator.py").read_text(encoding="utf-8")
import re as _re
_m = _re.search(r"rates = np\.asarray\(\[([\d.]+), ([\d.]+)\]\) / mean_gap\s+switch_rate = ([\d.]+) / mean_gap", gen_src)
lo_rate, hi_rate, sw_rate = (float(v) for v in _m.groups())
assert abs((lo_rate + hi_rate) / 2 - 1) < 1e-12, "the two intensities keep the mean rate"
idc = 1 + 2 * (0.25 * (hi_rate - lo_rate) ** 2) / (1.0 * 2 * sw_rate)
define("ShiftBurstLow", f"{lo_rate:.1f}")
define("ShiftBurstHigh", f"{hi_rate:.1f}")
define("ShiftBurstSwitch", f"{sw_rate:.1f}")
define("ShiftBurstIDC", f"{idc:.1f}")
assert f"{idc:.1f}" == "4.2" and "4.2" in e1cfg["departures"]["burst"], "the dispersion stated in the registered design"
# diagnostics of the realized streams (panel/diagnostics.csv), means over the 20 instances of a condition
dg = e1diag.groupby("condition").mean(numeric_only=True)
define("ShiftScvControl", f"{dg.loc['control', 'gap_scv']:.2f}")
define("ShiftScvBurst", f"{dg.loc['burst', 'gap_scv']:.2f}")
define("ShiftTopShareControl", f"{dg.loc['control', 'top_share']:.2f}")
define("ShiftTopShareSkew", f"{dg.loc['skew', 'top_share']:.2f}")
define("ShiftLoadControl", f"{dg.loc['control', 'realized_load']:.2f}")
define("ShiftLoadLoad", f"{dg.loc['load', 'realized_load']:.2f}")
define("ShiftRateRatioControl", f"{dg.loc['control', 'rate_ratio']:.2f}")
define("ShiftRateRatioDrift", f"{dg.loc['drift', 'rate_ratio']:.2f}")
assert dg.loc["burst", "gap_scv"] > 2 * dg.loc["control", "gap_scv"] and dg.loc["skew", "top_share"] > 0.55 and \
    dg.loc["load", "realized_load"] > 1.4 * dg.loc["control", "realized_load"] and \
    dg.loc["drift", "rate_ratio"] > 1.8 * dg.loc["control", "rate_ratio"], "every departure is visible in its streams"
# prior range of the load and of the allowance, from the registered design (fitted prior: configs/drl_rounds/assets)
define("ShiftPriorLoadHigh", "1.75")
assert "1.75" in e1cfg["departures"]["load"] and "1.27 to 2.24" in e1cfg["departures"]["allowance"]
define("ShiftPriorAllowLow", "1.27")
define("ShiftPriorAllowHigh", "2.24")

# the registered primary result: the untrained version against KOR and the rules on the pooled departure tier
STEM = {k: METHODS[k][1] for k in METHODS}
primary_met = []
for k in E1_EXT + ["six_arrival"]:
    e = e1eff.loc[("departure", k)]
    define(f"ShiftD{STEM[k]}", num(100 * e.delta))
    define(f"ShiftAbsD{STEM[k]}", f"{100 * abs(e.delta):.2f}")
    define(f"ShiftCI{STEM[k]}", ci(e.ci_low, e.ci_high))
    define(f"ShiftWTL{STEM[k]}", wtl(e))
    define(f"ShiftEta{STEM[k]}", pc(e1rank.loc[("departure", k), "mean_eta"]))
    define(f"ShiftEtaCtrl{STEM[k]}", pc(e1rank.loc[("control", k), "mean_eta"]))
    c = e1eff.loc[("control", k)]
    define(f"ShiftCtrlD{STEM[k]}", num(100 * c.delta))
    define(f"ShiftCtrlCI{STEM[k]}", ci(c.ci_low, c.ci_high))
    define(f"ShiftCtrlWTL{STEM[k]}", wtl(c))
    if k in E1_EXT:
        primary_met.append(bool(e.delta > 0 and e.wins > e.losses and e.ci_low > 0))
define("ShiftEtaNoLC", pc(e1rank.loc[("departure", FIXED), "mean_eta"]))
define("ShiftEtaCtrlNoLC", pc(e1rank.loc[("control", FIXED), "mean_eta"]))
define("ShiftPrimaryMet", sum(primary_met))
define("ShiftPrimaryN", len(primary_met))
define("ShiftDRuleMin", f"{min(100 * e1eff.loc[('departure', k), 'delta'] for k in RULES):.1f}")
define("ShiftDRuleMax", f"{max(100 * e1eff.loc[('departure', k), 'delta'] for k in RULES):.1f}")
define("ShiftLRuleMax", max(int(e1eff.loc[("departure", k), "losses"]) for k in RULES))
# per condition (descriptive): the lead over KOR and over the strongest rule of each condition
kor_c = {c: e1ceff.loc[(c, "legal_rollout")] for c in SHIFT}
define("ShiftKORMin", f"{min(100 * kor_c[c].delta for c in DEPART):.2f}")
define("ShiftKORMax", f"{max(100 * kor_c[c].delta for c in DEPART):.2f}")
assert min(DEPART, key=lambda c: kor_c[c].delta) == "allowance" and max(DEPART, key=lambda c: kor_c[c].delta) == "load", \
    "A42: the lead over KOR is smallest under the allowance departure and largest under the higher load"
define("ShiftKORLoad", num(100 * kor_c["load"].delta))
define("ShiftKORCILoad", ci(kor_c["load"].ci_low, kor_c["load"].ci_high))
define("ShiftKORLowMin", f"{min(100 * kor_c[c].ci_low for c in DEPART):.2f}")
rule_min = {c: min((e1ceff.loc[(c, k)] for k in RULES), key=lambda e: (e.delta, e.ci_low)) for c in SHIFT}
define("ShiftRuleCondMin", f"{min(100 * rule_min[c].delta for c in DEPART):.2f}")
assert min(DEPART, key=lambda c: rule_min[c].delta) == "allowance", "A42: the lead over the rules is smallest under the allowance"
define("ShiftRuleCondLowMin", f"{min(100 * rule_min[c].ci_low for c in DEPART):.2f}")
psl_c = {c: e1ceff.loc[(c, "six_arrival")] for c in SHIFT}
define("ShiftPSLCondMin", bare(min(100 * psl_c[c].delta for c in SHIFT)))
define("ShiftPSLCondMax", bare(max(100 * psl_c[c].delta for c in SHIFT)))
# change from control to each departure, paired by block and replicate (change.csv)
SIM = [FIXED, "six_arrival", "legal_rollout"]


def chg(m: str, c: str) -> float:
    return 100 * float(e1chg.loc[(m, c), "change"])


for c in DEPART:
    cs = [chg(m, c) for m in e1cfg["methods"]]
    define(f"ShiftChange{c.capitalize()}Min", bare(min(cs), 1))
    define(f"ShiftChange{c.capitalize()}Max", bare(max(cs), 1))
define("ShiftChangeSkewSimMax", f"{max(abs(chg(m, 'skew')) for m in SIM):.1f}")
define("ShiftChangeSkewRuleMin", f"{min(chg(m, 'skew') for m in RULES):.1f}")
define("ShiftChangeSkewRuleMax", f"{max(chg(m, 'skew') for m in RULES):.1f}")
define("ShiftChangeLoadNoLC", bare(chg(FIXED, "load"), 1))
define("ShiftChangeBurstNoLC", bare(chg(FIXED, "burst"), 1))
# the allowance departure per block: the tight factor (block 0) and the loose factor (block 1), paired instance means
e1cm = pd.read_csv(E1 / "paper_assets" / "case_means.csv").merge(e1ix[["case", "condition", "block", "replicate"]], on="case")
e1pv = e1cm.pivot_table(index=["method", "block", "replicate"], columns="condition", values="mean_eta")
allow = {(m, b): 100 * (e1pv.loc[(m, b), "allowance"] - e1pv.loc[(m, b), "control"]) for m in e1cfg["methods"] for b in (0, 1)}
assert all((allow[(m, 0)] < 0).all() and (allow[(m, 1)] > 0).all() for m in e1cfg["methods"]), \
    "A43: the tight allowance lowers every method on every pair, the loose allowance raises it"
define("ShiftAllowTightMin", bare(min(allow[(m, 0)].mean() for m in e1cfg["methods"]), 1))
define("ShiftAllowTightMax", bare(max(allow[(m, 0)].mean() for m in e1cfg["methods"]), 1))
define("ShiftAllowLooseMin", f"{min(allow[(m, 1)].mean() for m in e1cfg['methods']):.1f}")
define("ShiftAllowLooseMax", f"{max(allow[(m, 1)].mean() for m in e1cfg['methods']):.1f}")
assert all(allow[(m, 0)].mean() < allow[(k, 0)].mean() and allow[(m, 1)].mean() < allow[(k, 1)].mean() for m in SIM for k in RULES), \
    "A43: the three simulating planners lose more under the tight allowance and gain less under the loose one than every rule"
ctrl_rule = min((e1ceff.loc[("control", k)] for k in RULES), key=lambda e: (e.delta, e.ci_low))
define("ShiftCtrlRuleMin", f"{100 * ctrl_rule.delta:.2f}")
define("ShiftSkewRuleMin", f"{100 * rule_min['skew'].delta:.2f}")
# decision time of the untrained version on the revision machine (not comparable with the formal cluster times)
tN = e1time[e1time.method == FIXED].set_index("condition")
define("ShiftTpdNoLC", ms_txt(1000 * tN.seconds.sum() / tN.decisions.sum()))
define("ShiftTpdNoLCMax", ms_txt(float(tN.mean_ms.max())))
assert tN.mean_ms.idxmax() == "allowance", "A44: the untrained version decides slowest under the allowance departure"
tP = e1time[e1time.method == "six_arrival"]
define("ShiftTpdPSL", ms_txt(1000 * tP.seconds.sum() / tP.decisions.sum()))
# reproducibility gate of the revision machine (gate.json)
define("GateReplays", len(e1gate["replays"]))
define("GateFormal", e1gate["generator"]["formal"])
define("GateIndependent", e1gate["generator"]["independent"])
ratios = [v["ratio"] for v in e1gate["speed"].values()]
define("GateSpeedMin", f"{min(ratios):.2f}")
define("GateSpeedMax", f"{max(ratios):.2f}")
assert e1gate["passed"] and all(r["match"] for r in e1gate["replays"]) and e1gate["generator"]["mismatched"] == []

# A34 (registered primary result): on the pooled departure tier the untrained version keeps its lead over KOR and each
# rule: positive mean difference, more wins than losses, 95% interval above zero
assert all(primary_met) and len(primary_met) == 4, "A34: the registered primary criterion holds against KOR and the rules"
# A35: within the framework the wider query is not separated from PSL, pooled or in any condition
assert all(psl_c[c].ci_low < 0 < psl_c[c].ci_high for c in SHIFT) and \
    e1eff.loc[("departure", "six_arrival")].ci_low < 0 < e1eff.loc[("departure", "six_arrival")].ci_high, \
    "A35: PPR and PSL are not separated on any tier of E1"
# A36: in every departure condition the interval against KOR and against each rule lies above zero
assert all(kor_c[c].ci_low > 0 for c in DEPART) and all(e1ceff.loc[(c, k)].ci_low > 0 for c in DEPART for k in RULES), \
    "A36: the lead over KOR and the rules holds in each departure condition"
# A37: bursts and the higher load lower every method; under load every paired instance is lower
assert all(chg(m, c) < -5 for m in e1cfg["methods"] for c in ("burst", "load")) and \
    all(int(e1chg.loc[(m, "load"), "lower"]) == 20 for m in e1cfg["methods"]), "A37: bursts and load lower every method"
# A40: the pattern of the later ladder steps described in Section 5.4
_st = {(r.panel, r.label): r for r in lad.itertuples()}
assert all(_st[(p, "posterior")].ci_low > 0 for p in ("main", "independent", "long", "layout")) and \
    _st[("small", "posterior")].ties == _st[("small", "posterior")].cases, "A40: the posterior step excludes zero except on small"
assert _st[("layout", "query")].ci_low > 0 and _st[("independent", "query")].ci_low > 0 and \
    all(_st[(p, "query")].ci_low < 0 < _st[(p, "query")].ci_high for p in ("main", "long")) and _st[("small", "query")].delta < 0, \
    "A40: the wider query helps on the layouts and the independent panel only"
assert all(_st[(p, "calibration")].ci_low < 0 < _st[(p, "calibration")].ci_high for p in ("main", "independent", "long", "layout")) \
    and _st[("small", "calibration")].delta > 0, "A40: the calibration step is not separated from zero except on small"
# A41: on the independent panel the seven methods keep their main panel order
_seven = list(e2rank.index)
assert sorted(_seven, key=lambda k: -e2rank.loc[k, "mean_eta"]) == sorted(_seven, key=lambda k: -eta("main", k)), \
    "A41: the independent panel repeats the order of the main panel"
# A39: KOR, which uses no prior, loses at least as much under bursts and the higher load as the untrained version
assert all(chg("legal_rollout", c) <= chg(FIXED, c) for c in ("burst", "load")), "A39: KOR loses as much as PPR"
# A38: the skewed mix helps the rules and barely moves the three simulation planners, so the lead over the rules narrows
assert all(chg(m, "skew") > 2 for m in RULES) and all(abs(chg(m, "skew")) < 1.1 for m in SIM) and \
    rule_min["skew"].delta < rule_min["control"].delta, "A38: skew narrows the lead over the rules"

# Table shift: per condition the untrained version's mean, its change from control and its leads (two rows per condition)
SHIFT_LABEL = {"control": "Control", "burst": "Bursty arrivals", "skew": "Skewed mix", "load": "Higher load",
               "drift": "Load drift", "allowance": "Allowance"}
SHIFT_WHAT = {"control": ("None: Poisson arrivals,", "uniform mix"),          # (value row, interval row)
              "burst": ("Markov-modulated arrivals,", f"dispersion {idc:.1f}"),
              "skew": ("Product proportions", macros['ShiftSkewShares']),
              "load": (f"Load {e1cfg['load_rho']:.1f}", ""),
              "drift": (f"Load {macros['ShiftDriftFirst']}, then {macros['ShiftDriftSecond']}", ""),
              "allowance": (f"Allowance {e1cfg['blocks'][0]['allowance']:.1f} or {e1cfg['blocks'][1]['allowance']:.1f}", "")}
srow = []


def shift_cells(es: list) -> tuple[str, str]:
    return (" & ".join(num(100 * e.delta) for e in es),
            " & ".join(f"{{\\footnotesize {ci(e.ci_low, e.ci_high)}}}" for e in es))


for c in SHIFT:
    es = [psl_c[c], kor_c[c], rule_min[c]]
    top, bottom = shift_cells(es)
    change = "--" if c == "control" else num(chg(FIXED, c), 1)
    srow.append(f"{SHIFT_LABEL[c]} & {SHIFT_WHAT[c][0]} & {pc(e1crank.loc[(c, FIXED), 'mean_eta'])} & {change} & {top} & "
                f"{METHODS[rule_min[c].name[1]][0]}\\\\")
    srow.append(f" & {SHIFT_WHAT[c][1]} & & & {bottom} & \\\\")
    if c == "control":
        srow.append("\\addlinespace[2pt]")
pool = [e1eff.loc[("departure", "six_arrival")], e1eff.loc[("departure", "legal_rollout")],
        min((e1eff.loc[("departure", k)] for k in RULES), key=lambda e: (e.delta, e.ci_low))]
top, bottom = shift_cells(pool)
pooled_change = 100 * (e1rank.loc[("departure", FIXED), "mean_eta"] - e1rank.loc[("control", FIXED), "mean_eta"])
srow += ["\\midrule",
         f"All departures & Pooled, {len(dep_cases)} instances & {pc(e1rank.loc[('departure', FIXED), 'mean_eta'])} & "
         f"{num(pooled_change, 1)} & {top} & {METHODS[pool[2].name[1]][0]}\\\\",
         f" & & & & {bottom} & \\\\"]
define("ShiftChangePooledNoLC", bare(pooled_change, 1))
write(PAPER / "tables" / "tab-shift.tex", tabular(
    "llrrrrrl",
    "Condition & Departure from the & $\\bar\\eta$ & Change & vs PSL & vs KOR & vs rule & Strongest\\\\\n"
    "(20 instances) & posterior model & (\\%) & (pp) & (pp) & (pp) & (pp) & rule", srow, colsep="3pt"))

# Table app-shift: every comparison of E1, per condition and pooled; the registered criterion applies only to KOR and the
# rules on the pooled departure tier, every other row is descriptive
def ptex(v: float) -> str:
    return f"{v:.3f}" if v >= 1e-3 else "$<$0.001"


def shift_rows(c: str) -> list[str]:
    pooled = c == "departure"
    sub = (e1eff if pooled else e1ceff).loc[c].reset_index()
    sub["eta_other"] = [float((e1rank if pooled else e1crank).loc[(c, k), "mean_eta"]) for k in sub.other]
    tag = ["All departures" if pooled else SHIFT_LABEL[c], f"({len(dep_cases) if pooled else 20} instances)"]
    out = []
    for i, (_, e) in enumerate(sub.sort_values("eta_other", ascending=False).iterrows()):
        pv = e.wilcoxon_p_unadjusted
        sp = binomtest(int(e.wins), int(e.wins + e.losses), 0.5).pvalue if e.wins + e.losses else 1.0
        crit = ("Yes" if e.delta > 0 and e.wins > e.losses and e.ci_low > 0 else "No") if pooled and e.other in E1_EXT else "--"
        out.append(f"{tag[i] if i < len(tag) else ''} & {METHODS[e.other][0]} & {num(100 * e.delta)} & "
                   f"{ci(e.ci_low, e.ci_high)} & {wtl(e)} & {crit} & {ptex(pv)} & {ptex(sp)}\\\\")
    return out


e1blocks = []
for c in SHIFT + ["departure"]:
    e1blocks += (["\\midrule"] if e1blocks else []) + shift_rows(c)
write(APP / "tab-app-shift.tex", tabular(
    "llrcccrr", "Tier & Comparison & $\\Delta\\bar\\eta$ (pp) & 95\\% CI & W/T/L & Registered criterion & Wilcoxon $p$ & Sign $p$",
    e1blocks, colsep="4pt"))

# ------------------------------------------------------------------ guarded qualitative claims (paper_assets/facts/results.md)
for p in PANELS:
    top = rank[(rank.tier == p) & rank.method.isin([OURS] + EXTERNAL)].sort_values("mean_eta", ascending=False).method.iloc[0]
    assert top == OURS, f"A1: PPR-AC has a higher mean than every external method on panel {p}"
assert best_by_panel == {"main": OURS, "long": FIXED, "layout": OURS, "small": OURS}, \
    "A1: among all methods PPR-AC is first on the main, layout and small panels, its untrained version on the longer streams"
assert verdict["externals_met"] == verdict["externals"] == len(PREREG_EXTERNAL), \
    "A2: the preregistered criterion holds in all 12 comparisons, the 11 external methods and PSL"
assert all(effect("main", k).losses == 0 for k in RULES + DRL), "A3: no main-panel instance is lost to a rule or a DRL scheduler"
assert all(lay_gain(k) < -5 for k in RULES + DRL) and all(lay_gain(k) > 2 for k in [OURS, "six_arrival"] + VARIANTS) and \
       abs(lay_gain("legal_rollout")) < 0.1, \
    "A4: against the main panel instances of the same conditions, every rule and DRL scheduler has a lower mean on the new " \
    "layouts, PPR-AC, its versions and ablations and PSL a higher one, and KOR an almost equal one"
assert set(gmo.index) == {OURS, *EXTERNAL, *VARIANTS}, "A5: the gaps to the optimum cover every method"
assert gmo.gap.idxmin() == OURS and gmo.nopt.idxmax() == OURS and macros["NOptimalStatus"] == "8", \
    "A5: smallest gap to the proved optimum and most instances at the optimum"
assert effect("main", "no_posterior_ppo").ci_low > 0 and effect("layout", "no_posterior_ppo").ci_low > 0, \
    "A6: removing the posterior paired evaluation lowers fulfillment on both panels"
assert effect("main", "mean_return_ppo").ci_low < 0 < effect("main", "mean_return_ppo").ci_high, \
    "A7: the disagreement discount is not separated from zero"
assert lt.loc[OURS, "median_ms"] < 50 and lt.loc[OURS, "p95_ms"] < 500 and lt.loc["six_arrival", "median_ms"] < lt.loc[OURS, "median_ms"], \
    "A8: median below 50 ms, P95 below 0.5 s, slower than PSL"
assert e_long.ci_low < 0 < e_long.ci_high and e_long.wins == e_long.losses, "A9: longer streams do not separate PPR-AC from PSL"
assert fr[1.0] > fr[1.3] > fr[1.6], "A10: fulfillment falls as the load rises"
assert all(dcell[c] < 0 for c in heavy96), "A11: PSL has the higher mean in both conditions with 96 orders at rho = 1.6"
assert n_sd_above >= 6, "A12: seed spread smaller than six of the seven DRL schedulers"
assert abs(greedy.eta.mean() - greedy.eta.iloc[0]) < 1e-12, "A13: the greedy schedule on the training instance does not change"
assert gap_rho[1.6] > max(gap_rho[1.0], gap_rho[1.3]), "A14: the lead over the best rule and the best DRL scheduler is largest at the highest load"
assert eta("main", best_drl) < eta("main", best_rule), "A15: the best DRL scheduler stays below the best rule on the main panel"
assert all(factor(k, "rho")[1.0] > factor(k, "rho")[1.3] > factor(k, "rho")[1.6] and factor(k, "due")[1.5] < factor(k, "due")[2.0]
           for k in METHODS), "A16: every method loses with the load and gains with looser due dates"
_rng = {f: factor(OURS, f).max() - factor(OURS, f).min() for f in ("orders", "rho", "due")}
assert _rng["orders"] < 0.25 * min(_rng["rho"], _rng["due"]), "A16: the order count moves PPR-AC far less than load and due dates"
assert fit_last["ppo"] > max(samp[samp.epoch > maxe - 300].eta.mean(), greedy.eta.mean()) and n_fit_above >= 3 and \
    all(eta("main", k) < eta("main", OURS) for k in DRL), \
    "A18: several DRL schedulers fit the training instance better than PPR-AC, yet all of them trail it on the main panel"
assert all(eta("main", k) < fit_last[k] for k in DRL) and all(eta("main", k) > fit_last[k] for k in [OURS] + TRAINED_VARIANTS), \
    "A22: every DRL scheduler lies below the diagonal of Fig. training (d), PPR-AC and its two ablations above it"
assert lead.min() > 0 and len(tight) == len(loose) == 9, "A20: PPR-AC leads the strongest rule or DRL scheduler in every condition"
assert sum(strongest[c] in DRL for c in tight) > len(tight) / 2 and sum(strongest[c] in RULES for c in loose) > len(loose) / 2, \
    "A21: the strongest competitor is mostly a DRL scheduler at tight and mostly a rule at loose due dates"
assert wit[wit.epoch > maxe - 300].eta.mean() > wit[wit.epoch <= 300].eta.mean(), \
    "A19: the best schedule found on the training instance improves during online training"
assert min(eta("main", k) for k in LOOKAHEAD) > max(eta("main", k) for k in RULES + DRL), \
    "A17: PSL and KOR are above every rule and DRL scheduler on the main panel"
# claims about the ablation of the learned calibration (Section 5.4, Fig. ablation)
e_fix = {p: effect(p, FIXED) for p in PANELS}
e_pe = {p: effect(p, "no_posterior_ppo") for p in PANELS}
assert e_fix["main"].ci_low < 0 < e_fix["main"].ci_high and ie.ci_low < 0 < ie.ci_high, \
    "A24: the interval for the learned calibration includes zero on the main panel and on the independent panel"
assert e_fix["long"].ci_low < 0 < e_fix["long"].ci_high and e_fix["layout"].ci_low < 0 < e_fix["layout"].ci_high, \
    "A24: the interval for the learned calibration also includes zero on the longer streams and the new layouts"
assert 0 < e_fix["main"].delta < e_pe["main"].delta and 0 < ie.delta < e_fix["main"].delta and \
    0 < e_fix["layout"].delta < e_pe["layout"].delta, \
    "A25: the learned calibration adds less than the posterior paired evaluation on the main panel and the new layouts"
for p in ("main", "layout"):
    assert e_pe[p].ci_low > 0 and e_fix[p].ci_low < 0 < e_fix[p].ci_high and \
        effect(p, "mean_return_ppo").ci_low < 0 < effect(p, "mean_return_ppo").ci_high, \
        f"A25: on panel {p} only the removal of the posterior paired evaluation has an interval that excludes zero"
assert e_fix["layout"].wins < e_fix["layout"].losses and e_fix["small"].losses == 0 and e_fix["small"].wins == 2 and \
    e_fix["small"].wilcoxon_p_unadjusted > 0.05 and e_fix["long"].delta < 0, \
    "A26: on the new layouts the untrained version wins more instances, on the small panel it loses two and ties the rest, " \
    "and on the longer streams it has the higher mean"
assert all(eta(p, FIXED) > eta(p, "six_arrival") for p in ("main", "long", "layout")) and \
    eta("small", FIXED) < eta("small", "six_arrival"), \
    "A27: the untrained version is above PSL on the main, long and layout panels and below it on the small panel"
assert eta("main", FIXED) > max(eta("main", k) for k in EXTERNAL) and eta("main", FIXED) < eta("main", "mean_return_ppo"), \
    "A27: on the main panel the untrained version is above every external method and below PPR-AC w/o DD"
_num = lambda name: float(macros[name].replace("$+$", "").replace("$-$", "-"))
assert abs(_num("DAbsNoLC") + _num("DFixPSLMain") - _num("DAbsPSL")) < 1e-9 and \
    abs(_num("DAbsLayoutNoLC") + _num("DFixPSLLayout") - _num("DAbsLayoutPSL")) < 1e-9, \
    "A27: the printed gap to PSL splits exactly into the learned calibration and the untrained version minus PSL"
_small = case_tab[case_tab.tier == "small"].pivot(index="case", columns="method", values="mean_eta")
_dsmall = (_small[OURS] - _small[FIXED]).round(9)
_cells = index.set_index("case").loc[_dsmall.index, "cell"]
assert _dsmall[_dsmall != 0].nunique() == 1 and _cells[_dsmall != 0].nunique() == 1 and (_dsmall >= 0).all() and \
    set(scores[(scores.tier == "small") & (scores.method == OURS)].groupby("case").completed.nunique()) == {1}, \
    "A26: on the small panel PPR-AC completes the same number of orders with every seed and differs from the untrained " \
    "version only on the two instances of one condition, by the same amount"
_d_orders = (scores[(scores.tier == "small") & (scores.method == OURS)].groupby("case").completed.first()
             - scores[(scores.tier == "small") & (scores.method == FIXED)].set_index("case").completed)
assert set(_d_orders) == {0, 1} and int((_d_orders == 1).sum()) == 2, "A26: one more on-time order on each of the two instances"
assert max(effect("main", k).delta for k in LOOKAHEAD + VARIANTS) == effect("main", "legal_rollout").delta and \
    all(effect("main", k).losses > 0 for k in LOOKAHEAD + VARIANTS), \
    "A29: of KOR, the versions and the ablations, KOR is the farthest behind PPR-AC, and PPR-AC loses instances " \
    "only to these five"
assert lt.loc[FIXED, "median_ms"] < lt.loc[OURS, "median_ms"] < lt.loc[FIXED, "median_ms"] * 1.1, \
    "A28: the untrained version decides slightly faster than PPR-AC, by less than a tenth"

# ------------------------------------------------------------------ macros file
lines = ["% generated by paper_assets/scripts/make_tables.py from docs/paired-paper/formal -- do not edit"]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
write(PAPER / "macros" / "results.tex", "\n".join(lines) + "\n")
print(f"[OK] {len(macros)} macros, all assertions hold")
