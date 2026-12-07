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

import json
import math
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

# key: (name in the paper, macro stem, family)
METHODS = {
    "paired_ppo": ("PPR-AC", "Ours", "Proposed"),
    "mean_return_ppo": ("PPR-AC w/o DD", "NoDD", "Variant"),
    "no_posterior_ppo": ("PPR-AC w/o PE", "NoPE", "Variant"),
    "fixed_posterior_head": ("PPR-AC w/o LC", "NoLC", "Variant"),
    "six_arrival": ("PSL", "PSL", "Planner"),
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
FIXED = "fixed_posterior_head"          # PPR-AC w/o LC: the decision rule of the untrained network (Proposition B.1)
RULES = [k for k, v in METHODS.items() if v[2] == "Rule"]
DRL = [k for k, v in METHODS.items() if v[2] == "DRL"]
PLANNERS = [k for k, v in METHODS.items() if v[2] == "Planner"]
VARIANTS = [k for k, v in METHODS.items() if v[2] == "Variant"]
TRAINED_VARIANTS = [k for k in VARIANTS if k != FIXED]        # the variants with a training run (Fig. training)
EXTERNAL = RULES + DRL + PLANNERS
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
d_pl = [100 * effect("main", k).delta for k in PLANNERS]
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
drop = {k: 100 * (eta("main", k) - eta("layout", k)) for k in RULES + DRL}
define("DropRuleDRLMin", f"{min(drop.values()):.1f}")
define("DropRuleDRLMax", f"{max(drop.values()):.1f}")
define("DropOurs", f"{100 * (eta('layout', OURS) - eta('main', OURS)):.1f}")
define("GainLayoutPSL", f"{100 * (eta('layout', 'six_arrival') - eta('main', 'six_arrival')):.1f}")
define("GainLayoutKOR", f"{100 * (eta('layout', 'legal_rollout') - eta('main', 'legal_rollout')):.1f}")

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
gap_rho = {lvl: 100 * (factor(OURS, "rho")[lvl] - max(factor(k, "rho")[lvl] for k in (best_rule, best_drl))) for lvl in (1.0, 1.3, 1.6)}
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
FAM_ORDER = ["Planner", "Rule", "DRL", "Variant"]
FAM_NAME = {"Planner": "Lookahead planners", "Rule": "Dispatching rules", "DRL": "DRL schedulers",
            "Variant": "Variants of PPR-AC"}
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
# and its median decision time (offline_gaps.csv, latency.csv); best value of each column in bold
best_gap = gmo.gap.min()
best_nopt = gmo.nopt.max()
orow = []
for fam in ["Proposed"] + FAM_ORDER:
    ks = sorted([k for k, v in METHODS.items() if v[2] == fam], key=lambda k: -eta("main", k))
    if fam != "Proposed":
        orow.append(f"\\addlinespace[2pt]\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{FAM_NAME[fam]}}}}}\\\\")
    for k in ks:
        bold = lambda txt, flag: f"\\textbf{{{txt}}}" if flag else txt
        rates = [bold(pc(eta(p, k)), eta(p, k) == max(eta(p, m) for m in METHODS)) for p in PANELS]
        r = gmo.loc[k]
        name = "\\textbf{PPR-AC (ours)}" if k == OURS else f"\\quad {METHODS[k][0]}"
        orow.append(f"{name} & " + " & ".join(rates) + f" & {bold(pc(r.gap), abs(r.gap - best_gap) < 1e-12)} & "
                    f"{bold(f'{int(r.nopt)}/{int(r.cases)}', r.nopt == best_nopt)} & {lt.loc[k, 'median_ms']:.2f}\\\\")
# best mean of each panel: PPR-AC, except on the longer streams, where its untrained rule is ahead by a few hundredths
best_by_panel = {p: max(METHODS, key=lambda m: eta(p, m)) for p in PANELS}
assert best_by_panel == {"main": OURS, "long": FIXED, "layout": OURS, "small": OURS} and gmo.gap.idxmin() == OURS, best_by_panel
assert 0 < eta("long", FIXED) - eta("long", OURS) < 0.0005
write(PAPER / "tables" / "tab-overall.tex", tabular(
    "lrrrrrrr",
    "& \\multicolumn{4}{c}{Mean fulfillment rate $\\bar\\eta$ (\\%)} & \\multicolumn{2}{c}{Full-information optimum} & Median\\\\\n"
    "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\n"
    "& Main & Longer & New & Small & Gap & At & time\\\\\n"
    "Method & panel & streams & layouts & instances & (pp) & optimum & (ms)",
    orow, colsep="4pt"))

# test panels: design of the four panels and of the training instance (configs/paired_paper.json, index.csv)
cfg = json.loads((CODE / "configs" / "paired_paper.json").read_text(encoding="utf-8"))
PANEL_ROLE = {"main": "Comparison, ablation and factor effects", "long": "Order streams longer than in training",
              "layout": "Unseen stages, products and machines", "small": "Gap to the full-information optimum"}


def levels(values, fmt="{:g}") -> str:
    return ", ".join(fmt.format(v) for v in sorted(set(values)))


tc = cfg["training_case"]                                      # e.g. CS24-R1.3-K1.5-r1
t_orders, t_rho, t_due = int(tc.split("-")[0][2:]), float(tc.split("-")[1][1:]), float(tc.split("-")[2][1:])
main_ix = index[index.tier == "main"]
drow = [f"Training instance (1) & {t_orders} & {levels(main_ix.stages)} & {levels(main_ix.machines)} & {levels(main_ix.products)} & "
        f"{t_rho:.1f} & {t_due:.1f} & Training of all learned methods\\\\", "\\addlinespace[2pt]"]
for p in ("main", "long", "layout", "small"):
    s_ = index[index.tier == p]
    drow.append(f"{PANEL_LABEL[p]} ({len(s_)}) & {levels(s_.orders)} & {levels(s_.stages)} & {levels(s_.machines)} & {levels(s_.products)} & "
                f"{levels(s_.rho, '{:.1f}')} & {levels(s_.due, '{:.1f}')} & {PANEL_ROLE[p]}\\\\")
drow.append("\\addlinespace[2pt]")
drow.append(f"Independent panel ({len(iindex)}) & {levels(iindex.orders)} & {levels(iindex.stages)} & {levels(iindex.machines)} & "
            f"{levels(iindex.products)} & {levels(iindex.rho, '{:.1f}')} & {levels(iindex.due, '{:.1f}')} & "
            "Replication of the ablation of the learned calibration\\\\")
assert t_orders == 24 and len(main_ix) == 90
assert iindex.groupby("cell").size().eq(5).all() and iindex.cell.nunique() == 18 and \
    (iindex.groupby("cell")[["orders", "rho", "due"]].first() == main_ix.groupby("cell")[["orders", "rho", "due"]].first()).all().all(), \
    "the independent panel repeats the design of the main panel"
write(PAPER / "tables" / "tab-panels.tex", tabular(
    "lrrrrrr>{\\raggedright\\arraybackslash}p{36mm}",
    "Instance set (number) & Orders $N$ & Stages $J$ & Machines & Products & Load $\\rho$ & $\\kappa$ & Purpose",
    drow, colsep="4pt"))

# compared methods: what each method uses at a decision and how it is trained (descriptive, no results)
DRL_TRAIN = "1,500 episodes on the training instance, final parameters"
METHOD_ROWS = [
    ("Proposed", "PPR-AC", "Paired evaluation of up to five actions on 16 posterior scenarios, learned calibration",
     "Prefitting on 108 generated instances, 1,500 episodes on the training instance and 125 generated instances, selection on 18 calibration instances"),
    ("", "PPR-AC w/o DD", "As PPR-AC, with the conservative value replaced by the paired mean", "As PPR-AC"),
    ("", "PPR-AC w/o PE", "As PPR-AC, without the paired evaluation", "As PPR-AC"),
    ("", "PPR-AC w/o LC", "As PPR-AC, with $\\alpha$, $\\beta$ and $\\psi$ at their initial values", "None"),
    ("Planners", "PSL", "Paired evaluation of up to three actions on eight posterior scenarios, fixed switching rule", "None"),
    ("", "KOR", "Rollout of the arrived orders by three greedy experts, no future arrivals", "None"),
    ("Rules", "SPT-CR, SPT, EDD", "Shortest processing time with ties in a critical-ratio list order, shortest processing time, earliest due date", "None"),
    ("DRL", "PPO, A2C, DQN, DDQN", "Candidate network with pooled context \\citep{schulman2017ppo,mnih2016a2c,mnih2015dqn,vanhasselt2016double}", DRL_TRAIN),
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
    ">{\\raggedright\\arraybackslash}p{14mm}>{\\raggedright\\arraybackslash}p{26mm}>{\\raggedright\\arraybackslash}p{60mm}>{\\raggedright\\arraybackslash}p{50mm}",
    "Family & Method & Decision at an epoch & Training and data", mrow))

arow = []
spec_rows = [(OURS, "None"), ("no_posterior_ppo", "Posterior paired evaluation"),
             (FIXED, "Learned calibration (prefitting and online training)"), ("mean_return_ppo", "Disagreement discount"),
             ("six_arrival", "Learned calibration and wider simulation")]
for k, removed in spec_rows:
    name = METHODS[k][0]
    if k == OURS:
        arow.append(f"\\textbf{{{name}}} & {removed} & -- & -- & -- & {lt.loc[k, 'median_ms']:.1f}\\\\")
    else:
        em, el = effect("main", k), effect("layout", k)
        arow.append(f"{name} & {removed} & {num(-100 * em.delta)} {ci(-em.ci_high, -em.ci_low)} & {wtl(em)} & "
                    f"{num(-100 * el.delta)} {ci(-el.ci_high, -el.ci_low)} & {lt.loc[k, 'median_ms']:.1f}\\\\")
write(PAPER / "tables" / "tab-ablation.tex", tabular(
    "l>{\\raggedright\\arraybackslash}p{30mm}crcr",
    "Variant & Removed component & Main panel (pp) & W/T/L & New layouts (pp) & Median (ms)",
    arow, colsep="4pt"))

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
blocks["independent"] = effect_rows(ieff[ieff.main == OURS], PANEL_LABEL["independent"], len(iindex))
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
actor = json.loads((CODE / "configs" / "paired_search_comparison.json").read_text(encoding="utf-8"))["actor"]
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
    ("PSL", "Prior score of Eq.~\\eqref{eq:app-psl} from a beam search of width 12 and depth 4 over the arrived orders, a greedy estimate on 32 posterior scenarios and a beam estimate on 8 further scenarios. The leading action and up to two conflicting rivals are simulated on 8 scenarios in two groups of 4, with at most 6 future orders and continuation beam width 4 and depth 3. A rival replaces the leading action when both group means favor it by at least 0.25 orders"),
]
assert {b for b, _ in BASELINES} == {METHODS[k][0] for k in EXTERNAL}, "every external baseline has a settings row"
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

# ------------------------------------------------------------------ guarded qualitative claims (paper_assets/facts/results.md)
for p in PANELS:
    top = rank[(rank.tier == p) & rank.method.isin([OURS] + EXTERNAL)].sort_values("mean_eta", ascending=False).method.iloc[0]
    assert top == OURS, f"A1: PPR-AC has a higher mean than every external baseline on panel {p}"
assert best_by_panel == {"main": OURS, "long": FIXED, "layout": OURS, "small": OURS}, \
    "A1: among all methods PPR-AC is first on the main, layout and small panels, its untrained rule on the longer streams"
assert verdict["externals_met"] == verdict["externals"] == len(EXTERNAL), "A2: the preregistered criterion holds against every external baseline"
assert all(effect("main", k).losses == 0 for k in RULES + DRL), "A3: no main-panel instance is lost to a rule or a DRL scheduler"
assert all(eta("layout", k) < eta("main", k) for k in RULES + DRL) and \
       all(eta("layout", k) > eta("main", k) for k in [OURS] + PLANNERS + VARIANTS), \
    "A4: every rule and DRL scheduler has a lower mean on the new layouts, PPR-AC, its variants and both planners a higher one"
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
    "A22: every DRL scheduler lies below the diagonal of Fig. training (d), PPR-AC and its variants above it"
assert lead.min() > 0 and len(tight) == len(loose) == 9, "A20: PPR-AC leads the strongest rule or DRL scheduler in every condition"
assert sum(strongest[c] in DRL for c in tight) > len(tight) / 2 and sum(strongest[c] in RULES for c in loose) > len(loose) / 2, \
    "A21: the strongest competitor is mostly a DRL scheduler at tight and mostly a rule at loose due dates"
assert wit[wit.epoch > maxe - 300].eta.mean() > wit[wit.epoch <= 300].eta.mean(), \
    "A19: the best schedule found on the training instance improves during online training"
assert min(eta("main", k) for k in PLANNERS) > max(eta("main", k) for k in RULES + DRL), \
    "A17: every lookahead planner is above every rule and DRL scheduler on the main panel"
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
    "A26: on the new layouts the untrained rule wins more instances, on the small panel it loses two and ties the rest, " \
    "and on the longer streams it has the higher mean"
assert all(eta(p, FIXED) > eta(p, "six_arrival") for p in ("main", "long", "layout")) and \
    eta("small", FIXED) < eta("small", "six_arrival"), \
    "A27: the untrained rule is above PSL on the main, long and layout panels and below it on the small panel"
assert eta("main", FIXED) > max(eta("main", k) for k in EXTERNAL) and eta("main", FIXED) < eta("main", "mean_return_ppo"), \
    "A27: on the main panel the untrained rule is above every external baseline and below PPR-AC w/o DD"
_num = lambda name: float(macros[name].replace("$+$", "").replace("$-$", "-"))
assert abs(_num("DAbsNoLC") + _num("DFixPSLMain") - _num("DAbsPSL")) < 1e-9 and \
    abs(_num("DAbsLayoutNoLC") + _num("DFixPSLLayout") - _num("DAbsLayoutPSL")) < 1e-9, \
    "A27: the printed gap to PSL splits exactly into the learned calibration and the untrained rule minus PSL"
_small = case_tab[case_tab.tier == "small"].pivot(index="case", columns="method", values="mean_eta")
_dsmall = (_small[OURS] - _small[FIXED]).round(9)
_cells = index.set_index("case").loc[_dsmall.index, "cell"]
assert _dsmall[_dsmall != 0].nunique() == 1 and _cells[_dsmall != 0].nunique() == 1 and (_dsmall >= 0).all() and \
    set(scores[(scores.tier == "small") & (scores.method == OURS)].groupby("case").completed.nunique()) == {1}, \
    "A26: on the small panel PPR-AC completes the same number of orders with every seed and differs from the untrained " \
    "rule only on the two instances of one condition, by the same amount"
_d_orders = (scores[(scores.tier == "small") & (scores.method == OURS)].groupby("case").completed.first()
             - scores[(scores.tier == "small") & (scores.method == FIXED)].set_index("case").completed)
assert set(_d_orders) == {0, 1} and int((_d_orders == 1).sum()) == 2, "A26: one more on-time order on each of the two instances"
assert max(effect("main", k).delta for k in PLANNERS + VARIANTS) == effect("main", "legal_rollout").delta and \
    all(effect("main", k).losses > 0 for k in PLANNERS + VARIANTS), \
    "A29: KOR is the farthest of the planners and variants behind PPR-AC, and PPR-AC loses instances only to these five"
assert lt.loc[FIXED, "median_ms"] < lt.loc[OURS, "median_ms"] < lt.loc[FIXED, "median_ms"] * 1.1, \
    "A28: the untrained rule decides slightly faster than PPR-AC, by less than a tenth"

# ------------------------------------------------------------------ macros file
lines = ["% generated by paper_assets/scripts/make_tables.py from docs/paired-paper/formal -- do not edit"]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
write(PAPER / "macros" / "results.tex", "\n".join(lines) + "\n")
print(f"[OK] {len(macros)} macros, all assertions hold")
