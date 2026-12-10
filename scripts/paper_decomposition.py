"""Evidence ladder of the framework and comparisons of its untrained version, from published per-instance scores.

    python scripts/paper_decomposition.py           # write docs/paired-paper/revision/
    python scripts/paper_decomposition.py --check   # recompute and compare with the written tables

No episode is run. Every input is checked against the digest its publication records:
    docs/paired-paper/fixed-head-ablation/published    scores of all 16 methods on the 118 published instances
    docs/paired-paper/fixed-head-ablation/independent  the 90 independent instances
    docs/paired-paper/independent-planners             E2: PSL, KOR and the rules on the independent instances
Every comparison is computed by paper_study.reporting.rank_panel with the published bootstrap settings. Its draws
depend on the instances of a panel only, so a comparison that was published before comes back unchanged; this is
checked for every published row of PPR-AC.

Writes
    ladder.csv             per panel: strongest rule or DRL scheduler -> KOR -> PSL -> w/o LC -> PPR-AC
    untrained_effects.csv  the untrained version (w/o LC) against each external method, per panel
    identical.csv          per panel and training seed: PPR-AC test runs whose decisions equal those of w/o LC
    decision_time.csv      time per decision in the formal test runs, per panel and method
    manifest.json          inputs, settings, checks and output digests
"""

import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from _bootstrap import ROOT

# isort: split
import numpy as np
from fixed_head_design import CONTROL, MAIN
from paper_study.design import Study, read
from paper_study.reporting import rank_panel
from prior_shift_design import FIXED_HEAD, FORMAL, fixed_head_publication, roster

from result.acceptance import verify_files
from result.storage import atomic_json, digest, object_hash, read_csv, write_csv

OUT = ROOT / "docs/paired-paper/revision"
E2 = ROOT / "docs/paired-paper/independent-planners"
KOR, PSL = "legal_rollout", "six_arrival"
# Each step adds one element of the framework to the method below it.
STEPS = (
    ("rollout", KOR),  # closed-loop simulation of the arrived orders, no future arrivals
    ("posterior", PSL),  # posterior future orders and paired simulation, narrow budget and fixed switching rule
    ("query", CONTROL),  # wider paired query with the initial decision rule of the network
    ("calibration", MAIN),  # learned calibration
)
PANELS = ("main", "long", "layout", "small", "independent")
TABLES = ("ladder", "untrained_effects", "identical", "decision_time")
INTS = ("seed", "cell", "orders", "completed", "steps", "waits")
FLOATS = ("eta", "decision_seconds", "p95_ms")


def families():
    methods = Study(FORMAL).methods
    rules = [m for m, r in methods.items() if r["role"] == "rule"]
    drl = [m for m, r in methods.items() if r["policy"] == "fixed"]
    if (methods[KOR]["policy"], methods[PSL]["policy"]) != ("planner", "native_six"):
        raise ValueError("Unexpected planner registrations")
    return rules, drl


def typed(rows):
    for row in rows:
        for key in INTS:
            row[key] = int(row[key])
        for key in FLOATS:
            row[key] = float(row[key])
    return rows


def inputs():
    """Published cases and scores, each checked against the digest its publication records."""
    fixed_head = fixed_head_publication()
    e2 = read(E2 / "publication.json")
    verify_files(E2, e2["files"])
    if e2["panel_manifest_sha256"] != digest(FIXED_HEAD / "independent/panel/manifest.json"):
        raise ValueError("E2 ran on a different independent panel")
    formal_cases = read(Study(FORMAL).panel / "manifest.json")["cases"]
    independent_cases = read(FIXED_HEAD / "independent/panel/manifest.json")["cases"]
    formal_scores = typed(read_csv(FIXED_HEAD / "published/paper_assets/seed_scores.csv"))
    independent_scores = typed(read_csv(E2 / "paper_assets/seed_scores.csv"))
    panels = {p: ([c for c in formal_cases if c["tier"] == p], formal_scores) for p in PANELS[:-1]}
    panels["independent"] = (independent_cases, independent_scores)
    sources = dict(
        fixed_head_publication=digest(FIXED_HEAD / "publication.json"),
        e2_publication=digest(E2 / "publication.json"),
        formal_manifest=digest(Study(FORMAL).panel / "manifest.json"),
        formal_scores=fixed_head["files"]["published/paper_assets/seed_scores.csv"],
        independent_scores=e2["files"]["paper_assets/seed_scores.csv"],
    )
    return panels, sources


def compare(cases, scores, methods, main):
    """rank_panel on the named methods only."""
    ids, chosen = {c["case"] for c in cases}, set(methods)
    subset = [s for s in scores if s["method"] in chosen and s["case"] in ids]
    settings = Study(FORMAL).settings
    ranking, effects, _, _ = rank_panel(
        roster(list(methods), main), cases, subset, settings["bootstrap_draws"], settings["bootstrap_seed"]
    )
    return {r["method"]: r for r in ranking}, {e["other"]: e for e in effects}


def same(published, new):
    exact = ("cases", "exact", "wins", "ties", "losses", "superior")
    close = ("delta", "ci_low", "ci_high", "wilcoxon_p_unadjusted")
    return all(str(published[k]) == str(new[k]) for k in exact) and all(
        abs(float(published[k]) - new[k]) <= 1e-12 * max(1.0, abs(new[k])) for k in close
    )


def published_effects():
    """PPR-AC against every other method, as published for the formal and the independent panels."""
    rows = read_csv(FIXED_HEAD / "published/paper_assets/paired_effects.csv")
    table = {(r["tier"], r["other"]): r for r in rows if r["main"] == MAIN}
    table.update({("independent", r["other"]): r for r in read_csv(E2 / "paper_assets/paired_effects.csv")})
    return table


def panel_tables(panel, cases, scores, rules, drl, published):
    present = list(dict.fromkeys(s["method"] for s in scores))
    ranking, effects = compare(cases, scores, present, MAIN)
    for other, e in effects.items():
        if not same(published[panel, other], e):
            raise ValueError(f"Published comparison not reproduced: {panel} {MAIN} - {other}")
    baselines = [m for m in rules + drl if m in present]
    strongest = max(baselines, key=lambda m: Fraction(ranking[m]["exact"]))
    ladder, lower = [], strongest
    for step, (label, upper) in enumerate(STEPS, 1):
        ranks, step_effects = compare(cases, scores, [upper, lower], upper)
        (e,) = step_effects.values()
        ladder.append(row(panel, step, label, upper, lower, ranks, e))
        lower = upper
    total = effects[strongest]
    if sum(Fraction(r["exact"]) for r in ladder) != Fraction(total["exact"]):
        raise ValueError(f"The steps do not add up to the total difference on {panel}")
    if not same(published[panel, CONTROL], ladder[-1]):
        raise ValueError(f"Learned calibration step differs from the published row on {panel}")
    ladder.append(row(panel, 0, "total", MAIN, strongest, ranking, total))
    external = [m for m in rules + drl + [KOR] if m in present]
    _, untrained = compare(cases, scores, [CONTROL] + external, CONTROL)
    untrained_rows = [dict(panel=panel, **untrained[m]) for m in external]
    return ladder, untrained_rows


def row(panel, step, label, upper, lower, ranking, e):
    return dict(
        panel=panel,
        step=step,
        label=label,
        upper=upper,
        lower=lower,
        cases=e["cases"],
        eta_upper=ranking[upper]["mean_eta"],
        eta_lower=ranking[lower]["mean_eta"],
        delta=e["delta"],
        exact=e["exact"],
        ci_low=e["ci_low"],
        ci_high=e["ci_high"],
        wins=e["wins"],
        ties=e["ties"],
        losses=e["losses"],
        superior=e["superior"],
        wilcoxon_p_unadjusted=e["wilcoxon_p_unadjusted"],
    )


def identical_rows(panel, cases, scores):
    ids = {c["case"] for c in cases}
    untrained = {s["case"]: s for s in scores if s["method"] == CONTROL and s["case"] in ids}
    counts = defaultdict(lambda: [0, 0, 0])
    for s in scores:
        if s["method"] == MAIN and s["case"] in ids:
            c = counts[s["seed"]]
            c[0] += 1
            c[1] += s["trace_sha"] == untrained[s["case"]]["trace_sha"]
            c[2] += s["completed"] == untrained[s["case"]]["completed"]
    return [
        dict(panel=panel, seed=seed, runs=n, identical_decisions=same_trace, same_completed=same_count)
        for seed, (n, same_trace, same_count) in sorted(counts.items())
    ]


def time_rows(panel, cases, scores):
    ids = {c["case"] for c in cases}
    totals = defaultdict(lambda: [0, 0.0, []])
    for s in scores:
        if s["case"] in ids:
            t = totals[s["method"]]
            t[0] += s["steps"]
            t[1] += s["decision_seconds"]
            t[2].append(1000 * s["decision_seconds"] / s["steps"])
    return [
        dict(
            panel=panel,
            method=m,
            episodes=len(t[2]),
            decisions=t[0],
            seconds=t[1],
            mean_ms=1000 * t[1] / t[0],
            median_episode_ms=float(np.median(t[2])),
            max_episode_ms=float(max(t[2])),
        )
        for m, t in totals.items()
    ]


def build():
    rules, drl = families()
    panels, sources = inputs()
    published = published_effects()
    tables = {name: [] for name in TABLES}
    for panel, (cases, scores) in panels.items():
        ladder, untrained = panel_tables(panel, cases, scores, rules, drl, published)
        tables["ladder"] += ladder
        tables["untrained_effects"] += untrained
        tables["identical"] += identical_rows(panel, cases, scores)
        if panel != "independent":  # the independent rows were timed on two different machines
            tables["decision_time"] += time_rows(panel, cases, scores)
    return tables, sources


def write(folder, tables, sources):
    for name in TABLES:
        write_csv(folder / f"{name}.csv", tables[name])
    settings = Study(FORMAL).settings
    manifest = dict(
        script=digest(Path(__file__)),
        sources=sources,
        bootstrap=dict(draws=settings["bootstrap_draws"], seed=settings["bootstrap_seed"]),
        checks=[
            "every published PPR-AC comparison on the five panels is reproduced",
            "the four steps of each ladder add up exactly to the total difference",
            "the calibration step equals the published PPR-AC - w/o LC row",
        ],
        tables_sha256=object_hash(tables),
        outputs={f"{name}.csv": digest(folder / f"{name}.csv") for name in TABLES},
    )
    atomic_json(folder / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Recompute and compare with the written tables")
    args = parser.parse_args()
    tables, sources = build()
    if args.check:
        saved = read(OUT / "manifest.json")
        with TemporaryDirectory() as tmp:
            fresh = write(Path(tmp), tables, sources)
        if {k: v for k, v in fresh.items() if k != "script"} != {k: v for k, v in saved.items() if k != "script"}:
            raise SystemExit("The decomposition tables differ from the published ones")
        print("decomposition reproduced")
        return
    manifest = write(OUT, tables, sources)
    for r in tables["ladder"]:
        print(
            f"{r['panel']:11s} {r['label']:11s} {r['upper']:20s} - {r['lower']:20s} {100 * r['delta']:+6.2f} pp "
            f"[{100 * r['ci_low']:+.2f}, {100 * r['ci_high']:+.2f}]  {r['wins']}/{r['ties']}/{r['losses']}"
        )
    print(manifest["tables_sha256"])


if __name__ == "__main__":
    main()
