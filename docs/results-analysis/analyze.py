"""Read-only analysis of the published formal experiment; never launches training.

Run from any directory with the project's Python. Outputs stay beside this file.
Hashes follow result/storage.py's CRLF-normalization contract. Bootstrap draws
reproduce the original protocol; exploratory breakdowns are descriptive only.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FORMAL = ROOT / "result/formal"
sys.path.insert(0, str(ROOT))
from result.storage import digest
from result.provenance import source_hash, evaluation_hash


def read(name):
    return json.loads(name.read_text(encoding="utf-8"))


def records(frame):
    return json.loads(frame.to_json(orient="records", force_ascii=False))


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding="utf-8")


def main():
    checks, hashes = [], {}
    missing = []

    def check(name, passed, detail):
        checks.append(dict(check=name, passed=bool(passed), detail=detail))

    def verify(path, expected, category):
        key = path.relative_to(ROOT).as_posix()
        if not path.is_file():
            missing.append(dict(path=key, category=category, expected_sha256=expected))
            return
        actual = digest(path)
        hashes[key] = dict(expected=expected, actual=actual, passed=actual == expected)

    matrix = read(FORMAL / "matrix.json")
    jobs = matrix["jobs"]
    freeze = read(FORMAL / "freeze.json")
    complete = read(FORMAL / "complete.json")
    ledger = read(FORMAL / "budget_ledger.json")
    evmanifest = read(FORMAL / "evaluation_manifest.json")
    statmanifest = read(FORMAL / "statistics_manifest.json")
    assets = read(FORMAL / "paper_assets/manifest.json")
    fixed = ROOT / "data/instances/fixed"
    fixedmanifest = read(fixed / "manifest.json")
    index = pd.read_csv(fixed / "index.csv")
    for f, h in fixedmanifest["files"].items():
        verify(fixed / f, h, "fixed_data")
    for section in ("inputs", "outputs"):
        for f, h in statmanifest[section].items():
            verify(FORMAL / f, h, "published_statistics")
    for f, h in assets["assets"].items():
        verify(FORMAL / "paper_assets" / f, h, "paper_asset")
    verify(FORMAL / "statistics_manifest.json", assets["statistics"], "manifest_chain")
    verify(fixed / "manifest.json", assets["data"], "manifest_chain")
    verify(FORMAL / "paper_assets/manifest.json", complete["assets"], "manifest_chain")
    check("source_identity", source_hash() == freeze["training_source"] == complete["source"], source_hash())
    check("evaluation_identity", evaluation_hash() == evmanifest["evaluation"], evaluation_hash())
    check("fixed_data_identity", digest(fixed / "manifest.json") == evmanifest["data"] and
          freeze["data"] == fixedmanifest["fingerprint"], dict(cases=len(index), roles=index.role.value_counts().to_dict()))
    check("matrix_budget", len(jobs) == 73 and sum(j["budget"] for j in jobs) == 64000000
          and ledger["charged"] == ledger["planned"] == complete["training"] == 64000000,
          dict(jobs=len(jobs), charged=ledger["charged"]))

    costs = pd.read_csv(FORMAL / "costs.csv")
    check("cost_budget_identity", (costs.total_steps == costs[["real_steps", "scenario_steps", "demonstration_steps", "lost_upper_bound"]].sum(axis=1)).all()
          and costs.total_steps.sum() == 64000000, costs[["total_steps", "real_steps", "scenario_steps", "demonstration_steps", "lost_upper_bound"]].sum().astype(int).to_dict())
    runtimes, statuses, logstats = [], [], []
    for job in jobs:
        path = FORMAL / "runs" / job["name"]
        status = read(path / "status.json")
        budget = read(path / "budget.json")
        manifest = read(path / "manifest.json")
        runtime = read(path / "runtime.json")
        runtimes.append(runtime)
        statuses.append(status)
        check("job_" + job["name"], status["status"] == "complete" and status["steps"] == job["budget"]
              == budget["charged_upper_bound"] == budget["committed"] == budget["limit"]
              and manifest["source_hash"] == freeze["training_source"], status["steps"])
        for f, h in read(path / "completion_manifest.json")["files"].items():
            verify(path / f, h, "excluded_model_or_raw" if f.endswith(".pt") or f.startswith("raw/") else "run_evidence")
        history = [json.loads(line) for line in (path / "log.jsonl").read_text().splitlines()]
        final = history[-1]
        logstats.append(dict(run=job["name"], method=job["method"], group=job["group"],
            logged_epochs=len(history), final_labels=final.get("labels", 0), failed_labels=final.get("failed_labels", 0),
            preference_steps=sum(h.get("preference_steps", 0) or 0 for h in history),
            preference_rejected=sum(h.get("preference_rejected", 0) or 0 for h in history),
            epochs_nonzero_accepted_preference=sum((h.get("preference_steps", 0) or 0) > 0 and (h.get("preference_gradient", 0) or 0) > 0 for h in history),
            best_validation=max((h["eta_validation"] for h in history if h.get("eta_validation") is not None), default=None),
            final_validation=next((h["eta_validation"] for h in reversed(history) if h.get("eta_validation") is not None), None)))

    tables = {name: pd.read_csv(FORMAL / info["file"]) for name, info in evmanifest["outputs"].items()}
    rules = {"SPT", "FCFS", "EDD", "MST", "CR", "LWKR", "SPT-mixed"}
    for name, d in tables.items():
        role = "main" if name.startswith("main") or name == "sensitivity" else "validation" if name == "initialization" else name
        ids = set(index[index.role == role].instance_id)
        if name == "sensitivity":
            selected = [j for j in jobs if j["group"] == "sensitivity" or j["method"] == "full" and j["group"] == "main" and j["seed"] <= 3]
        elif name == "initialization":
            selected = [j for j in jobs if j["group"] != "sensitivity" and j["method"] in {"full", "no_graph", "no_scenario", "impact_only"}]
        else:
            selected = [j for j in jobs if j["group"] != "sensitivity"]
        expected = {(j["name"], j["seed"], i) for j in selected for i in ids}
        rule_set = rules if name in {"main", "small", "long_stream", "large_shop"} else {"SPT"} if name == "initialization" else set()
        expected |= {(r, 0, i) for r in rule_set for i in ids}
        actual = list(d[["run", "seed", "instance_id"]].itertuples(index=False, name=None))
        check("cells_" + name, len(actual) == len(set(actual)) and set(actual) == expected and len(d) == evmanifest["outputs"][name]["rows"], dict(rows=len(d), expected=len(expected)))
        check("outcomes_" + name, np.isfinite(d.eta).all() and d.eta.between(0, 1).all() and
              np.allclose(d.eta, d.completed / d.orders, atol=1e-12, rtol=0) and
              (d.completed + d.failed == d.orders).all(), len(d))
        verify(FORMAL / (name + ".csv"), evmanifest["outputs"][name]["sha256"], "evaluation")

    caches = {}
    fixedhash = index.set_index("instance_id").sha256.to_dict()
    for p in sorted((FORMAL / "evaluations").glob("*/complete.json")):
        cache = read(p)
        caches[p.parent.name] = cache
        verify(p.parent / cache["raw_manifest"], cache["raw_sha256"], "excluded_evaluation_raw")
        if cache.get("panel"):
            verify(p.parent / cache["panel"], cache["panel_sha256"], "excluded_timing_panel")
    backed, identity = True, True
    for name, d in tables.items():
        for r in d.to_dict("records"):
            cache = caches.get(r["evaluation_key"])
            backed &= cache is not None and cache["row"]["instance_id"] == r["instance_id"] and abs(cache["row"]["eta"] - r["eta"]) < 1e-12 and cache["row"]["completed"] == r["completed"]
            if cache:
                model_identity = ("rule:" + r["run"]) if r["seed"] == 0 else r["policy_sha256"]
                identity &= cache["identity"]["evaluation"] == evmanifest["evaluation"] and cache["identity"]["instance"] == fixedhash[r["instance_id"]] and cache["identity"]["model"] == model_identity
    check("published_cache_row_agreement", backed and identity, dict(table_rows=sum(len(d) for d in tables.values()), unique_caches=len(caches)))
    trace = pd.read_csv(FORMAL / "trace_audit.csv")
    check("persisted_trace_audit", set(trace.evaluation_key) == set(caches) and trace.passed.all() and np.allclose(trace.reward_sum, trace.eta, atol=1e-10, rtol=0), "Persisted audit only; absent trajectories were not replayed in this analysis.")

    exactmanifest = read(FORMAL / "exact_manifest.json")
    for f, h in exactmanifest["cases"].items():
        verify(FORMAL / "exact" / f, h, "offline")
    for f, h in exactmanifest["outputs"].items():
        verify(FORMAL / f, h, "offline")
    exact = pd.read_csv(FORMAL / "exact.csv")
    check("offline_coverage", set(exact.instance_id) == set(index[index.role == "small"].instance_id) and len(exact) == 12, exact.status.value_counts().to_dict())
    timingmanifest = read(FORMAL / "latency_manifest.json")
    verify(FORMAL / "latency.csv", timingmanifest["sha256"], "latency")
    latency = pd.read_csv(FORMAL / "latency.csv")
    check("latency_rows", len(latency) == timingmanifest["rows"] and not latency.duplicated(["run", "instance_id", "phase", "repeat"]).any(), dict(rows=len(latency), repeats=latency.repeat.nunique(), states=latency[["instance_id", "phase"]].drop_duplicates().shape[0]))

    # Independent implementation of the published bootstrap traversal, preserving RNG order.
    config = jobs[0]["config"]["experiment"]
    rng = np.random.default_rng(statmanifest["seed"])
    cell_rng = np.random.default_rng([statmanifest["seed"], 1])
    repeats = config["bootstrap_repeats"]
    summaries, effects, cell_effects, seed_rows = [], [], [], []

    def interval(a, generator):
        if len(a) < 2:
            return np.nan, np.nan
        samples = a[generator.integers(len(a), size=(repeats, len(a)))].mean(axis=1)
        return np.quantile(samples, [0.025, 0.975])

    for split in ("main", "small", "long_stream", "large_shop", "sensitivity", "main_best", "initialization"):
        d = tables[split]
        for group in ("all", "frequent", "infrequent", "overload", "underload"):
            mask = {"all": np.ones(len(d), dtype=bool), "frequent": d.iota >= 1, "infrequent": d.iota < 1, "overload": d.rho >= 1, "underload": d.rho < 1}[group]
            sub = d[mask]
            if sub.empty:
                continue
            panels = {m: sub[sub.variant == m].pivot(index="seed", columns="instance_id", values="eta").sort_index().sort_index(axis=1) for m in sorted(d.variant.unique())}
            for method, panel in panels.items():
                a = panel.to_numpy()
                means = a.mean(axis=1)
                lo, hi = interval(means, rng)
                summaries.append(dict(split=split, group=group, variant=method, eta=means.mean(), seed_sd=means.std(ddof=1) if len(means) > 1 else np.nan, ci_low=lo, ci_high=hi, seeds=len(means), instances=a.shape[1]))
                seed_rows.extend(dict(split=split, group=group, variant=method, seed=int(seed), eta=float(mean)) for seed, mean in zip(panel.index, means))
            for method, panel in panels.items():
                if method == "full":
                    continue
                a = panels["full"].to_numpy() - panel.to_numpy()
                means = a.mean(axis=1)
                lo, hi = interval(means, rng)
                cells = a.mean(axis=0)
                effects.append(dict(split=split, group=group, contrast="full minus " + method, difference=means.mean(), ci_low=lo, ci_high=hi, positive_seeds=(means > 1e-9).sum(), seeds=len(means), instances=a.shape[1], wins=(cells > 1e-9).sum(), ties=(abs(cells) <= 1e-9).sum(), losses=(cells < -1e-9).sum()))
                if group == "all":
                    for i, instance in enumerate(panel.columns):
                        lo, hi = interval(a[:, i], cell_rng)
                        cell_effects.append(dict(split=split, contrast="full minus " + method, instance_id=instance, difference=cells[i], seed_sd=a[:, i].std(ddof=1), ci_low=lo, ci_high=hi, positive_seeds=(a[:, i] > 1e-9).sum(), seeds=len(means)))
    for name, generated, keys in [("summary", summaries, ["split", "group", "variant"]), ("effects", effects, ["split", "group", "contrast"]), ("case_effects", cell_effects, ["split", "contrast", "instance_id"]), ("per_seed", seed_rows, ["split", "group", "variant", "seed"])]:
        new = pd.DataFrame(generated).set_index(keys).sort_index()
        old = pd.read_csv(FORMAL / (name + ".csv")).set_index(keys).sort_index()
        columns = list(new.columns)
        equal = new.index.equals(old.index) and np.allclose(new[columns], old[columns], atol=1e-12, rtol=0, equal_nan=True)
        check("recomputed_" + name, equal, dict(rows=len(new), tolerance=1e-12, bootstrap_repeats=repeats))

    summary = pd.read_csv(FORMAL / "summary.csv")
    effect = pd.read_csv(FORMAL / "effects.csv")
    pref = pd.read_csv(FORMAL / "preference_diagnostics.csv")
    runmap = {j["name"]: j["method"] if j["group"] != "sensitivity" else j["name"].rsplit("_s", 1)[0] for j in jobs}
    pref["method"] = pref.run.map(runmap)
    pref["informative"] = pref.complete & (pref.reliability > 0)
    prefstats = []
    for method, d in pref.groupby("method"):
        info = d[d.informative]
        prefstats.append(dict(method=method, queries=len(d), complete=int(d.complete.sum()), informative=len(info), incomplete=int((~d.complete).sum()),
            complete_zero=int((d.complete & (d.reliability == 0)).sum()), informative_fraction=len(info)/len(d),
            informative_steps=int(info.steps.sum()), all_steps=int(d.steps.sum()),
            positive=int((info["mean"] > 0).sum()), negative=int((info["mean"] < 0).sum()),
            mean_reliability=float(info.reliability.mean()), sources=info.source.value_counts().to_dict()))
    mechanism = pd.read_csv(FORMAL / "paper_assets/mechanism.csv")
    mechanismstats = mechanism.groupby("seed").agg(decisions=("mean_gate", "size"), gate_mean=("mean_gate", "mean"), gate_median=("mean_gate", "median"), correction_mean=("mean_absolute_correction", "mean")).reset_index()
    per_case = pd.read_csv(FORMAL / "per_case.csv")
    subgroup = []
    for split in ("main", "large_shop", "long_stream"):
        d = tables[split]
        for field in ("iota", "due_factor", "orders", "stages"):
            if d[field].nunique() == 1:
                continue
            g = d.groupby([field, "variant", "seed"]).eta.mean().groupby([field, "variant"]).agg(["mean", "std"]).reset_index()
            subgroup.extend(dict(split=split, factor=field, level=float(r[field]), variant=r["variant"], eta=float(r["mean"]), seed_sd=None if pd.isna(r["std"]) else float(r["std"])) for r in g.to_dict("records"))
    lat = latency.merge(index[["instance_id", "role", "stages"]], on="instance_id", validate="many_to_one")
    lat["method"] = lat.run.map(runmap).fillna(lat.run)
    latency_summary = lat.groupby(["role", "method"]).inference_seconds.agg(samples="size", mean_ms=lambda a: a.mean()*1000, p50_ms=lambda a: a.quantile(.5)*1000, p95_ms=lambda a: a.quantile(.95)*1000, max_ms=lambda a: a.max()*1000).reset_index()
    milestones = []
    for split, budget in (("main_100000",100000),("main_300000",300000),("main_500000",500000),("main",1000000)):
        d = tables[split]
        d = d[d.seed > 0]
        means = d.groupby(["variant", "seed"]).eta.mean().reset_index()
        for method, g in means.groupby("variant"):
            milestones.append(dict(method=method, budget=budget, eta=g.eta.mean(), min_seed=g.eta.min(), max_seed=g.eta.max(), seeds=g.eta.tolist()))
    execution = [read(p) for p in (FORMAL / "execution").glob("*.json")]
    intervals = sorted([(s["started"], 1) for s in statuses] + [(s["ended"], -1) for s in statuses])
    count = peak = 0
    for _, change in intervals:
        count += change
        peak = max(peak, count)
    unexpected_missing = [m for m in missing if not m["category"].startswith("excluded_")]
    check("published_hashes", all(v["passed"] for v in hashes.values()), dict(available_files=len(hashes), mismatches=[p for p,v in hashes.items() if not v["passed"]]))
    check("required_published_files", not unexpected_missing, unexpected_missing)
    audit = dict(analysis_date="2026-10-13", git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        analysis_runtime=dict(executable=sys.executable, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__),
        checks=checks, all_available_checks_pass=all(c["passed"] for c in checks),
        hashed_files=hashes, missing_referenced_files=missing, missing_by_category=dict(Counter(m["category"] for m in missing)),
        original_runtime_variants=list({json.dumps(r, sort_keys=True):r for r in runtimes}.values()),
        notes=["Missing models, timing panels and raw trajectories prevent independent policy/trajectory replay.", "Passed metadata checks do not authenticate historical execution or prove absence of implementation errors."])
    write("audit.json", audit)
    facts = dict(summary_all=records(summary[summary.group == "all"]), effects_all=records(effect[effect.group == "all"]),
        subgroups=subgroup, preference=prefstats, log_stats=logstats, mechanism=records(mechanismstats),
        latency=records(latency_summary), milestones=milestones,
        seed_means=records(pd.read_csv(FORMAL / "per_seed.csv").query("group == 'all'")),
        budget=costs[["total_steps", "real_steps", "scenario_steps", "demonstration_steps", "lost_upper_bound", "evaluation_steps"]].sum().astype(int).to_dict(),
        costs=records(costs.groupby(["group", "method"])[["elapsed_seconds", "scenario_seconds", "preference_seconds", "recording_seconds", "on_policy_seconds", "q_seconds"]].mean().reset_index()),
        execution=[dict(jobs=x["jobs"], wall_seconds=x["wall_seconds"], jobs_returned=len(x["results"]), error=x["error"]) for x in execution],
        observed_peak_jobs=peak, job_elapsed_sum_seconds=float(costs.elapsed_seconds.sum()),
        status_elapsed_sum_seconds=sum(s["seconds"] for s in statuses), training_start=min(s["started"] for s in statuses), training_end=max(s["ended"] for s in statuses),
        offline=dict(status_counts=exact.status.value_counts().to_dict(), eta_mean=float(exact.eta.mean()), seconds=float(exact.seconds.sum()), full_gap=float(exact.eta.mean()-tables["small"].query("variant == 'full'").eta.mean())),
        evaluation_costs=read(FORMAL / "evaluation_costs.json"), table_rows={n:len(d) for n,d in tables.items()},
        best_budgets=records(tables["main_best"][["run", "variant", "seed", "budget"]].drop_duplicates()),
        behavior=records(tables["main"].groupby("variant")[["wait_fraction", "held_share"]].mean().reset_index()),
        main_cases=records(per_case.query("split == 'main'")), large_cases=records(per_case.query("split == 'large_shop'")))
    write("metrics.json", facts)
    plots(summary, effect, pd.DataFrame(milestones), tables)
    print(json.dumps(dict(checks=len(checks), failed=[c for c in checks if not c["passed"]], available_hashes=len(hashes), missing_by_category=audit["missing_by_category"], output=str(OUT)), ensure_ascii=False, indent=2))


def plots(summary, effect, milestones, tables):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 160, "savefig.facecolor": "white"})
    colors = {"full":"#086788", "ppo":"#ED9B40", "hgnn":"#855C96", "no_scenario":"#398B5C", "no_graph":"#A54D4D", "dqn":"#636363", "ddqn":"#8A9A5B", "a2c":"#CB6EBC"}

    def save(fig, name):
        fig.savefig(OUT / (name + ".png"), bbox_inches="tight")
        fig.savefig(OUT / (name + ".svg"), bbox_inches="tight")
        plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 7), gridspec_kw={"width_ratios":[1,1.08]}, layout="constrained")
    s = summary.query("split == 'main' and group == 'all'").sort_values("eta")
    for i, r in enumerate(s.to_dict("records")):
        color = colors.get(r["variant"], "#667583")
        axs[0].plot(r["eta"]*100, i, "o", color=color)
        if pd.notna(r["ci_low"]): axs[0].plot([r["ci_low"]*100,r["ci_high"]*100],[i,i],color=color,lw=2)
    axs[0].set(yticks=range(len(s)), yticklabels=s.variant, xlabel="Mean fulfillment (%) and seed-bootstrap 95% CI", title="Main test: final checkpoint, 1M budget")
    methods=["SPT","EDD","ppo","hgnn","no_graph","no_scenario","no_demo","impact_only"]
    e=effect.query("split == 'main' and group == 'all'").set_index("contrast")
    for i,m in enumerate(methods):
        r=e.loc["full minus "+m];axs[1].plot([r.ci_low*100,r.ci_high*100],[i,i],color="#086788",lw=2);axs[1].plot(r.difference*100,i,"o",color="#086788")
    axs[1].axvline(0,color="#999",ls="--",lw=1)
    axs[1].set(yticks=range(len(methods)),yticklabels=["full - "+m for m in methods],xlabel="Paired difference (percentage points)",title="Paired effects; five training seeds")
    axs[1].invert_yaxis()
    for a in axs:a.grid(axis="x",alpha=.2)
    save(fig,"01_main_comparison")

    fig,axs=plt.subplots(1,3,figsize=(12,4.8),sharey=True,layout="constrained")
    methods=["SPT","ppo","hgnn","no_graph","no_scenario","impact_only"]
    for ax,split in zip(axs,["small","long_stream","large_shop"]):
        e=effect[(effect.split==split)&(effect.group=="all")].set_index("contrast")
        for i,m in enumerate(methods):
            r=e.loc["full minus "+m];c="#A54D4D" if r.ci_high<0 else "#086788"
            ax.plot([r.ci_low*100,r.ci_high*100],[i,i],lw=2,color=c);ax.plot(r.difference*100,i,"o",color=c)
        ax.axvline(0,color="#999",ls="--",lw=1);ax.grid(axis="x",alpha=.2)
        ax.set(title=split,xlabel="full - comparator (pp)",yticks=range(len(methods)),yticklabels=methods)
    axs[0].invert_yaxis()
    fig.suptitle("Generalization: paired seed-bootstrap 95% intervals",fontsize=13)
    save(fig,"02_generalization")

    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    for m in ["full","ppo","hgnn","no_scenario","dqn","ddqn","a2c"]:
        s=milestones[milestones.method==m].sort_values("budget")
        axs[0].plot(s.budget/1000,s.eta*100,"o-",label=m,color=colors.get(m))
    axs[0].set(xlabel="Charged training interactions (thousands)",ylabel="Main-test fulfillment (%)",title="Fixed-budget means; five seeds")
    axs[0].legend(ncol=2,fontsize=8);axs[0].grid(alpha=.2)
    d=tables["main"].query("seed > 0").groupby(["variant","seed"]).eta.mean().unstack()
    selected=["full","ppo","hgnn","no_scenario","no_graph","a2c","dqn","ddqn"]
    for i,m in enumerate(selected):
        axs[1].scatter(d.loc[m]*100,[i]*5,color=colors.get(m,"#667583"),s=35,alpha=.7)
    axs[1].set(yticks=range(len(selected)),yticklabels=selected,xlabel="Main-test fulfillment per seed (%)",title="Final checkpoint: all five seeds")
    axs[1].invert_yaxis();axs[1].grid(axis="x",alpha=.2)
    save(fig,"03_learning_and_stability")

    fig,ax=plt.subplots(figsize=(8.2,4.8),layout="constrained")
    order=["full","sensitivity_k1","sensitivity_k4","sensitivity_w003","sensitivity_w03","sensitivity_h1","sensitivity_h4"]
    names=["Default: K=2, weight=0.1, H=2","K=1","K=4","Weight=0.03","Weight=0.3","H=1","H=4"]
    for i,m in enumerate(order):
        s=tables["sensitivity"].query("variant == @m").groupby("seed").eta.mean()
        ax.scatter(s*100,np.full(len(s),i),s=30,alpha=.6,color="#667583")
        ax.scatter(s.mean()*100,i,marker="D",s=55,color="#086788",zorder=3)
    ax.set(yticks=range(len(order)),yticklabels=names,xlabel="Fulfillment (%); circles: seeds, diamonds: means",title="Sensitivity: identical 500k budget, three paired seeds")
    ax.invert_yaxis();ax.grid(axis="x",alpha=.2)
    save(fig,"04_sensitivity")


if __name__ == "__main__":
    main()
