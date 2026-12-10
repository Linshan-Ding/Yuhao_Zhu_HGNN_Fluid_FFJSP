"""Run the evaluation-only supplements registered in configs/prior_shift.json.

  gate     regenerate the published cases and replay published episodes on this machine (CP1)
  plan     print the registered design and episode counts
  prepare  seal the prior-departure panel (E1) or regenerate the independent panel (E2)
  run      evaluate missing episodes: resumable, longest first, in time-limited chunks
  decide   E1: apply the registered replicate rule to the pilot's decision times
  report   rank the methods and write the tables; the first step that reads any outcome
  verify   recompute every table from the sealed records and replayed trajectories
  publish  copy the verified panel, registration and tables to docs/paired-paper

Before report, the runner prints episode counts and CPU time only, never a fulfillment rate.
"""

import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from fractions import Fraction
import json
import multiprocessing
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

from _bootstrap import ROOT

# isort: split
import numpy as np
import torch
from fixed_head_design import CONTROL, MAIN, Supplement
from paper_study.design import Study, case_instance, read, stream_hash
from paper_study.evaluation import episode_record, shop_for
from paper_study.reporting import rank_panel
from paper_study.training import check_model, load_model
from prior_shift_design import (
    DESIGN,
    FIXED_HEAD,
    FORMAL,
    GATE,
    INDEPENDENT,
    SHIFT,
    SOURCES,
    IndependentPlanners,
    ShiftPanel,
    fixed_head_publication,
    imported_scores,
    independent_cases,
    prepare_shift_panel,
    protocol,
    replicate_decision,
    roster,
    selected_rows,
)
from publish_paper_results import check_publication
from replay_paired_trajectories import replay_episode
from run_redesign_pilot import episode

from agent.fixed_posterior_head import FixedPosteriorHead
from configs.experiment import config, environment_config
from data.generator import load_instance_csv, save_instance_csv
from result.provenance import runtime_info
from result.storage import atomic_json, digest, object_hash, read_csv, run_lock, write_csv

RESULTS = ROOT / "result/prior_shift"
GATE_FILE = RESULTS / "gate.json"
TARGETS = {
    "shift": ROOT / "docs/paired-paper/prior-shift",
    "independent": ROOT / "docs/paired-paper/independent-planners",
}
SHIFT_TABLES = (
    "seed_scores",
    "ranking",
    "paired_effects",
    "case_means",
    "conditions",
    "condition_ranking",
    "condition_effects",
    "change",
    "decision_time",
    "instances",
)
INDEPENDENT_TABLES = (
    "seed_scores",
    "ranking",
    "paired_effects",
    "untrained_effects",
    "case_means",
    "conditions",
    "decision_time",
)
# Longest episodes first, so the last workers do not idle behind one slow case.
WEIGHT = {CONTROL: 50, "paired_ppo": 50, "six_arrival": 10, "legal_rollout": 10}


def environment():
    info = runtime_info()
    compiler = shutil.which("g++") or shutil.which("clang++")
    version = (
        subprocess.run([compiler, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
        if compiler
        else None
    )
    keys = ("python", "packages", "os", "cpu", "logical_cpus")
    return dict(**{k: info[k] for k in keys}, compiler=version)


def build_model(method, seed, model_run=None):
    if method == CONTROL:
        return FixedPosteriorHead(Study(FORMAL).spec(MAIN)), "design"
    if seed == 0:
        return load_model(Study(FORMAL), method, 0, None)
    frozen = check_publication(FORMAL, include_evidence=False)["study"]
    return load_model(Study(Path(model_run).resolve()), method, seed, frozen)


# --------------------------------------------------------------------------- #
# CP1: the published cases and decisions must be reproduced on this machine
# --------------------------------------------------------------------------- #
def gate(path=GATE_FILE):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    publication = check_publication(FORMAL, include_evidence=False)
    fixed_head = fixed_head_publication()
    base = Study(FORMAL)
    independent = Supplement(RESULTS / "unused", panel_name="independent")
    panels = {"formal": (base, base.panel), "independent": (independent, FIXED_HEAD / "independent/panel")}
    generator = []
    with TemporaryDirectory() as tmp:
        for name, (study, folder) in panels.items():
            for row in read(folder / "manifest.json")["cases"]:
                shop = case_instance(study, row)
                saved = save_instance_csv(shop, Path(tmp) / name / row["file"])
                generator.append(
                    dict(
                        panel=name,
                        case=row["case"],
                        stream=stream_hash(shop) == row["stream"],
                        file=digest(saved) == row["sha256"] == digest(folder / row["file"]),
                    )
                )
    references = {
        "formal": (base.panel, FORMAL / "paper_assets/seed_scores.csv"),
        "fixed_head": (base.panel, FIXED_HEAD / "published/paper_assets/seed_scores.csv"),
        "independent": (FIXED_HEAD / "independent/panel", FIXED_HEAD / "independent/paper_assets/seed_scores.csv"),
    }
    jobs = [("formal", m, c) for c in GATE["formal_cases"] for m in GATE["formal_methods"]]
    jobs += [("fixed_head", CONTROL, c) for c in GATE["fixed_head_cases"]]
    jobs += [("independent", m, c) for c in GATE["independent_cases"] for m in GATE["independent_methods"]]
    settings = environment_config(config())
    replays = []
    for source, method, case in jobs:
        folder, table = references[source]
        row = {r["case"]: r for r in read(folder / "manifest.json")["cases"]}[case]
        if digest(folder / row["file"]) != row["sha256"]:
            raise ValueError(f"Changed published case {case}")
        (reference,) = [r for r in read_csv(table) if (r["method"], r["seed"], r["case"]) == (method, "0", case)]
        actor, family = build_model(method, 0)
        shop = load_instance_csv(folder / row["file"], tier=row["tier"], instance_id=case)
        score, _ = episode(actor, family, shop, settings)
        match = (
            score["trace_sha"] == reference["trace_sha"]
            and score["completed"] == int(reference["completed"])
            and score["steps"] == int(reference["steps"])
            and score["waits"] == int(reference["waits"])
        )
        replays.append(
            dict(
                source=source,
                method=method,
                case=case,
                match=match,
                decisions=score["steps"],
                local_seconds=score["decision_seconds"],
                published_seconds=float(reference["decision_seconds"]),
            )
        )
        print(f"gate {source}/{method}/{case}: {'match' if match else 'MISMATCH'}", flush=True)
    speed = {}
    for method in dict.fromkeys(r["method"] for r in replays):
        local = sum(r["local_seconds"] for r in replays if r["method"] == method)
        published = sum(r["published_seconds"] for r in replays if r["method"] == method)
        speed[method] = dict(local_seconds=local, published_seconds=published, ratio=local / published)
    mismatched = [r for r in generator if not (r["stream"] and r["file"])]
    record = dict(
        version=DESIGN["version"],
        passed=not mismatched and all(r["match"] for r in replays),
        environment=environment(),
        study=publication["study"],
        fixed_head_study=fixed_head["study"],
        generator=dict(
            formal=sum(r["panel"] == "formal" for r in generator),
            independent=sum(r["panel"] == "independent" for r in generator),
            mismatched=mismatched,
        ),
        replays=replays,
        speed=speed,
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in (*SOURCES, Path(__file__))},
    )
    atomic_json(path, record)
    return record


def same_toolchain(a, b):
    """Decisions depend on the interpreter, the packages and the compiler, not on the kernel build."""
    return all(a[k] == b[k] for k in ("python", "packages", "compiler"))


def require_gate():
    if not GATE_FILE.is_file():
        raise SystemExit("Run the reproducibility gate first: run_prior_shift.py gate")
    record = read(GATE_FILE)
    if not record["passed"] or not same_toolchain(record["environment"], environment()):
        raise SystemExit("The gate did not pass in this environment; stop and run on the formal cluster")
    if record["study"] != check_publication(FORMAL, include_evidence=False)["study"]:
        raise SystemExit("The frozen study changed since the gate")


# --------------------------------------------------------------------------- #
# Registration, cases and sealed episode records
# --------------------------------------------------------------------------- #
def open_study(kind, root, smoke):
    if kind == "shift":
        return ShiftPanel(Path(root), smoke=smoke)
    return IndependentPlanners(Path(root), sample=smoke)


def check_output(root, model_run=None):
    root = root.resolve()
    protected = [ROOT / "docs", ROOT / "data", ROOT / ".git", ROOT / "result/paired_paper"]
    if model_run is not None:
        protected.append(Path(model_run).resolve())
    if any(root.is_relative_to(p) or p.is_relative_to(root) for p in protected):
        raise ValueError("Choose a separate output directory for the supplement")


def register(kind, study, produce):
    """Write the registration once; afterwards every action must find the same one."""
    root = study.root
    manifest = protocol(kind, study.plan())
    path = root / "protocol.json"
    if path.exists():
        if read(path) != manifest:
            raise ValueError("Different registration, inputs or code in this output directory")
    elif not produce:
        raise FileNotFoundError(f"Prepare the panel first: {path}")
    else:
        if any(p.name != ".lock" and not p.name.startswith("abandoned_lock_") for p in root.iterdir()):
            raise ValueError("Choose an empty output directory for a new supplement")
        atomic_json(path, manifest)
    return manifest


def cases(kind, study, produce):
    return prepare_shift_panel(study, produce) if kind == "shift" else independent_cases(study, produce)


def trained_token(token, model_run):
    """Sealed formal policies may join E1 later; their records carry their own token."""
    frozen = check_publication(FORMAL, include_evidence=False)["study"]
    selection = read(FORMAL / "models.json")
    model_study = Study(Path(model_run).resolve())
    for method in SHIFT["trained"]["methods"]:
        for seed in model_study.seeds:
            check_model(model_study, method, seed, frozen)
            if selection["policies"][f"{method}/s{seed}"] != digest(
                model_study.model_dir(method, seed) / "complete.json"
            ):
                raise ValueError(f"Policy differs from the published selection: {method}/s{seed}")
    return object_hash([token, digest(FORMAL / "models.json")])


def decision_for(kind, study, root, rows):
    if kind != "shift":
        return None
    if study.smoke:
        return dict(replicates=SHIFT["smoke"]["replicates"], conditions=SHIFT["conditions"], dropped=[])
    path = root / "decision.json"
    if not path.is_file():
        raise FileNotFoundError("Apply the replicate rule to the pilot first: run_prior_shift.py decide")
    return read(path)


def arms(kind, study, trained, methods=None):
    if kind == "shift":
        chosen = list(methods or SHIFT["methods"])
        jobs = [(m, 0) for m in chosen]
        if trained:
            jobs += [(m, s) for m in SHIFT["trained"]["methods"] for s in Study(FORMAL).seeds]
        return jobs
    return study.new_jobs()


_MODELS = {}


def _init_worker():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _evaluate(kind, root, smoke, model_run, method, seed, row, token):
    study = open_study(kind, root, smoke)
    if (method, seed) not in _MODELS:
        _MODELS[method, seed] = build_model(method, seed, model_run)
    start = time.perf_counter()
    data = episode_record(study, method, seed, row, token, _MODELS[method, seed])
    return dict(method=method, case=row["case"], decisions=data["score"]["steps"], seconds=time.perf_counter() - start)


def evaluate(kind, study, smoke, jobs, workers, minutes, model_run):
    """Run every missing episode. Each record is written atomically, so an interrupted run resumes."""
    todo = [
        job
        for job in jobs
        if not (study.root / "evaluations" / job[0] / f"s{job[1]}" / (job[2]["case"] + ".json")).exists()
    ]
    todo.sort(key=lambda j: (-WEIGHT.get(j[0], 1), -j[2]["rho"], -j[2]["orders"], -j[2]["due"], j[2]["case"]))
    deadline = time.monotonic() + 60 * minutes
    done, seconds = 0, 0.0
    print(f"{len(jobs) - len(todo)} of {len(jobs)} episodes already sealed; {len(todo)} to run", flush=True)

    def note(result):
        nonlocal done, seconds
        done += 1
        seconds += result["seconds"]
        print(
            f"{done}/{len(todo)} episodes, {seconds / 3600:.2f} CPU-h "
            f"({result['method']} {result['case']}: {result['decisions']} decisions, {result['seconds']:.0f} s)",
            flush=True,
        )

    if workers == 1:
        _init_worker()
        while todo and time.monotonic() < deadline:
            note(_evaluate(kind, study.root, smoke, model_run, *todo.pop(0)))
        return dict(done=done, remaining=len(todo), cpu_hours=seconds / 3600)
    context = multiprocessing.get_context("fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_init_worker) as pool:
        running = set()
        while todo or running:
            while todo and len(running) < workers and time.monotonic() < deadline:
                running.add(pool.submit(_evaluate, kind, study.root, smoke, model_run, *todo.pop(0)))
            if not running:
                break
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                note(future.result())
    return dict(done=done, remaining=len(todo), cpu_hours=seconds / 3600)


def decide(study, rows, token):
    """The registered replicate rule. It reads the pilot's decision times, never an outcome."""
    pilot = [r for r in rows if r["replicate"] == SHIFT["replicates"]["pilot_replicate"]]
    costs = dict.fromkeys(SHIFT["conditions"], 0.0)
    episodes = 0
    for method in SHIFT["methods"]:
        for row in pilot:
            costs[row["condition"]] += episode_record(study, method, 0, row, token)["score"]["decision_seconds"]
            episodes += 1
    decision = dict(replicate_decision(costs), pilot_episodes=episodes, pilot_costs=costs)
    path = study.root / "decision.json"
    if path.exists() and read(path) != decision:
        raise ValueError("A different replicate decision is already recorded")
    atomic_json(path, decision)
    return decision


# --------------------------------------------------------------------------- #
# Tables: the first point at which any fulfillment outcome is read
# --------------------------------------------------------------------------- #
def collect(study, ros, rows, tokens, fields):
    settings = environment_config(config())
    scores, decisions = [], 0
    for method, seed in ros.evaluation_jobs():
        for row in rows:
            data = episode_record(study, method, seed, row, tokens[method, seed])
            score = dict(data["score"])
            decisions += replay_episode(shop_for(study, row), settings, data["trace"], score)
            del score["fulfilled"]
            scores.append(
                dict(
                    method=method,
                    seed=seed,
                    case=row["case"],
                    tier=row["tier"],
                    **{k: row[k] for k in fields},
                    cell=row["cell"],
                    **score,
                )
            )
    return scores, decisions


def change_rows(methods, rows, scores):
    """Per method, the paired change in fulfillment rate from control to each departure."""
    rates = defaultdict(list)
    for s in scores:
        rates[s["method"], s["case"]].append(Fraction(s["completed"], s["orders"]))
    mean = {k: sum(v) / len(v) for k, v in rates.items()}
    control = {(r["block"], r["replicate"]): r["case"] for r in rows if r["condition"] == "control"}
    result = []
    for method in methods:
        for condition in dict.fromkeys(r["condition"] for r in rows if r["condition"] != "control"):
            d = [
                mean[method, r["case"]] - mean[method, control[r["block"], r["replicate"]]]
                for r in rows
                if r["condition"] == condition
            ]
            change = sum(d) / len(d)
            result.append(
                dict(
                    method=method,
                    condition=condition,
                    pairs=len(d),
                    exact=str(change),
                    change=float(change),
                    lower=sum(x < 0 for x in d),
                    equal=sum(x == 0 for x in d),
                    higher=sum(x > 0 for x in d),
                )
            )
    return result


def time_rows(scores, group):
    totals = defaultdict(lambda: [0, 0.0, []])
    for s in scores:
        t = totals[s["method"], s[group]]
        t[0] += s["steps"]
        t[1] += s["decision_seconds"]
        t[2].append(1000 * s["decision_seconds"] / s["steps"])
    return [
        dict(
            method=m,
            **{group: g},
            episodes=len(t[2]),
            decisions=t[0],
            seconds=t[1],
            mean_ms=1000 * t[1] / t[0],
            median_episode_ms=float(np.median(t[2])),
            max_episode_ms=float(max(t[2])),
        )
        for (m, g), t in totals.items()
    ]


def same_published_comparison(ranks, effects):
    """The published paired_ppo against fixed_posterior_head result must come back unchanged."""
    folder = FIXED_HEAD / "independent/paper_assets"
    (old,) = read_csv(folder / "paired_effects.csv")
    (new,) = [e for e in effects if e["other"] == CONTROL]
    exact = ("tier", "main", "other", "cases", "exact", "wins", "ties", "losses", "superior")
    close = ("delta", "ci_low", "ci_high", "wilcoxon_p_unadjusted")
    if any(old[k] != str(new[k]) for k in exact) or any(
        abs(float(old[k]) - new[k]) > 1e-12 * max(1.0, abs(new[k])) for k in close
    ):
        raise ValueError("The published independent comparison changed")
    published = {r["method"]: r for r in read_csv(folder / "ranking.csv")}
    for r in ranks:
        if r["method"] in published and published[r["method"]]["exact"] != r["exact"]:
            raise ValueError(f"Published independent ranking changed for {r['method']}")


def shift_tables(study, rows, decision, tokens):
    rows = selected_rows(rows, decision)
    methods = list(dict.fromkeys(m for m, _ in tokens))
    # A smoke subset without the registered reference ranks against its first method.
    ros = roster(methods, SHIFT["main"] if SHIFT["main"] in methods else methods[0])
    scores, decisions = collect(study, ros, rows, tokens, ("condition", "block"))
    stats = SHIFT["smoke"] if study.smoke else DESIGN["statistics"]
    draws, seed = stats["bootstrap_draws"], DESIGN["statistics"]["bootstrap_seed"]
    ranks, effects, means, factors = rank_panel(ros, rows, scores, draws, seed)
    by_condition = [dict(r, tier=r["condition"]) for r in rows]
    condition_ranks, condition_effects, _, _ = rank_panel(ros, by_condition, scores, draws, seed)
    selected = {r["case"] for r in rows}
    instances = [r for r in read_csv(study.panel / "diagnostics.csv") if r["case"] in selected]
    tables = dict(
        seed_scores=scores,
        ranking=ranks,
        paired_effects=effects,
        case_means=means,
        conditions=factors,
        condition_ranking=condition_ranks,
        condition_effects=condition_effects,
        change=change_rows(ros.methods, rows, scores),
        decision_time=time_rows(scores, "condition"),
        instances=instances,
    )
    return tables, decisions, 0


def independent_tables(study, rows, tokens):
    scores = [] if study.sample else imported_scores(rows)
    imported = len(scores)
    new = INDEPENDENT["methods"]
    fresh, decisions = collect(study, roster(new, new[0]), rows, tokens, ())
    scores += fresh
    stats = study.settings["smoke"] if study.sample else DESIGN["statistics"]
    draws, seed = stats["bootstrap_draws"], DESIGN["statistics"]["bootstrap_seed"]
    if study.sample:
        # The engineering sample has no published policies to import; it checks the pipeline only.
        ranks, effects, means, factors = rank_panel(roster(new, new[0]), rows, scores, draws, seed)
        untrained = effects
    else:
        ranks, effects, means, factors = rank_panel(study, rows, scores, draws, seed)
        untrained = rank_panel(roster(list(study.methods), CONTROL), rows, scores, draws, seed)[1]
        same_published_comparison(ranks, effects)
    tables = dict(
        seed_scores=scores,
        ranking=ranks,
        paired_effects=effects,
        untrained_effects=untrained,
        case_means=means,
        conditions=factors,
        decision_time=time_rows(scores, "tier"),
    )
    return tables, decisions, imported


def is_smoke(study):
    return getattr(study, "sample", False) or study.smoke


def report(kind, study, root, *, verify_only=False, trained=False, model_run=None, methods=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    suffix = "_trained" if trained else ""
    receipt, assets = root / f"verified{suffix}.json", root / f"paper_assets{suffix}"
    names = SHIFT_TABLES if kind == "shift" else INDEPENDENT_TABLES
    if verify_only and not receipt.is_file():
        raise FileNotFoundError(f"Missing receipt: {receipt}")
    manifest = register(kind, study, produce=False)
    rows = cases(kind, study, produce=False)
    token = object_hash([manifest, digest(study.panel / "manifest.json")])
    tokens = {job: token for job in arms(kind, study, False, methods)}
    if trained:
        extra = trained_token(token, model_run)
        tokens.update({job: extra for job in arms(kind, study, True) if job[1]})
    decision = decision_for(kind, study, root, rows)
    produce = not verify_only and not receipt.exists()
    if not produce:
        saved = read(receipt)
        if set(saved["assets"]) != {n + ".csv" for n in names}:
            raise ValueError("Incomplete supplement report")
        for name, sha in saved["assets"].items():
            if digest(assets / name) != sha:
                raise ValueError(f"Changed table {name}")
    if kind == "shift":
        tables, decisions, imported = shift_tables(study, rows, decision, tokens)
    else:
        tables, decisions, imported = independent_tables(study, rows, tokens)
    if produce:
        for name in names:
            write_csv(assets / (name + ".csv"), tables[name])
        atomic_json(root / f"runtime{suffix}.json", environment())
    result = dict(
        plan=manifest["plan"],
        decision=decision,
        selection=token,
        trained=sorted({t for t in tokens.values() if t != token}),
        imported=imported,
        replayed_episodes=len(tables["seed_scores"]) - imported,
        replayed_decisions=decisions,
        tables_sha256=object_hash(tables),
        assets={n + ".csv": digest(assets / (n + ".csv")) for n in names},
        runner=digest(Path(__file__)),
    )
    if produce:
        atomic_json(receipt, result)
    elif saved != result:
        raise ValueError("Supplement tables differ from the verified report")
    return result, tables


def summary(kind, tables):
    """Printed once the report exists: the registered comparisons only."""
    lines = []
    if kind == "shift":
        for e in tables["paired_effects"]:
            lines.append(
                f"{e['tier']:10s} {e['main']} - {e['other']:22s} {100 * e['delta']:+6.2f} pp "
                f"[{100 * e['ci_low']:+.2f}, {100 * e['ci_high']:+.2f}]  {e['wins']}/{e['ties']}/{e['losses']}"
            )
    else:
        for e in tables["paired_effects"] + tables["untrained_effects"]:
            lines.append(
                f"{e['main']} - {e['other']:22s} {100 * e['delta']:+6.2f} pp "
                f"[{100 * e['ci_low']:+.2f}, {100 * e['ci_high']:+.2f}]  {e['wins']}/{e['ties']}/{e['losses']}"
            )
    return "\n".join(lines)


def publish(kind, study, root):
    if is_smoke(study):
        raise ValueError("Only the registered supplement is published")
    result, _ = report(kind, study, root, verify_only=True)
    target = TARGETS[kind]
    names = ["protocol.json", "verified.json", "runtime.json", "paper_assets"]
    if kind == "shift":
        names += ["decision.json", "panel"]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        staged.mkdir()
        for name in names:
            source = root / name
            if source.is_dir():
                shutil.copytree(source, staged / name, ignore=shutil.ignore_patterns(".lock*", "abandoned_lock_*"))
            else:
                shutil.copyfile(source, staged / name)
        shutil.copyfile(GATE_FILE, staged / "gate.json")
        files = {p.relative_to(staged).as_posix(): digest(p) for p in sorted(staged.rglob("*")) if p.is_file()}
        publication = dict(
            version=DESIGN["version"],
            panel=kind,
            study=read(root / "protocol.json")["study"],
            receipt_sha256=digest(root / "verified.json"),
            panel_manifest_sha256=digest(study.panel / "manifest.json"),
            tables_sha256=result["tables_sha256"],
            source_commit=commit,
            files=files,
        )
        atomic_json(staged / "publication.json", publication)
        if target.exists():
            old = read(target / "publication.json")
            if {k: v for k, v in old.items() if k != "source_commit"} != {
                k: v for k, v in publication.items() if k != "source_commit"
            }:
                raise ValueError("A different publication exists; use a separate destination")
            return old
        staged.rename(target)
    return publication


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("gate", "plan", "prepare", "run", "decide", "report", "verify", "publish"))
    parser.add_argument("--panel", choices=("shift", "independent"), default="shift")
    parser.add_argument("--smoke", action="store_true", help="Engineering subset in a separate directory")
    parser.add_argument("--pilot", action="store_true", help="E1: run replicate 0 of every condition only")
    parser.add_argument("--trained", action="store_true", help="E1: add the sealed formal policies")
    parser.add_argument("--model-run", type=Path, default=ROOT / "result/paired_paper")
    parser.add_argument("--output", type=Path, help="Separate supplement directory")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-minutes", type=float, default=25.0)
    parser.add_argument("--methods", nargs="+", help="Smoke runs only: a subset of the registered methods")
    args = parser.parse_args()
    if args.action == "gate":
        record = gate()
        print(json.dumps({k: record[k] for k in ("passed", "generator", "speed")}, indent=2))
        raise SystemExit(0 if record["passed"] else 1)
    if args.methods and not args.smoke:
        raise SystemExit("A method subset is for smoke runs only")
    if args.trained and args.panel != "shift":
        raise SystemExit("Trained policies join the prior-departure panel only")
    label = args.panel + ("_smoke" if args.smoke else "")
    root = (args.output or RESULTS / label).resolve()
    check_output(root, args.model_run if args.trained else None)
    study = open_study(args.panel, root, args.smoke)
    if args.action == "plan":
        print(json.dumps(study.plan(), indent=2))
        return
    with run_lock(root):
        if args.action == "prepare":
            register(args.panel, study, produce=True)
            rows = cases(args.panel, study, produce=True)
            print(f"{len(rows)} cases sealed in {study.panel}")
        elif args.action == "run":
            require_gate()
            manifest = register(args.panel, study, produce=False)
            rows = cases(args.panel, study, produce=False)
            token = object_hash([manifest, digest(study.panel / "manifest.json")])
            if args.panel == "shift" and args.pilot:
                rows = [r for r in rows if r["replicate"] == SHIFT["replicates"]["pilot_replicate"]]
            elif args.panel == "shift":
                rows = selected_rows(rows, decision_for(args.panel, study, root, rows))
            tokens = {job: token for job in arms(args.panel, study, False, args.methods)}
            if args.trained:
                extra = trained_token(token, args.model_run)
                tokens.update({job: extra for job in arms(args.panel, study, True) if job[1]})
            jobs = [(m, s, row, tokens[m, s]) for (m, s) in tokens for row in rows]
            model_run = args.model_run if args.trained else None
            outcome = evaluate(args.panel, study, args.smoke, jobs, args.workers, args.limit_minutes, model_run)
            print(json.dumps(outcome))
        elif args.action == "decide":
            if args.panel != "shift" or args.smoke:
                raise SystemExit("The replicate rule applies to the registered prior-departure panel")
            manifest = register(args.panel, study, produce=False)
            rows = cases(args.panel, study, produce=False)
            token = object_hash([manifest, digest(study.panel / "manifest.json")])
            print(json.dumps(decide(study, rows, token), indent=2))
        elif args.action in ("report", "verify"):
            result, tables = report(
                args.panel,
                study,
                root,
                verify_only=args.action == "verify",
                trained=args.trained,
                model_run=args.model_run,
                methods=args.methods,
            )
            print(json.dumps({k: v for k, v in result.items() if k != "assets"}, indent=2))
            print(summary(args.panel, tables))
        else:
            print(json.dumps(publish(args.panel, study, root), indent=2)[:2000])


if __name__ == "__main__":
    main()
