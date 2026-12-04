"""Evaluate the fixed action-head ablation, paired with the published or independent panel."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

from _bootstrap import ROOT

# isort: split
import numpy as np
import torch
from fixed_head_design import (
    CONTROL,
    MAIN,
    Supplement,
    archived_scores,
    checked_cases,
    protocol,
)
from paper_study.design import Study, read
from paper_study.evaluation import (
    checked_record,
    common_states,
    episode_record,
    policy_action,
    shop_for,
    write_record,
)
from paper_study.reporting import rank_panel
from paper_study.training import load_model
from replay_paired_trajectories import replay_episode

from agent.fixed_posterior_head import FixedPosteriorHead
from configs.experiment import config, environment_config
from result.acceptance import verify_files
from result.provenance import runtime_info
from result.storage import atomic_json, digest, object_hash, run_lock, write_csv

TABLES = (
    "seed_scores",
    "ranking",
    "paired_effects",
    "case_means",
    "conditions",
    "latency_samples",
)
ASSETS = [name + ".csv" for name in TABLES] + [
    "fixed_head_effect.svg",
    "fixed_head_effect.png",
]


def measure(study, token, models, produce):
    path = study.root / "timing.json"
    states = common_states(study)
    settings = study.settings["timing"]
    repeats = range(1, settings["repeats"] + 1)
    if produce and not path.exists():
        rows = []
        for (method, seed), (actor, family) in models.items():
            for case, step, state in states:
                for _ in range(settings["warmup"]):
                    expected = policy_action(actor, family, state)
                for repeat in repeats:
                    start = perf_counter_ns()
                    action = policy_action(actor, family, state)
                    elapsed = perf_counter_ns() - start
                    if action != expected:
                        raise ValueError(
                            "A deterministic policy changed its action during timing"
                        )
                    rows.append(
                        {
                            "method": method,
                            "seed": seed,
                            "case": case,
                            "step": step,
                            "repeat": repeat,
                            "milliseconds": elapsed / 1e6,
                        }
                    )
        runtime = runtime_info()
        write_record(
            path,
            token,
            {
                "runtime": {
                    k: runtime[k]
                    for k in (
                        "os",
                        "cpu",
                        "logical_cpus",
                        "python",
                        "packages",
                        "torch_threads",
                    )
                },
                "samples": rows,
            },
        )
    data = checked_record(path, token)
    keys = [
        (m, s, c, t, r)
        for m, s in study.new_jobs()
        for c, t, _ in states
        for r in repeats
    ]
    actual = [
        (r["method"], r["seed"], r["case"], r["step"], r["repeat"])
        for r in data["samples"]
    ]
    if actual != keys or any(
        not np.isfinite(r["milliseconds"]) or r["milliseconds"] <= 0
        for r in data["samples"]
    ):
        raise ValueError("Incomplete or invalid common-state timing samples")
    return data["samples"]


def plot_effect(study, effects, folder):
    from matplotlib import pyplot as plt

    rows = [r for r in effects if r["other"] == CONTROL]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.2, 1.8 + 0.59 * len(rows)), layout="constrained")
    ax.axvline(0, color="0.5", lw=1, ls="--")
    ax.hlines(
        y,
        [100 * r["ci_low"] for r in rows],
        [100 * r["ci_high"] for r in rows],
        color="#166679",
        lw=2.4,
    )
    ax.scatter([100 * r["delta"] for r in rows], y, s=34, color="#166679")
    ax.set_yticks(y, [f"{r['tier']}  (n={r['cases']})" for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel(
        "On-time rate difference (percentage points)\nPositive favours paired PPO"
    )
    scope = (
        "Engineering sample"
        if study.sample
        else study.panel_name.capitalize() + " panel"
    )
    ax.set_title(scope + " · Paired PPO minus fixed posterior head", loc="left")
    for ext in ("png", "svg"):
        fig.savefig(folder / f"fixed_head_effect.{ext}", dpi=180)
    plt.close(fig)


def execute(study, model_study, *, verify_only=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = study.root.resolve()
    protected = (
        ROOT / "docs",
        ROOT / "data",
        ROOT / ".git",
        ROOT / "result/paired_paper",
        model_study.root.resolve(),
    )
    if any(root.is_relative_to(p) or p.is_relative_to(root) for p in protected):
        raise ValueError("Choose a separate supplement output directory")
    registered, receipt, assets = (
        root / "protocol.json",
        root / "verified.json",
        root / "paper_assets",
    )
    if verify_only and not receipt.is_file():
        raise FileNotFoundError(f"Missing supplement receipt: {receipt}")
    with run_lock(root):
        manifest = protocol(study, model_study)
        if registered.exists():
            if read(registered) != manifest:
                raise ValueError(
                    "Different supplement protocol, inputs or models in this output directory"
                )
        else:
            if any(
                p.name != ".lock" and not p.name.startswith("abandoned_lock_")
                for p in root.iterdir()
            ):
                raise ValueError(
                    "Choose an empty output directory for a new supplement"
                )
            atomic_json(registered, manifest)
        produce = not verify_only and not receipt.exists()
        if not produce:
            saved = read(receipt)
            if set(saved["assets"]) != set(ASSETS):
                raise ValueError("Incomplete supplement report")
            verify_files(assets, saved["assets"])
        cases = checked_cases(study, produce)
        token = object_hash([manifest, digest(study.panel / "manifest.json")])
        scores = archived_scores(cases) if study.panel_name == "published" else []
        archived = len(scores)
        models = {}
        settings = environment_config(config())
        replayed_steps = 0
        for method, seed in study.new_jobs():
            model = None
            if produce:
                model = (
                    (FixedPosteriorHead(study.spec(MAIN)), "design")
                    if method == CONTROL
                    else load_model(model_study, method, seed, manifest["study"])
                )
                models[method, seed] = model
            for i, row in enumerate(cases, 1):
                data = episode_record(study, method, seed, row, token, model)
                score = dict(data["score"])
                replayed_steps += replay_episode(
                    shop_for(study, row), settings, data["trace"], score
                )
                del score["fulfilled"]
                scores.append(
                    dict(
                        method=method,
                        seed=seed,
                        case=row["case"],
                        tier=row["tier"],
                        cell=row["cell"],
                        **score,
                    )
                )
                if produce and (i % 10 == 0 or i == len(cases)):
                    print(
                        f"{method}/s{seed}  {i}/{len(cases)} cases replayed", flush=True
                    )
        timing = measure(study, token, models, produce)
        stats = study.settings["smoke"] if study.sample else study.settings
        ranks, effects, means, conditions = rank_panel(
            study,
            cases,
            scores,
            stats["bootstrap_draws"],
            study.settings["bootstrap_seed"],
        )
        tables = dict(
            zip(
                TABLES, (scores, ranks, effects, means, conditions, timing), strict=True
            )
        )
        if produce:
            for name, rows in tables.items():
                write_csv(assets / (name + ".csv"), rows)
            plot_effect(study, effects, assets)
        result = dict(
            **manifest["plan"],
            selection=token,
            imported=archived,
            replayed_episodes=len(scores) - archived,
            replayed_decisions=replayed_steps,
            timing_samples=len(timing),
            timing_sha256=digest(root / "timing.json"),
            tables_sha256=object_hash(tables),
            assets={name: digest(assets / name) for name in ASSETS},
        )
        if produce:
            atomic_json(receipt, result)
        elif saved != result:
            raise ValueError("Supplement evidence differs from the verified report")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "verify"))
    parser.add_argument(
        "--panel", choices=("published", "independent"), default="published"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Use a fixed engineering subset"
    )
    parser.add_argument("--output", type=Path, help="Separate supplement run directory")
    parser.add_argument(
        "--model-run",
        type=Path,
        default=ROOT / "result/paired_paper",
        help="Original formal training output for the independent comparison",
    )
    args = parser.parse_args()
    label = args.panel + ("_smoke" if args.smoke else "")
    output = args.output or ROOT / "result/fixed_head_ablation" / label
    study = Supplement(output.resolve(), panel_name=args.panel, sample=args.smoke)
    result = (
        study.plan()
        if args.action == "plan"
        else execute(
            study, Study(args.model_run.resolve()), verify_only=args.action == "verify"
        )
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
