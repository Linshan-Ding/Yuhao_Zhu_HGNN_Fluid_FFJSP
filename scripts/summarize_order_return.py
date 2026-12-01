"""Reconcile real and counterfactual work and plot the returns used by the order-level actor."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from _bootstrap import ROOT
from train_drl_epochs import ANCHOR, STUDY, read, round_path
from verify_order_return_training import verify_batch, verify_proposals

from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from result.storage import atomic_json, digest, write_csv


def group_outcome(group, orders):
    paths = group["paths"]
    gains = [p["completed"] - p["reference_completed"] for p in paths]
    choices = [c for p in paths for c in p["decisions"]]
    arrived = sum(c["arrived_gain"] for c in choices)
    future = sum(c["future_gain"] for c in choices)
    if len(paths) != 3 or arrived + future != sum(gains):
        raise ValueError("The credited order cohorts do not recover the three complete returns")
    return {
        "relative_pp": 100 * sum(gains) / (len(paths) * orders),
        "arrived_net": arrived,
        "future_net": future,
        "changed_actions": len(choices),
        "beneficial": sum(c["arrived_gain"] + c["future_gain"] > 0 for c in choices),
        "costly": sum(c["arrived_gain"] + c["future_gain"] < 0 for c in choices),
        "opposing_cohorts": sum(c["arrived_gain"] * c["future_gain"] < 0 for c in choices),
    }


def export(number, dest, *, physical=False):
    root = round_path(number)
    identity = read(root / "freeze.json")
    spec = identity["spec"]
    if spec["architecture"] != "reference_advantage":
        raise ValueError("This diagnostic requires training with order-level counterfactual returns")
    dest.mkdir(parents=True, exist_ok=True)
    fixed = load_instance_csv(ANCHOR)
    cfg = environment_config(config()) if physical else None
    all_rows, jobs = [], []
    for seed in identity["seeds"]:
        run = root / f"seed{seed}"
        if not (run / "progress.json").is_file():
            continue
        epoch = read(run / "progress.json")["epoch"]
        if epoch < 12 or epoch % 12 or epoch > spec["epochs"]:
            raise ValueError("Only complete committed batches can be reported")
        population = read(run / "training_population.json")
        initial = np.array([r["eta"] for r in population["initial"]])
        counters, files, unique_shops, prospective_played = {}, {}, set(), set()
        tested = paired = primary_optimizer_steps = 0
        prior = None
        for batch in range(1, epoch // 12 + 1):
            file = run / "batches" / f"{batch:04}.json"
            record = read(file)
            files[file.name] = digest(file)
            update = record["update"]
            if (update["batch"], update["epoch"]) != (batch, 12 * batch):
                raise ValueError("A committed training batch is misplaced")
            prior = verify_proposals(record, prior, initial, spec, seed, cfg)
            counts = verify_batch(record, spec, seed, fixed, cfg)
            counts["prospective_steps"] = record["prospective"]["actual_steps"]
            for key, value in counts.items():
                counters[key] = counters.get(key, 0) + value
                if counters[key] != update[key]:
                    raise ValueError(f"Committed training work disagrees for {key}")
            if sum(counters.values()) + update["extra_whole_shop_steps"] != update["imagined_steps"]:
                raise ValueError("The aggregate additional scheduling calls differ")
            local = group_outcome(record["fixed_credits"], fixed.order_count)
            generated = record["generated"]
            other = group_outcome(generated["credits"], generated["orders"])
            unique_shops.add(generated["stream"])
            prospective = record["prospective"]
            proposals = record["proposals"]
            if prospective["observed_paths"]:
                prospective_played.add(prospective["stream"])
            tested += sum(p["portfolio"] is not None for p in proposals)
            paired += sum(p["prospective"] is not None for p in proposals)
            primary_optimizer_steps += update["optimizer_steps"]
            all_rows.append(
                {
                    "seed": seed,
                    "epoch": 12 * batch,
                    "generated_orders": generated["orders"],
                    **{f"fixed_{k}": v for k, v in local.items()},
                    **{f"generated_{k}": v for k, v in other.items()},
                    "cohort_loss": update["cross_shop_loss"],
                    "proposed_updates": len(proposals),
                    "accepted": sum(p["accepted"] for p in proposals),
                    "prospectively_tested": sum(p["prospective"] is not None for p in proposals),
                    "fixed_greedy_on_time": update["incumbent_orders"],
                }
            )
        if len(unique_shops) != epoch // 12 or len(initial) != spec["portfolio_worlds"]:
            raise ValueError("The auxiliary training shops disagree with their declared design")
        seal = run / "complete.json"
        if seal.exists():
            complete = read(seal)
            if (epoch, update["steps"], primary_optimizer_steps, update["imagined_steps"]) != (
                complete["epoch"],
                complete["steps"],
                complete["optimizer_steps"],
                complete["imagined_steps"],
            ) or any(complete["files"][f"batches/{n}"] != h for n, h in files.items()):
                raise ValueError("The reported costs differ from the final training seal")
        recoveries = [read(f) for f in run.glob("recovery_at_*.json")]
        jobs.append(
            {
                "seed": seed,
                "fixed_complete_epochs": epoch,
                "fixed_step_calls": update["steps"],
                "generated_ppo_shops": len(unique_shops),
                "generated_ppo_episodes": 3 * len(unique_shops),
                "static_proposal_shops": len(initial),
                "prospective_training_shops_actually_played": len(prospective_played),
                "static_proposal_evaluations": tested,
                "prospective_proposal_pairs": paired,
                "accepted_policies": update["accepted_policies"],
                "online_optimizer_steps": primary_optimizer_steps,
                "static_proposal_steps": update["extra_whole_shop_steps"],
                **counters,
                "additional_step_calls": update["imagined_steps"],
                "metered_native_steps": update["native_steps"],
                "recovery_extra_step_calls": sum(r["replayed_steps"] for r in recoveries),
                "recovery_extra_native_steps": sum(r["replayed_native"] for r in recoveries),
                "elapsed_seconds": update["seconds"],
                "complete": seal.exists(),
                "batch_hashes": files,
            }
        )
    if not all_rows:
        raise ValueError("No complete PPO batch has been committed yet")
    write_csv(dest / "order_return_batches.csv", all_rows)
    evidence = {
        "round": number,
        "freeze": digest(root / "freeze.json"),
        "seed_runs": jobs,
        "shared_demand_prior_training_shops": read(
            ROOT / "configs/drl_rounds/assets/causal_six_population.json"
        )["training_shops"],
        "sampled_ppo_and_prospective_paths_replayed_for_this_export": physical,
        "units": "Step calls advance the actual scheduling environment. Native counts are instrumented hypothetical planning steps. Regenerated training shops and physical trajectory checks are accounted for separately.",
    }
    atomic_json(dest / "order_return_compute.json", evidence)
    plot(all_rows, number, dest)
    return evidence


def plot(rows, number, dest):
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.1), sharex=True, layout="constrained")
    colors = ("#236784", "#bc5b39", "#318064")
    metrics = (
        ("fixed_relative_pp", "Fixed CS24 · sampled PPO gain", "Gain over reference (pp)"),
        ("generated_relative_pp", "Generated shops · sampled PPO gain", "Gain over reference (pp)"),
        ("cohort_loss", "Error in the two order-return heads", "Training loss"),
        ("prospectively_tested", "Proposals checked on a fresh shop", "Checks per batch (of 3)"),
    )
    for ax, (field, title, label) in zip(axes.flat, metrics, strict=True):
        for seed, color in enumerate(colors, 1):
            group = [r for r in rows if r["seed"] == seed]
            if not group:
                continue
            x = [r["epoch"] for r in group]
            values = [r[field] for r in group]
            y = [np.mean(values[max(0, i - 17) : i + 1]) for i in range(len(values))]
            ax.plot(x, y, color=color, lw=1.5, label=f"Seed {seed}", marker="." if len(group) < 3 else None)
        if field.endswith("_pp"):
            ax.axhline(0, ls=":", color="#45454a", lw=0.9)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel(label, fontsize=9)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Completed fixed-shop training epochs")
    end = max(r["epoch"] for r in rows)
    axes[1, 0].set_xlim(0, max(24, end) * 1.015)
    if end <= 96:
        axes[1, 0].set_xticks(range(0, max(24, end) + 1, 12))
    axes[1, 1].set_ylim(-0.08, 3.08)
    axes[0, 0].legend(frameon=False, fontsize=8, ncols=3)
    fig.suptitle(f"Round {number} · order-level PPO training, trailing 18 batch means", fontsize=12)
    fig.savefig(dest / "order_return_training.png", dpi=155)
    fig.savefig(dest / "order_return_training.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, default=13)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    outcome = export(args.round, STUDY / "progress" / f"r{args.round:02}", physical=args.replay)
    print([(r["seed"], r["fixed_complete_epochs"], r["additional_step_calls"]) for r in outcome["seed_runs"]])
