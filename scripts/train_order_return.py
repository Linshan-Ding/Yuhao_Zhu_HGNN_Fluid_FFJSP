"""Fixed-shop policy iteration using PPO returns measured against a common causal continuation."""

import argparse
import os
import time
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import torch
from _bootstrap import ROOT
from build_tree_corpus import population_shop
from dispatch_experience_tree import ExperienceTree, tree_episode
from dispatch_return_credit import ReferenceContinuation
from order_return_menus import HistoryMenus
from order_return_population import TestedPopulation
from order_return_ppo import CreditedRollout, update_policy
from order_return_projection import closest_witness, population_geometry, project
from train_drl_epochs import ANCHOR, CASE, light, read, round_path
from train_tree_policy import retain_witness, seal_tree
from tree_policy_learning import portfolio_utility

from agent.return_advantage import DispatchAdvantageActor
from agent.return_advantage_features import pack
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from result.provenance import source_hash
from result.storage import (
    atomic_json,
    atomic_torch_save,
    digest,
    object_hash,
    run_lock,
    state_hash,
)


def assign(shop, cfg, menus, rows, traces, origin):
    reference = ReferenceContinuation(shop, cfg, menus)
    evidence, rollouts = [], []
    for row, trace in zip(rows, traces, strict=True):
        result = reference.trace(row["actions"])
        if result.completed != row["completed"] or result.replay_steps != row["steps"]:
            raise ValueError("The on-policy path did not reproduce under independent return assignment")
        rollouts.append(CreditedRollout(origin, shop.order_count, trace, result))
        evidence.append(dict(trajectory=object_hash(row["actions"]), **asdict(result)))
    return rollouts, {"reference_steps": reference.reference_steps, "paths": evidence}


def additional_steps(counts, population_steps):
    return population_steps + sum(
        counts[k]
        for k in (
            "generated_actor_steps",
            "reference_steps",
            "counterfactual_suffix_steps",
            "credit_replay_steps",
            "prospective_steps",
        )
    )


def train_policy(run, identity, seed, stop_at=None):
    spec = identity["spec"]
    if (
        seed not in (1, 2, 3)
        or spec["epochs"] != config()["instance_study"]["epochs"]
        or spec["epochs"] != 1500
    ):
        raise ValueError("A training job must use a registered seed and the full formal epoch count")
    with run_lock(run):
        if (run / "complete.json").is_file():
            seal = read(run / "complete.json")
            required = {
                "training_population.json",
                "checkpoint_initial.pt",
                "checkpoint_last.pt",
                "checkpoint_final.pt",
                "resource_final.json",
                "epochs.csv",
                "updates.csv",
                *(f"batches/{i:04}.json" for i in range(1, spec["epochs"] // spec["episodes_per_batch"] + 1)),
            }
            if (
                seal["identity"] != object_hash(identity)
                or seal["seed"] != seed
                or seal["epoch"] != spec["epochs"]
                or set(seal["files"]) != required
                or any(digest(run / f) != h for f, h in seal["files"].items())
            ):
                raise ValueError("The sealed training run is damaged")
            return
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(seed)
        rng = np.random.default_rng(np.random.SeedSequence([43709311, seed]))
        cfg = environment_config(config())
        fixed = load_instance_csv(ANCHOR, tier="training", instance_id=CASE)
        incumbent = DispatchAdvantageActor(spec).eval()
        learner = deepcopy(incumbent)
        optimizer = torch.optim.AdamW(
            [p for p in learner.parameters() if p.requires_grad], lr=spec["learning_rate"], weight_decay=0.01
        )
        fixed_menus = HistoryMenus(spec)
        portfolio = TestedPopulation(spec, seed, cfg)
        tree, bank = ExperienceTree(), {}
        start = time.monotonic()
        portfolio.retain(incumbent, portfolio.evaluate(incumbent))
        start_eta = np.asarray([v["eta"] for v in portfolio.retained])
        geometry = population_geometry(incumbent, portfolio.retained, spec)
        initial = {
            "shops": [
                {
                    "orders": s.order_count,
                    "catalog": object_hash(s.proc_times),
                    "stream": object_hash([s.order_product, s.arrival_times, s.due_dates]),
                }
                for s in portfolio.shops
            ],
            "initial": portfolio.summarize(portfolio.retained),
            "population": portfolio.identity,
        }
        last = run / "checkpoint_last.pt"
        counts = {
            "steps": 0,
            "generated_actor_steps": 0,
            "reference_steps": 0,
            "counterfactual_suffix_steps": 0,
            "credit_replay_steps": 0,
            "generated_native_steps": 0,
            "prospective_steps": 0,
            "prospective_native_steps": 0,
        }
        current = None
        epoch = batch = accepted = 0
        utility = carried_native = 0
        elapsed = time.monotonic() - start
        if last.is_file():
            cp = torch.load(last, map_location="cpu", weights_only=False)
            if (
                cp["identity"] != object_hash(identity)
                or cp["seed"] != seed
                or cp["initial"] != object_hash(initial)
                or read(run / "training_population.json") != initial
            ):
                raise ValueError("Recovery does not reproduce the registered initial population")
            incumbent.load_state_dict(cp["model"])
            learner.load_state_dict(cp["learner"])
            optimizer.load_state_dict(cp["optimizer"])
            tree, bank = cp["tree"], cp["bank"]
            epoch, batch, accepted, current, utility, elapsed, counts = [
                cp[k] for k in ("epoch", "batch", "accepted", "current", "utility", "seconds", "counts")
            ]
            portfolio.restore(cp["cache"])
            portfolio.retain(incumbent, portfolio.evaluate(incumbent))
            if portfolio.summarize(portfolio.retained) != cp["portfolio"]:
                raise ValueError("The restored final incumbent has different whole-shop outcomes")
            atomic_json(
                run / f"recovery_at_{epoch:04}.json",
                {
                    "epoch": epoch,
                    "checkpoint": digest(last),
                    "regenerated_population": object_hash(initial),
                    "replayed_steps": portfolio.actual_steps,
                    "replayed_native": sum(m.native_work for m in portfolio.menus),
                },
            )
            portfolio.actual_steps = cp["population_steps"]
            portfolio.reused = cp["population_reused"]
            portfolio.parameter_hits = cp["cache"]["body"]["parameter_hits"]
            portfolio.rehydration_steps = cp["cache"]["body"]["rehydration_steps"]
            carried_native = cp["fixed_population_native"]
            for menus in portfolio.menus:
                menus.native_work = 0
            torch.set_rng_state(cp["torch_rng"])
            rng.bit_generator.state = cp["rng"]
        else:
            atomic_json(run / "training_population.json", initial)
            atomic_torch_save(light(incumbent, seed, 0, identity), run / "checkpoint_initial.pt")
        while epoch < spec["epochs"] and (stop_at is None or batch < stop_at):
            tick = time.monotonic()
            before = state_hash(incumbent.state_dict())
            rows, ppo_traces, proposals = [], [], []
            temperature = 0.96 - 0.30 * epoch / spec["epochs"]
            epsilon = 0.075 - 0.050 * epoch / spec["epochs"]
            actor_cache, incumbent_cache = {}, {}

            def fixed_episode(
                model,
                cache,
                mode,
                role,
                actions=(),
                trace=None,
                *,
                sampling_temperature=temperature,
                sampling_epsilon=epsilon,
                batch_rows=rows,
            ):
                result, path = tree_episode(
                    model,
                    fixed,
                    cfg,
                    fixed_menus,
                    tree,
                    rng,
                    cache,
                    mode,
                    actions,
                    packer=pack,
                    ppo_trace=trace,
                    temperature=sampling_temperature,
                    epsilon=sampling_epsilon,
                    role=role,
                )
                batch_rows.append(result)
                retain_witness(bank, result, path, spec["witnesses"])
                return result

            for _ in range(3):
                trace = []
                fixed_episode(learner, actor_cache, "ppo", "on_policy_ppo", trace=trace)
                ppo_traces.append(trace)
            for mode in ("explore", "prefix", "explore", "prefix", "best"):
                maximum = max(w["reward"] for w in bank.values())
                pool = [w for w in bank.values() if w["reward"] >= maximum - 1]
                route = pool[int(rng.integers(len(pool)))]["actions"]
                fixed_episode(incumbent, incumbent_cache, mode, "tree_" + mode, route)
            deployment = fixed_episode(incumbent, incumbent_cache, "greedy", "greedy_reference")
            if current is not None and deployment["completed"] != current:
                raise ValueError("The deployed policy changed between training batches")
            current = deployment["completed"]
            best, edits, gap = closest_witness(incumbent, bank)
            # Commit all three independent action traces before computing their counterfactual rewards.
            domain = spec["generated_ppo_domain"] + 7919 * seed
            shop = population_shop(domain, batch)
            generated, gtraces = [], []
            menus, transpositions, cache = HistoryMenus(spec), ExperienceTree(), {}
            for _ in range(3):
                trace = []
                row, _ = tree_episode(
                    learner,
                    shop,
                    cfg,
                    menus,
                    transpositions,
                    rng,
                    cache,
                    "ppo",
                    packer=pack,
                    ppo_trace=trace,
                    temperature=temperature,
                    epsilon=epsilon,
                    role="generated_ppo",
                )
                generated.append(row)
                gtraces.append(trace)
            measured, anchor_credit = assign(fixed, cfg, fixed_menus, rows[:3], ppo_traces, "fixed")
            fresh, pop_credit = assign(shop, cfg, menus, generated, gtraces, "generated")
            metrics = update_policy(
                learner, optimizer, [*measured, *fresh], best["path"], spec, rng, temperature, epsilon
            )
            validation_domain = spec["prospective_domain"] + 7499 * seed
            validation_shop = population_shop(validation_domain, batch)
            validation = TestedPopulation(spec, seed, cfg, [validation_shop])
            for j, role in enumerate(("persistent_ppo", "tree_projection", "ppo_tree_projection")):
                candidate = deepcopy(incumbent if j == 1 else learner)
                projection = project(candidate, best["path"], geometry, spec) if j else None
                result = fixed_episode(candidate, {}, "greedy", role)
                old, observed = current, result["completed"]
                tested = score = paired = None
                take = False
                if observed >= current:
                    tested = portfolio.evaluate(candidate)
                    score = portfolio_utility(tested, start_eta)
                    fixed_gain = observed > current
                    admissible = (
                        score >= -spec["fixed_gain_allowance"] if fixed_gain else score >= utility - 1e-10
                    )
                    if admissible:
                        prospective, paired = validation.pair(incumbent, candidate)
                        measured_gain = fixed_gain or score > utility + 1e-10
                        take = paired["gain"] >= 0 if measured_gain else paired["gain"] > 0
                        if take:
                            validation.retain(candidate, prospective)
                if take:
                    incumbent.load_state_dict(candidate.state_dict())
                    portfolio.retain(incumbent, tested)
                    current, utility = observed, score
                    accepted += 1
                proposals.append(
                    {
                        "role": role,
                        "observed": observed,
                        "previous": old,
                        "accepted": take,
                        "retained": current,
                        "utility": score,
                        "retained_utility": utility,
                        "portfolio": portfolio.summarize(tested) if tested is not None else None,
                        "prospective": paired,
                        "witness": best["trace"] if j else None,
                        "witness_orders": best["reward"] if j else None,
                        "projection": projection,
                        "candidate_sha": state_hash(candidate.state_dict()),
                        "retained_sha": state_hash(incumbent.state_dict()),
                    }
                )
            for row in rows:
                epoch += 1
                row["epoch"] = epoch
                counts["steps"] += row["steps"]
            counts["generated_actor_steps"] += sum(r["steps"] for r in generated)
            counts["generated_native_steps"] += menus.native_work
            counts["prospective_steps"] += validation.actual_steps
            validation_native = sum(m.native_work for m in validation.menus)
            counts["prospective_native_steps"] += validation_native
            for collection in (anchor_credit, pop_credit):
                counts["reference_steps"] += collection["reference_steps"]
                counts["counterfactual_suffix_steps"] += sum(r["suffix_steps"] for r in collection["paths"])
                counts["credit_replay_steps"] += sum(r["replay_steps"] for r in collection["paths"])
            elapsed += time.monotonic() - tick
            batch += 1
            static_native = (
                carried_native + fixed_menus.native_work + sum(m.native_work for m in portfolio.menus)
            )
            auxiliary = additional_steps(counts, portfolio.actual_steps)
            update = dict(
                **metrics,
                **counts,
                epoch=epoch,
                batch=batch,
                seconds=elapsed,
                imagined_steps=auxiliary,
                starting_sha=before,
                incumbent_orders=current,
                accepted_policies=accepted,
                tree_nodes=len(tree.nodes),
                tree_joins=tree.joins,
                observed_tree_episodes=tree.rollouts,
                witness_orders=best["reward"],
                witness_current_changes=edits,
                witness_logit_gap=gap,
                portfolio_utility=utility,
                extra_whole_shop_steps=portfolio.actual_steps,
                unchanged_population_paths=portfolio.reused,
                cached_proposals=portfolio.parameter_hits,
                restored_population_steps=portfolio.rehydration_steps,
                native_steps=static_native
                + counts["generated_native_steps"]
                + counts["prospective_native_steps"],
            )
            atomic_json(
                run / "batches" / f"{batch:04}.json",
                {
                    "rows": rows,
                    "proposals": proposals,
                    "update": update,
                    "challenge": None,
                    "fixed_credits": anchor_credit,
                    "generated": {
                        "domain": domain,
                        "index": batch - 1,
                        "orders": shop.order_count,
                        "catalog": object_hash(shop.proc_times),
                        "stream": object_hash([shop.order_product, shop.arrival_times, shop.due_dates]),
                        "rows": generated,
                        "credits": pop_credit,
                    },
                    "prospective": {
                        "domain": validation_domain,
                        "index": batch - 1,
                        "orders": validation_shop.order_count,
                        "catalog": object_hash(validation_shop.proc_times),
                        "stream": object_hash(
                            [
                                validation_shop.order_product,
                                validation_shop.arrival_times,
                                validation_shop.due_dates,
                            ]
                        ),
                        "actual_steps": validation.actual_steps,
                        "reused_paths": validation.reused,
                        "native_steps": validation_native,
                        "parameter_hits": validation.parameter_hits,
                        "rehydration_steps": validation.rehydration_steps,
                        "observed_paths": validation.paths[0],
                    },
                },
            )
            atomic_torch_save(
                {
                    "identity": object_hash(identity),
                    "seed": seed,
                    "model": incumbent.state_dict(),
                    "learner": learner.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "batch": batch,
                    "seconds": elapsed,
                    "accepted": accepted,
                    "current": current,
                    "utility": utility,
                    "tree": tree,
                    "bank": bank,
                    "counts": counts,
                    "initial": object_hash(initial),
                    "cache": portfolio.checkpoint(),
                    "portfolio": portfolio.summarize(portfolio.retained),
                    "population_steps": portfolio.actual_steps,
                    "population_reused": portfolio.reused,
                    "fixed_population_native": static_native,
                    "rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                },
                last,
            )
            atomic_json(
                run / "progress.json",
                {
                    "epoch": epoch,
                    "batch": batch,
                    "steps": counts["steps"],
                    "incumbent": current,
                    "observed_best": max(w["reward"] for w in bank.values()),
                    "portfolio_gain": utility,
                    "accepted": accepted,
                    "tree_nodes": len(tree.nodes),
                    "seconds": elapsed,
                    "pid": os.getpid(),
                },
            )
            if batch % 10 == 0:
                print(
                    f"Seed {seed} completed {epoch} fixed epochs, retained {current}, population {utility:+.5f}",
                    flush=True,
                )
        if epoch == spec["epochs"]:
            seal_tree(
                run,
                identity,
                incumbent,
                seed,
                counts["steps"],
                additional_steps(counts, portfolio.actual_steps),
            )


def freeze(number):
    root = round_path(number)
    spec = read(ROOT / f"configs/drl_rounds/r{number:02}.json")
    if (
        spec["architecture"] != "reference_advantage"
        or spec["round"] != number
        or spec["epochs"] != config()["instance_study"]["epochs"]
        or spec["epochs"] != 1500
        or spec["episodes_per_batch"] != 12
        or spec["portfolio_worlds"] != 36
    ):
        raise ValueError("Unexpected full-epoch research specification")
    # Several encoders share physical simulation kernels from earlier candidates. Include
    # the previously sealed dependencies while distinguishing them from data used for fitting.
    files = read(round_path(12) / "freeze.json")["files"].copy()
    for name in spec["additional_sources"]:
        files[name] = digest(ROOT / name)
    identity = {
        "spec": spec,
        "files": files,
        "seeds": [1, 2, 3],
        "environment": source_hash(),
        "training_case": digest(ANCHOR),
    }
    with run_lock(root):
        marker = root / "freeze.json"
        if marker.is_file() and read(marker) != identity:
            raise ValueError("An incompatible candidate already occupies this round")
        for name, checksum in files.items():
            original, archive = ROOT / name, root / "source" / name
            if digest(original) != checksum or (archive.exists() and digest(archive) != checksum):
                raise ValueError(f"Changed training input {name}")
            if not archive.exists():
                archive.parent.mkdir(parents=True, exist_ok=True)
                archive.write_bytes(original.read_bytes())
        if not marker.exists():
            atomic_json(marker, identity)
    return identity


def train(number, seed):
    root = round_path(number)
    identity = read(root / "freeze.json")
    if (
        identity["spec"]["round"] != number
        or identity["spec"]["architecture"] != "reference_advantage"
        or seed not in identity["seeds"]
        or digest(ANCHOR) != identity["training_case"]
        or source_hash() != identity["environment"]
        or any(digest(ROOT / name) != h for name, h in identity["files"].items())
    ):
        raise ValueError("The registered learning program, fixed case or parameter specification changed")
    train_policy(root / f"seed{seed}", identity, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "train"))
    parser.add_argument("--round", type=int, default=13)
    parser.add_argument("--seed", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.action == "freeze":
        ident = freeze(args.round)
        print(f"Frozen round {args.round} with {len(ident['files'])} sources", flush=True)
    else:
        if args.seed is None:
            parser.error("Training requires a seed")
        train(args.round, args.seed)


if __name__ == "__main__":
    main()
