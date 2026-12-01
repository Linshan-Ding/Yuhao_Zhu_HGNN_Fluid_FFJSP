"""Train the published PPO formulation and independently train each of its controls."""

from copy import deepcopy
import json
from time import perf_counter

import numpy as np
import torch

from agent.model import Policy
from agent.paired_dispatch import PairedDispatchActor, base_frame
from build_tree_corpus import population_shop
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from experience_graph_learning import rollout, step
from paper_study.design import FIXED, checked_freeze, read
from resource_price_learning import PriceReturns, improve_price
from result.acceptance import verify_files, verify_job
from result.evaluation import load_policy
from result.storage import (
    atomic_json,
    atomic_torch_save,
    digest,
    replace_file,
    run_lock,
    state_hash,
    write_csv,
)
from scripts.pipeline import worker as train_control
from train_paired_dispatch import PosteriorGraph, Reference
from train_resource_prices import stream_hash


def candidate_dir(study, method, seed):
    return study.root / "training" / method / f"s{seed}"


def run_batch(actor, optimizer, corpus, spec, shop, settings, graph, reference, rng, seed, index):
    temperature, epsilon = 0.85 - 0.35 * index / 124, 0.065 - 0.05 * index / 124
    cache, fixed_samples, fixed = {}, [], []
    for _ in range(8):
        row, samples = rollout(
            actor, shop, settings, graph, cache, rng, temperature, epsilon, "on_policy_ppo"
        )
        fixed.append(row)
        fixed_samples.extend(samples)
    _, witness, policy = graph.solve()
    fixed.append(
        rollout(
            actor,
            shop,
            settings,
            graph,
            cache,
            rng,
            temperature,
            epsilon,
            "branch_explore",
            witness,
            policy,
        )[0]
    )
    goal, witness, _ = graph.solve()
    fixed.append(
        rollout(actor, shop, settings, graph, cache, rng, temperature, epsilon, "witness_replay", witness)[
            0
        ]
    )
    if fixed[-1]["completed"] != goal:
        raise ValueError("Infeasible scheduling witness in fixed-shop training")
    fixed.append(
        rollout(actor, shop, settings, graph, cache, rng, temperature, epsilon, "greedy_before")[0]
    )

    generated = population_shop(spec["generated_domain"] + 101 * seed, index)
    proxy, gen_cache = PosteriorGraph(spec), {}
    baseline = rollout(reference, generated, settings, proxy, {}, rng, 1.0, 0.0, "paired_reference")[0]
    paired, extras = [], []
    for _ in range(2):
        row, trace = rollout(
            actor, generated, settings, proxy, gen_cache, rng, temperature, epsilon, "on_policy_ppo"
        )
        paired.append((trace, (row["completed"] - baseline["completed"]) / np.sqrt(row["orders"])))
        extras.append(row)
    metrics = improve_price(
        actor, optimizer, corpus, graph, witness, fixed_samples, paired, rng, spec, temperature, epsilon
    )
    fixed.append(rollout(actor, shop, settings, graph, {}, rng, temperature, epsilon, "greedy_after")[0])
    for j, row in enumerate(fixed, start=1 + 12 * index):
        row["epoch"] = j
    return dict(
        rows=fixed,
        generated=extras + [baseline],
        generated_stream=stream_hash(generated),
        calibration=[],
        update=dict(
            **metrics,
            epoch=12 * (index + 1),
            batch=index + 1,
            witness_return=goal,
            sampled_minus_reference_orders=[r["completed"] - baseline["completed"] for r in extras],
        ),
    )


def train_candidate(study, method, seed, identity):
    spec = study.spec(method)
    if spec["epochs"] % 12 or spec["episodes_per_batch"] != 12:
        raise ValueError("A PPO batch must settle exactly twelve complete epochs")
    run = candidate_dir(study, method, seed)
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed + 157279)
    rng = np.random.default_rng(np.random.SeedSequence([63613279, seed]))
    shop, settings = load_instance_csv(study.anchor), environment_config(config())
    graph, reference = PosteriorGraph(spec), Reference()
    calibration = [population_shop(spec["calibration_domain"], i) for i in range(spec["calibration_shops"])]
    cal_graphs = [PosteriorGraph(spec) for _ in calibration]
    actor = PairedDispatchActor(spec)
    retained = deepcopy(actor).eval()
    optimizer = torch.optim.AdamW(actor.parameters(), lr=spec["learning_rate"], weight_decay=0.005)
    corpus = PriceReturns()
    corpus.frames = [base_frame(x) for x in corpus.frames]
    initial, recovery = run / "initial.pt", run / "recovery.pt"
    batches, best, best_epoch, elapsed = {}, (-1.0, -1), 0, 0.0
    if recovery.exists():
        saved = torch.load(recovery, map_location="cpu", weights_only=False)
        if saved["identity"] != identity or saved["initial"] != digest(initial):
            raise ValueError("Candidate recovery identity differs")
        batches = saved["batches"]
        verify_files(run, batches)
        if set(batches) != {f"batches/{i:04}.json" for i in range(1, len(batches) + 1)}:
            raise ValueError("Candidate recovery has a missing batch")
        actor.load_state_dict(saved["learner"])
        retained.load_state_dict(saved["retained"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        torch.set_rng_state(saved["torch_rng"])
        graph.__dict__.update(saved["graph"])
        best, best_epoch, elapsed = saved["best"], saved["best_epoch"], saved["seconds"]
    else:
        started = perf_counter()
        prefit = torch.optim.AdamW(actor.parameters(), lr=spec["prefit_learning_rate"], weight_decay=0.005)
        for _ in range(spec["prefit_steps"]):
            step(actor, prefit, corpus.loss(actor, rng, 96))
        atomic_torch_save(actor.state_dict(), initial)
        elapsed += perf_counter() - started
    for index in range(len(batches), spec["epochs"] // 12):
        started = perf_counter()
        before = state_hash(actor.state_dict())
        record = run_batch(
            actor, optimizer, corpus, spec, shop, settings, graph, reference, rng, seed, index
        )
        if index == 0 or (index + 1) % 25 == 0:
            for inst, cache in zip(calibration, cal_graphs, strict=True):
                record["calibration"].append(
                    rollout(actor, inst, settings, cache, {}, rng, 1.0, 0.0, "calibration")[0]
                )
            criterion = (
                float(np.mean([r["eta"] for r in record["calibration"]])),
                record["rows"][-1]["completed"],
            )
            if criterion > best:
                best, best_epoch = criterion, 12 * (index + 1)
                retained.load_state_dict(actor.state_dict())
        elapsed += perf_counter() - started
        update = record["update"]
        update.update(
            calibration_eta=best[0],
            retained_epoch=best_epoch,
            behavior_sha=before,
            updated_sha=state_hash(actor.state_dict()),
            retained_sha=state_hash(retained.state_dict()),
        )
        name = f"batches/{index + 1:04}.json"
        atomic_json(run / name, record)
        batches[name] = digest(run / name)
        atomic_torch_save(
            dict(
                identity=identity,
                initial=digest(initial),
                batches=batches,
                best=best,
                best_epoch=best_epoch,
                seconds=elapsed,
                learner=actor.state_dict(),
                retained=retained.state_dict(),
                graph=vars(graph),
                optimizer=optimizer.state_dict(),
                rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
            ),
            recovery,
        )
        atomic_json(
            run / "progress.json",
            dict(epoch=12 * (index + 1), target=spec["epochs"], retained_epoch=best_epoch),
        )
    epochs, updates, auxiliary = [], [], 0
    for name in batches:
        batch = read(run / name)
        epochs.extend({k: v for k, v in r.items() if k != "actions"} for r in batch["rows"])
        updates.append(batch["update"])
        auxiliary += sum(r["steps"] for r in batch["generated"] + batch["calibration"])
    costs = dict(
        training_seconds=elapsed,
        fixed_steps=sum(r["steps"] for r in epochs),
        auxiliary_steps=auxiliary,
        prefit_updates=spec["prefit_steps"],
        online_updates=len(batches) * spec["update_steps"],
        retained_epoch=best_epoch,
    )
    atomic_json(
        run / "raw_manifest.json",
        dict(files={**batches, "initial.pt": digest(initial), "recovery.pt": digest(recovery)}),
    )
    return retained, spec, epochs, updates, costs


def control_outputs(study, method, seed):
    spec = study.controls[method, seed]
    parent = study.root / "controls"
    train_control(spec, parent, FIXED)
    run = parent / "runs" / spec.name
    model, cp = load_policy(run / spec.final_checkpoint, spec)
    epochs = []
    orders = load_instance_csv(study.anchor).order_count
    for row in read(run / "epochs.json")["rows"]:
        count = round(row["eta"] * orders)
        if abs(count / orders - row["eta"]) > 1e-12:
            raise ValueError("Invalid per-order control training objective")
        epochs.append(
            dict(epoch=row["epoch"], role="training", orders=orders, completed=count, eta=row["eta"])
        )
    updates = [
        json.loads(line) for line in (run / "log.jsonl").read_text(encoding="utf-8").splitlines() if line
    ]
    status = read(run / "status.json")
    return (
        model,
        cp["cfg"],
        epochs,
        updates,
        dict(
            training_seconds=status["seconds"],
            fixed_steps=status["real"],
            auxiliary_steps=status["scenario"] + status["demonstration"],
            retained_epoch=study.epochs,
        ),
    )


def train_one(study, method, seed):
    if (method, seed) not in study.training_jobs():
        raise ValueError("Unregistered formal training job")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    identity = dict(study=checked_freeze(study), method=method, seed=seed, epochs=study.epochs)
    folder = study.model_dir(method, seed)
    fixed = study.methods[method]["policy"] == "fixed"
    with run_lock(folder):
        if (folder / "complete.json").exists():
            check_model(study, method, seed, identity["study"], raw=True)
            return
        if fixed:
            model, spec, epochs, updates, costs = control_outputs(study, method, seed)
        else:
            model, spec, epochs, updates, costs = train_candidate(study, method, seed, identity)
        if [r["epoch"] for r in epochs] != list(range(1, study.epochs + 1)) or not updates:
            raise ValueError("Cannot seal incomplete training")
        with (folder / "weights.tmp").open("wb") as fp:
            np.savez_compressed(fp, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
        replace_file(folder / "weights.tmp", folder / "weights.npz")
        write_csv(folder / "epochs.csv", epochs)
        write_csv(folder / "updates.csv", updates)
        atomic_json(folder / "spec.json", spec)
        atomic_json(folder / "cost.json", costs)
        fields = ("weights.npz", "spec.json", "epochs.csv", "updates.csv", "cost.json")
        raw = raw_manifest(study, method, seed)
        atomic_json(
            folder / "complete.json",
            dict(
                identity=identity,
                network=state_hash(model.state_dict()),
                raw=digest(raw),
                files={f: digest(folder / f) for f in fields},
            ),
        )


def raw_manifest(study, method, seed):
    if study.methods[method]["policy"] == "fixed":
        return study.root / "controls/runs" / study.controls[method, seed].name / "completion_manifest.json"
    return candidate_dir(study, method, seed) / "raw_manifest.json"


def check_model(study, method, seed, frozen, raw=False):
    folder = study.model_dir(method, seed)
    seal = read(folder / "complete.json")
    expected = dict(study=frozen, method=method, seed=seed, epochs=study.epochs)
    if seal["identity"] != expected or set(seal["files"]) != {
        "weights.npz",
        "spec.json",
        "epochs.csv",
        "updates.csv",
        "cost.json",
    }:
        raise ValueError(f"Incomplete or foreign training output for {method}/{seed}")
    verify_files(folder, seal["files"])
    if raw:
        path = raw_manifest(study, method, seed)
        if digest(path) != seal["raw"]:
            raise ValueError("Raw training manifest differs")
        if study.methods[method]["policy"] == "fixed":
            verify_job(path.parent, study.controls[method, seed])
        else:
            verify_files(path.parent, read(path)["files"])
    return seal


def load_model(study, method, seed, frozen):
    from agent.dispatch_redesign import LegalRolloutPolicy
    from agent.rules import RulePolicy
    from agent.tree_baseline import RecourseReference

    kind = study.methods[method]["policy"]
    if seed not in study.policy_seeds(method):
        raise ValueError("Unregistered inference seed")
    if kind == "rule":
        return RulePolicy(method), "reference"
    if kind == "planner":
        return LegalRolloutPolicy(), "design"
    if kind == "native_six":
        return RecourseReference({}, "six_only"), "design"
    seal = check_model(study, method, seed, frozen)
    folder = study.model_dir(method, seed)
    spec = read(folder / "spec.json")
    model = Policy(spec) if kind == "fixed" else PairedDispatchActor(spec)
    with np.load(folder / "weights.npz", allow_pickle=False) as data:
        weights = {k: torch.from_numpy(data[k]) for k in data.files}
    if state_hash(weights) != seal["network"]:
        raise ValueError("Deployed tensors differ from the trained model")
    model.load_state_dict(weights, strict=True)
    return model.eval(), "reference" if kind == "fixed" else "design"
