"""Frozen online evaluations, serial common-state latency and clairvoyant references."""

from time import perf_counter_ns

import numpy as np
import torch

from agent.observation import observe
from agent.rules import RulePolicy
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from environment.offline_cpsat import ExactResult, replay_check
from environment.problem import Problem
from environment.public import SchedulingEnv
from paper_study.design import checked_freeze, read
from paper_study.training import check_model, load_model
from result.evaluation import infer
from result.offline import solve_case
from result.storage import atomic_json, digest, object_hash, run_lock
from run_redesign_pilot import episode


def panel_rows(study):
    return read(study.panel / "manifest.json")["cases"]


def shop_for(study, row):
    path = study.panel / row["file"]
    if digest(path) != row["sha256"]:
        raise ValueError(f"Changed case {row['case']}")
    return load_instance_csv(path, tier=row["tier"], instance_id=row["case"])


def freeze_models(study, require_existing=False):
    frozen = checked_freeze(study)
    weights = {}
    for method, seed in study.training_jobs():
        check_model(study, method, seed, frozen)
        weights[f"{method}/s{seed}"] = digest(study.model_dir(method, seed) / "complete.json")
    snapshot = dict(
        study=frozen,
        main=study.settings["main"],
        policies=weights,
        deterministic=[m for m in study.methods if study.policy_seeds(m) == [0]],
    )
    selection = study.root / "models.json"
    with run_lock(study.root / "selection"):
        if selection.exists() or require_existing:
            if read(selection) != snapshot:
                raise ValueError("Previously sealed formal models changed")
        else:
            atomic_json(selection, snapshot)
    return snapshot


def check_selection(study, method, seed):
    frozen = checked_freeze(study)
    selection = read(study.root / "models.json")
    if selection["study"] != frozen or (
        seed
        and selection["policies"][f"{method}/s{seed}"]
        != digest(study.model_dir(method, seed) / "complete.json")
    ):
        raise ValueError("Policy differs from the pre-evaluation selection")
    return frozen


def write_record(path, identity, data):
    atomic_json(path, dict(identity=identity, data=data, checksum=object_hash([identity, data])))


def checked_record(path, identity):
    record = read(path)
    if record["identity"] != identity or record["checksum"] != object_hash([identity, record["data"]]):
        raise ValueError(f"Different or damaged result at {path}")
    return record["data"]


def episode_record(study, method, seed, row, selection, model=None):
    identity = dict(selection=selection, method=method, seed=seed, case=row["case"], case_sha=row["sha256"])
    path = study.root / "evaluations" / method / f"s{seed}" / (row["case"] + ".json")
    if not path.exists() and model is not None:
        actor, family = model
        score, events = episode(actor, family, shop_for(study, row), environment_config(config()))
        write_record(path, identity, dict(score=score, trace=events))
    data = checked_record(path, identity)
    score, trace = data["score"], data["trace"]
    if (
        score["orders"] != row["orders"]
        or score["steps"] != len(trace)
        or score["trace_sha"] != object_hash(trace)
        or score["completed"] != sum(e["completed"] for e in trace)
        or score["completed"] != len(set(score["fulfilled"]))
        or score["eta"] != score["completed"] / row["orders"]
    ):
        raise ValueError(f"Scheduling outcome differs in {path}")
    return data


def evaluate_one(study, method, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frozen = check_selection(study, method, seed)
    selection = digest(study.root / "models.json")
    folder = study.root / "evaluations" / method / f"s{seed}"
    with run_lock(folder):
        model = load_model(study, method, seed, frozen)
        for row in panel_rows(study):
            episode_record(study, method, seed, row, selection, model)


def references(study, produce=True, replay=False):
    settings = study.settings["smoke"]["exact"] if study.smoke else study.settings["exact"]
    frozen = checked_freeze(study)
    rows = []
    folder = study.root / "references"
    with run_lock(folder):
        for row in panel_rows(study):
            if row["tier"] != "small":
                continue
            path = folder / (row["case"] + ".json")
            ident = dict(study=frozen, case=row["sha256"], parameters=settings)
            if produce and not path.exists():
                value = solve_case(shop_for(study, row), settings, config(), row["tier"])
                write_record(path, ident, value)
            value = checked_record(path, ident)
            if value["status"] in {"OPTIMAL", "FEASIBLE"}:
                if not value["replay"]["match"]:
                    raise ValueError("The offline feasible schedule did not replay")
                if replay:
                    shop = shop_for(study, row)
                    assignment = {
                        (a["order"], a["stage"]): (a["machine"], a["start"], a["end"])
                        for a in value["assignment"]
                    }
                    result = ExactResult(
                        value["eta"],
                        value["status"],
                        "CP-SAT",
                        value["seconds"],
                        assignment,
                        round(value["eta"] * shop.order_count),
                    )
                    checked = replay_check(Problem(shop), result, environment_config(config()))
                    if (
                        len(assignment) != len(value["assignment"])
                        or not checked["match"]
                        or checked["eta_env"] != value["eta"]
                        or checked != value["replay"]
                    ):
                        raise ValueError(f"Archived CP-SAT schedule differs for {row['case']}")
            rows.append(value)
    return rows


def policy_action(actor, family, public):
    if family == "design":
        return actor.act_public(public)
    obs = observe(public)
    return obs.actions.actions[infer(actor, obs)[0]]


def common_states(study):
    count = study.settings["timing"]["states_per_case"]
    result = []
    for row in panel_rows(study):
        if row["tier"] != "main":
            continue
        env = SchedulingEnv(shop_for(study, row), environment_config(config()))
        eligible = []
        while not env.done:
            public = env.public_state()
            if len(public.raw_actions) > 1:
                eligible.append((env.step_count, public))
            env.step(policy_action(RulePolicy("SPT"), "reference", public))
        for j in np.unique(np.linspace(0, len(eligible) - 1, min(len(eligible), count), dtype=int)):
            t, state = eligible[j]
            result.append((row["case"], t, state))
    if not result:
        raise ValueError("No contested public decisions available for timing")
    return result


def latency(study, produce=True):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    selection = digest(study.root / "models.json")
    frozen = checked_freeze(study)
    repeats = (
        study.settings["smoke"]["timing_repeats"] if study.smoke else study.settings["timing"]["repeats"]
    )
    folder = study.root / "timing"
    results, states = [], None
    with run_lock(folder):
        for m, s in study.evaluation_jobs():
            path = folder / f"{m}_s{s}.json"
            identity = dict(selection=selection, method=m, seed=s, repeats=repeats)
            if produce and not path.exists():
                if states is None:
                    states = common_states(study)
                actor, family = load_model(study, m, s, frozen)
                rows = []
                for case, t, state in states:
                    for _ in range(study.settings["timing"]["warmup"]):
                        expected = policy_action(actor, family, state)
                    for k in range(repeats):
                        start = perf_counter_ns()
                        action = policy_action(actor, family, state)
                        elapsed = perf_counter_ns() - start
                        if action != expected:
                            raise ValueError("A deployed greedy policy changed its answer during timing")
                        rows.append(
                            dict(
                                method=m,
                                seed=s,
                                case=case,
                                step=t,
                                repeat=k + 1,
                                milliseconds=elapsed / 1e6,
                            )
                        )
                write_record(path, identity, rows)
            results.extend(checked_record(path, identity))
    return results
