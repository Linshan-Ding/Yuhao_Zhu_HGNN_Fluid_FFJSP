"""Measure the retained PPO residual and trajectory projection on previously opened development shops."""

import argparse
import hashlib
import json
import time
from copy import deepcopy
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from _bootstrap import ROOT
from evaluate_drl_epochs import cases, deep_entries, evaluated, load
from run_redesign_pilot import EPISODE_HASH, episode
from train_drl_epochs import PROTOCOL, STUDY, read, round_path
from tree_policy_learning import PublicMenus

from agent.tree_dispatch import pack_tree
from configs.experiment import config, environment_config
from environment.interfaces import Dispatch, Wait
from environment.public import SchedulingEnv
from result.storage import (
    atomic_json,
    digest,
    object_hash,
    replace_file,
    run_lock,
    state_hash,
)

VARIANTS = {
    "neither": (False, False),
    "actor": (True, False),
    "projection": (False, True),
    "both": (True, True),
}


class CachedPolicy:
    def __init__(self, network, menus):
        self.network, self.menus = network, menus

    @torch.no_grad()
    def act_public(self, state):
        choices = state.raw_actions
        index = 0
        if len(choices) > 1:
            frame = self.menus.get(state)[1]
            index = int(self.network(*pack_tree([frame]))[0][0].argmax())
        task, machine, order = choices[index]
        return Wait() if task < 0 else Dispatch(int(state.original_ids[order]), int(machine))


def replay(shop, cfg, outcome, path):
    env = SchedulingEnv(shop, cfg)
    if object_hash(path) != outcome["trace_sha"] or len(path) != outcome["steps"]:
        raise ValueError("The recorded scoring trajectory changed")
    for step, row in enumerate(path, 1):
        action = Dispatch(**row["action"]) if row["action"] else Wait()
        _, _, info = env.step(action)
        if row["step"] != step or row["completed"] != info["d_completed"]:
            raise ValueError("A dispatch does not reproduce its order completion")
    if (
        not env.done
        or env.truncated
        or np.any(env.order_outcome < 0)
        or env.n_completed != outcome["completed"]
        or np.flatnonzero(env.order_outcome == 1).tolist() != outcome["fulfilled"]
    ):
        raise ValueError("The stored trajectory fails whole-shop replay")


def effects(rows):
    result = {}
    for group, chosen in (
        ("fixed", [r for r in rows if r["cell"] < 0]),
        ("development", [r for r in rows if r["cell"] >= 0]),
    ):
        if len(chosen) != (1 if group == "fixed" else 18):
            raise ValueError("Incomplete fixed or development dataset")
        values = {
            k: np.array([r["outcomes"][k]["completed"] / r["orders"] for r in chosen]) for k in VARIANTS
        }
        differences = {
            "actor_without_projection": values["actor"] - values["neither"],
            "actor_with_projection": values["both"] - values["projection"],
            "projection_without_actor": values["projection"] - values["neither"],
            "projection_with_actor": values["both"] - values["actor"],
        }
        differences["interaction"] = (
            differences["actor_with_projection"] - differences["actor_without_projection"]
        )
        result[group] = {
            "eta": {k: float(v.mean()) for k, v in values.items()},
            "effects": {
                k: {
                    "mean_pp": 100 * float(v.mean()),
                    "wins": int((v > 1e-10).sum()),
                    "ties": int((abs(v) <= 1e-10).sum()),
                    "losses": int((v < -1e-10).sum()),
                }
                for k, v in differences.items()
            },
        }
    return result


def audit(number, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = round_path(number)
    spec = read(root / "freeze.json")["spec"]
    if spec["architecture"] != "population_tree":
        raise ValueError("This intervention requires the two R12 residuals")
    entry = deep_entries(number)[seed - 1]
    network, _ = load(entry)
    frozen = read(entry.run / "complete.json")
    fixed_views = {
        name: evaluated(1, deep_entries(number, view)[seed - 1])
        for name, view in (("neither", "transfer_only"), ("both", "deep"))
    }
    worlds = cases(1)
    models = {}
    with torch.no_grad():
        for name, (actor, projection) in VARIANTS.items():
            model = deepcopy(network)
            if not actor:
                model.actor.weight.zero_()
            if not projection:
                model.projection.weight.zero_()
            models[name] = model
    identity = {
        "round": number,
        "seed": seed,
        "training": digest(entry.run / "complete.json"),
        "final_checkpoint": frozen["files"]["checkpoint_final.pt"],
        "model": state_hash(network.state_dict()),
        "controlled_weights": {k: state_hash(v.state_dict()) for k, v in models.items()},
        "episode": EPISODE_HASH,
        "source": digest(__file__),
        "development": object_hash([r for r, _ in worlds]),
    }
    signature = object_hash(identity)
    dest = STUDY / "qa" / "deployed_components" / f"r{number:02}_s{seed}" / signature[:16]
    cfg = environment_config(config())
    with run_lock(dest):
        files, rows = [], []
        atomic_json(dest / "design.json", identity)
        for i, (meta, shop) in enumerate(worlds):
            file = dest / f"shop_{i:02}.json"
            if not file.exists():
                pool = PublicMenus(spec)
                outcomes, traces = {}, {}
                start = time.monotonic()
                for k, model in models.items():
                    outcomes[k], traces[k] = episode(CachedPolicy(model, pool), "design", shop, cfg)
                case = {
                    "case": meta["case"],
                    "cell": meta["cell"],
                    "orders": shop.order_count,
                    "outcomes": outcomes,
                    "paths": traces,
                    "native_steps": pool.native_work,
                    "elapsed": time.monotonic() - start,
                }
                atomic_json(file, {"identity": signature, "case": case, "sha256": object_hash(case)})
            record = read(file)
            case = record["case"]
            if (
                record["identity"] != signature
                or record["sha256"] != object_hash(case)
                or case["case"] != meta["case"]
                or case["cell"] != meta["cell"]
                or set(case["outcomes"]) != set(VARIANTS)
            ):
                raise ValueError("Changed development shop or intervention")
            for k, outcome in case["outcomes"].items():
                replay(shop, cfg, outcome, case["paths"][k])
                if k in fixed_views:
                    expected = fixed_views[k][i]
                    if (case["case"], outcome["trace_sha"], outcome["completed"]) != (
                        expected["case"],
                        expected["trace_sha"],
                        expected["completed"],
                    ):
                        raise ValueError(
                            "The enabled or disabled residuals differ from previously evaluated actions"
                        )
            rows.append(case)
            files.append(file)
        updates = []
        for path in sorted((entry.run / "batches").glob("*.json")):
            if digest(path) != frozen["files"]["batches/" + path.name]:
                raise ValueError("Accepted proposal history changed")
            row = read(path)
            updates.extend(
                {
                    "batch": row["update"]["batch"],
                    "epoch": r["epoch"],
                    "kind": p["role"],
                    "previous": p["previous"],
                    "retained": p["retained"],
                    "weight": p["retained_sha"],
                }
                for p, r in zip(row["proposals"], row["rows"][9:], strict=True)
                if p["accepted"]
            )
        if not updates or updates[-1]["weight"] != identity["model"]:
            raise ValueError(
                "The archived deployed network does not match the last accepted training proposal"
            )
        summary = {
            "identity": identity,
            "results": effects(rows),
            "accepted_training_proposals": updates,
            "greedy_episodes": 4 * len(rows),
            "greedy_steps": sum(v["steps"] for r in rows for v in r["outcomes"].values()),
            "physically_replayed_episodes": 4 * len(rows),
            "metered_native_steps": sum(r["native_steps"] for r in rows),
            "scope": "Final retained actor on fixed CS24 and 18 previously open development cases. The fitted return advisers remain active in all four conditions.",
        }
        atomic_json(dest / "summary.json", summary)
        files.extend(
            (dest / "design.json", dest / "summary.json", ROOT / "scripts/audit_deployed_components.py")
        )
        out = PROTOCOL.parent / "evidence/engineering" / f"r{number:02}_s{seed}_deployed_components.zip"
        temp = out.with_suffix(".partial")
        hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
            for name in hashes:
                archive.write(ROOT / name, name)
            archive.writestr("files.json", json.dumps(hashes, indent=2))
        with ZipFile(temp) as archive:
            if archive.testzip() or any(
                hashlib.sha256(archive.read(k)).hexdigest() != h for k, h in hashes.items()
            ):
                raise ValueError("The portable intervention evidence changed")
        replace_file(temp, out)
    print(summary["results"], summary["greedy_steps"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round", type=int, default=12)
    p.add_argument("--seed", type=int, choices=(1, 2, 3), required=True)
    args = p.parse_args()
    audit(args.round, args.seed)
