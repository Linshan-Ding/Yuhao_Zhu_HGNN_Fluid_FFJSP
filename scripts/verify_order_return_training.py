"""Reconcile complete PPO experience and the paired terminal rewards used for learning."""

import numpy as np
from build_tree_corpus import population_shop

from environment.public import SchedulingEnv
from result.storage import object_hash


def verify_path(row, credit, shop, cfg=None):
    actions = row["actions"]
    orders = int(row["orders"])
    count = int(row["completed"])
    steps = len(actions)
    if (
        orders != shop.order_count
        or steps != row["steps"]
        or steps != credit["replay_steps"]
        or object_hash(actions) != credit["trajectory"]
        or count != credit["completed"]
        or not 0 <= count <= orders
        or abs(row["eta"] - count / orders) > 1e-12
    ):
        raise ValueError("Training path and terminal return do not agree")
    contested = dict(credit["contested_choices"])
    if (
        len(contested) != len(credit["contested_choices"])
        or len(contested) != row["sampled_decisions"]
        or sorted(contested) != list(contested)
        or any(not 0 <= t < steps or a < 0 for t, a in contested.items())
    ):
        raise ValueError("Real PPO choice indices are incomplete or out of order")
    changes = {e["step"]: e for e in credit["decisions"]}
    if (
        len(changes) != len(credit["decisions"])
        or sorted(changes) != list(changes)
        or not changes.keys() <= contested.keys()
    ):
        raise ValueError("Paired dispatches do not form a subset of the real contested choices")
    gains = np.zeros(steps, dtype=int)
    order_balance = np.zeros(orders, dtype=int)
    for t, change in changes.items():
        won, lost = change["gained_orders"], change["lost_orders"]
        indices = [*won, *lost]
        if (
            change["chosen"] != contested[t]
            or change["reference"] < 0
            or change["reference"] == contested[t]
            or len(set(indices)) != len(indices)
            or any(not 0 <= j < orders for j in indices)
            or change["suffix_steps"] < 0
        ):
            raise ValueError("A paired terminal intervention has invalid dispatch or order indices")
        gains[t] = len(won) - len(lost)
        if gains[t] != change["arrived_gain"] + change["future_gain"]:
            raise ValueError("The two order cohorts disagree with the terminal outcomes")
        order_balance[won] += 1
        order_balance[lost] -= 1
    reference = credit["reference_completed"]
    if (
        not 0 <= reference <= orders
        or not np.array_equal(gains, credit["gains"])
        or gains.sum() != count - reference
        or np.any(np.abs(order_balance) > 1)
        or credit["suffix_steps"] != sum(c["suffix_steps"] for c in changes.values())
    ):
        raise ValueError("The credited dispatches do not telescope to the physical fulfilment gain")
    if cfg is not None:
        env = SchedulingEnv(shop, cfg)
        for t, raw_action in enumerate(actions):
            menu = env.candidate_actions()
            choice = tuple(raw_action)
            if env.done or choice not in menu or ((len(menu) > 1) != (t in contested)):
                raise ValueError("The experience differs from the feasible decisions in a fresh shop")
            if t in contested and menu.index(choice) != contested[t]:
                raise ValueError("The sampled action likelihood refers to a different action")
            if t in changes:
                c = changes[t]
                if not c["reference"] < len(menu):
                    raise ValueError("The counterfactual action is infeasible")
                visible = set(env.public_state().original_ids.tolist())
                arrived = sum(j in visible for j in c["gained_orders"]) - sum(
                    j in visible for j in c["lost_orders"]
                )
                if arrived != c["arrived_gain"]:
                    raise ValueError("Credited outcomes use an incorrect public arrival boundary")
            env.step(choice)
        inferred_reference = env.order_outcome.astype(int) - order_balance
        if (
            not env.done
            or env.truncated
            or np.any(env.order_outcome < 0)
            or env.n_completed != count
            or not np.isin(inferred_reference, [0, 1]).all()
            or inferred_reference.sum() != reference
        ):
            raise ValueError(
                "The independently executed order stream does not reproduce the credited outcome"
            )
        return inferred_reference.tolist()
    return None


def verify_batch(record, spec, seed, fixed, cfg=None):
    generated = record["generated"]
    batch = record["update"]["batch"]
    domain = spec["generated_ppo_domain"] + 7919 * seed
    if (generated["domain"], generated["index"]) != (domain, batch - 1):
        raise ValueError("Generated PPO trajectories belong to a different training split")
    shop = population_shop(domain, batch - 1)
    key = object_hash([shop.order_product, shop.arrival_times, shop.due_dates])
    if (generated["orders"], generated["catalog"], generated["stream"]) != (
        shop.order_count,
        object_hash(shop.proc_times),
        key,
    ):
        raise ValueError("Generated training shop differs from its recorded physical input")
    totals = {
        "generated_actor_steps": 0,
        "reference_steps": 0,
        "counterfactual_suffix_steps": 0,
        "credit_replay_steps": 0,
    }
    groups = (
        (record["rows"][:3], record["fixed_credits"], fixed, "on_policy_ppo"),
        (generated["rows"], generated["credits"], shop, "generated_ppo"),
    )
    for rows, credits, instance, role in groups:
        if len(rows) != 3 or len(credits["paths"]) != 3 or credits["reference_steps"] <= 0:
            raise ValueError("An on-policy training group lacks replicated physical episodes")
        totals["reference_steps"] += credits["reference_steps"]
        references = []
        counts = set()
        for row, credit in zip(rows, credits["paths"], strict=True):
            if row["role"] != role:
                raise ValueError("Expected the actual sampled policy in both PPO groups")
            references.append(verify_path(row, credit, instance, cfg))
            counts.add(credit["reference_completed"])
            totals["counterfactual_suffix_steps"] += credit["suffix_steps"]
            totals["credit_replay_steps"] += credit["replay_steps"]
            if role == "generated_ppo":
                totals["generated_actor_steps"] += row["steps"]
        if len(counts) != 1 or references[1:] != references[:2]:
            raise ValueError("A common physical stream must have one shared reference continuation")
    return totals


def verify_proposals(record, previous, initial_eta, spec, seed, cfg=None):
    meta = record["prospective"]
    update = record["update"]
    rows = record["rows"]
    domain = spec["prospective_domain"] + 7499 * seed
    if (meta["domain"], meta["index"]) != (domain, update["batch"] - 1):
        raise ValueError("Prospective evaluation reuses an incorrect training shop index")
    shop = population_shop(domain, meta["index"])
    if (
        meta["stream"] != object_hash([shop.order_product, shop.arrival_times, shop.due_dates])
        or meta["catalog"] != object_hash(shop.proc_times)
        or meta["orders"] != shop.order_count
    ):
        raise ValueError("Prospective proposal evaluation changed its independent physical shop")
    paths = meta["observed_paths"]
    for signature, entry in paths.items():
        if (
            signature != entry["trace"]
            or entry["orders"] != shop.order_count
            or not 0 <= entry["completed"] <= entry["orders"]
            or abs(entry["eta"] - entry["completed"] / entry["orders"]) > 1e-12
        ):
            raise ValueError("Inconsistent prospective terminal outcome")
        if cfg is not None:
            choices = np.frombuffer(bytes.fromhex(entry["choices_le16"]), dtype="<u2")
            i = 0
            actions = []
            env = SchedulingEnv(shop, cfg)
            while not env.done:
                menu = env.candidate_actions()
                j = 0
                if len(menu) > 1:
                    if i >= len(choices) or choices[i] >= len(menu):
                        raise ValueError("A prospective action is infeasible")
                    j = int(choices[i])
                    i += 1
                actions.append(menu[j])
                env.step(menu[j])
            if (
                env.truncated
                or np.any(env.order_outcome < 0)
                or i != len(choices)
                or env.n_completed != entry["completed"]
                or env.step_count != entry["steps"]
                or object_hash(actions) != signature
            ):
                raise ValueError("A candidate or incumbent failed its prospective whole-shop replay")
    roles = ["on_policy_ppo"] * 3 + [
        "tree_explore",
        "tree_prefix",
        "tree_explore",
        "tree_prefix",
        "tree_best",
        "greedy_reference",
        "persistent_ppo",
        "tree_projection",
        "ppo_tree_projection",
    ]
    if (
        [r["role"] for r in rows] != roles
        or len(record["proposals"]) != 3
        or update["observed_tree_episodes"] != update["epoch"]
    ):
        raise ValueError("Fixed-shop proposal and sampling roles changed")
    retained = rows[8]["completed"]
    weight = update["starting_sha"]
    utility = 0.0 if previous is None else previous["retained_utility"]
    if previous and (previous["retained"] != retained or previous["retained_sha"] != weight):
        raise ValueError("Discontinuous deployment strategy between training batches")
    seen = set()
    reference_trace = None
    for row, p in zip(rows[9:], record["proposals"], strict=True):
        observed = row["completed"]
        eligible = observed >= retained
        if (
            p["role"] != row["role"]
            or p["observed"] != observed
            or p["previous"] != retained
            or (p["portfolio"] is not None) != eligible
            or (p["utility"] is not None) != eligible
        ):
            raise ValueError("Inconsistent candidate fixed return or repeated training population evaluation")
        admissible = take = False
        if eligible:
            ledger = p["portfolio"]
            if len(ledger) != len(initial_eta) or any(
                not 0 <= r["completed"] <= r["orders"] or abs(r["eta"] - r["completed"] / r["orders"]) > 1e-12
                for r in ledger
            ):
                raise ValueError("Incomplete whole-shop population outcomes for this proposal")
            d = np.array([r["eta"] for r in ledger]) - initial_eta
            score = 0.85 * d.mean() + 0.15 * d.reshape(-1, 18).mean(0).reshape(3, 6).mean(1).min()
            if not np.isclose(score, p["utility"], rtol=0, atol=1e-12):
                raise ValueError("Training population utility changed")
            admissible = (
                score >= -spec["fixed_gain_allowance"] if observed > retained else score >= utility - 1e-10
            )
        pair = p["prospective"]
        if admissible != (pair is not None):
            raise ValueError("Missing or unexpected prospective test")
        if pair is not None:
            for item in (pair["previous"], pair["proposed"]):
                actual = paths[item["trace"]]
                if item != {k: actual[k] for k in ("completed", "orders", "eta", "trace", "steps")}:
                    raise ValueError("The prospective pair differs from its terminal record")
                seen.add(item["trace"])
            if reference_trace is not None and reference_trace != pair["previous"]["trace"]:
                raise ValueError("The prospective incumbent changed without an accepted update")
            reference_trace = pair["previous"]["trace"]
            gain = pair["proposed"]["completed"] - pair["previous"]["completed"]
            if pair["gain"] != gain:
                raise ValueError("Invalid prospective return difference")
            take = gain >= 0 if observed > retained or score > utility + 1e-10 else gain > 0
            if take:
                retained, utility, weight, reference_trace = (
                    observed,
                    score,
                    p["candidate_sha"],
                    pair["proposed"]["trace"],
                )
        if (
            p["accepted"] != take
            or p["retained"] != retained
            or p["retained_sha"] != weight
            or abs(p["retained_utility"] - utility) > 1e-10
        ):
            raise ValueError("Accepted policy violates the declared prospective selection rule")
    if (
        seen != set(paths)
        or update["incumbent_orders"] != retained
        or meta["actual_steps"] < sum(p["steps"] for p in paths.values())
    ):
        raise ValueError("Incomplete prospective path evidence or incorrect final incumbent")
    return record["proposals"][-1]
