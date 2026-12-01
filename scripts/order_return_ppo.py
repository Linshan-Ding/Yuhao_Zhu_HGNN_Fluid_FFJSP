"""On-policy PPO with realized reference-continuation rewards on fixed and generated shops."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from agent.dispatch_actor_critic import behavior
from agent.return_advantage_features import pack


@dataclass
class CreditedRollout:
    source: str
    orders: int
    trace: list
    credit: object


def training_targets(rollouts, spec):
    """The actor sees fields collected before dispatch; only return targets use the realized future."""
    groups = {}
    for row in rollouts:
        groups.setdefault(row.source, []).append(row)
    if set(groups) != {"fixed", "generated"}:
        raise ValueError("A joint PPO batch needs both order streams")
    fields = {
        name: []
        for name in ("frames", "actions", "logp", "advantage", "value", "cohort", "changed", "weight")
    }
    for source, episodes in groups.items():
        orders = episodes[0].orders
        if orders < 1 or len(episodes) < 2 or any(r.orders != orders for r in episodes):
            raise ValueError("Each PPO group needs replicated rollouts on its shared order stream")
        # One expected on-time fraction per shop, expressed in six-order units on the 24-order anchor.
        unit = 6.0 / orders
        total = np.asarray([(r.credit.completed - r.credit.reference_completed) * unit for r in episodes])
        leave_one_out = (total.sum() - total) / (len(total) - 1)
        group_advantage = total - leave_one_out
        source_weight = spec["fixed_ppo_weight"] if source == "fixed" else 1 - spec["fixed_ppo_weight"]
        weight = source_weight * len(rollouts) / len(episodes)
        for i, row in enumerate(episodes):
            credit = row.credit
            pairs = {e["step"]: e for e in credit.decisions}
            samples = []
            next_value = advantage = returns = 0.0
            for (step, action), record in reversed(
                list(zip(credit.contested_choices, row.trace, strict=True))
            ):
                frame, actual, old_logp, value, _ = record
                if action != actual:
                    raise ValueError("The behavior likelihood belongs to a different legal dispatch")
                event = pairs.get(step)
                components = [event["arrived_gain"], event["future_gain"]] if event else [0, 0]
                if sum(components) != credit.gains[step]:
                    raise ValueError("Observed and future order credits do not balance")
                delta = unit * sum(components)
                returns += delta
                advantage = delta + next_value - value + spec["gae_lambda"] * advantage
                mixed = (1 - spec["group_weight"]) * advantage + spec["group_weight"] * group_advantage[i]
                samples.append(
                    (frame, actual, old_logp, mixed, returns, components, event is not None, weight)
                )
                next_value = value
            if abs(returns - total[i]) > 1e-9:
                raise ValueError("The shaped PPO return differs from the whole-shop performance gap")
            for event in reversed(samples):
                for name, item in zip(fields, event, strict=True):
                    fields[name].append(item)
    advantages = np.asarray(fields["advantage"])
    weights = np.asarray(fields["weight"])
    mean = np.average(advantages, weights=weights)
    scale = max(np.sqrt(np.average((advantages - mean) ** 2, weights=weights)), 0.2)
    fields["advantage"] = (advantages - mean) / scale
    for name, values in tuple(fields.items()):
        if name != "frames":
            dtype = torch.long if name == "actions" else torch.float32
            fields[name] = torch.as_tensor(np.asarray(values), dtype=dtype)
    return fields


def update_policy(model, optimizer, rollouts, witness, spec, rng, temperature, epsilon):
    batch = training_targets(rollouts, spec)
    frames = batch["frames"]
    history = []
    for _ in range(spec["ppo_passes"]):
        permutation = rng.permutation(len(frames))
        for start in range(0, len(frames), spec["minibatch"]):
            ids = permutation[start : start + spec["minibatch"]]
            x, mask = pack([frames[j] for j in ids])
            scores, value, _, _, cohort = model.outputs(x, mask)
            pi, logp = behavior(scores, mask, temperature, epsilon)
            index = torch.arange(len(ids))
            selected = batch["actions"][ids]
            log_ratio = logp[index, selected] - batch["logp"][ids]
            ratio = log_ratio.exp()
            adv = batch["advantage"][ids]
            w = batch["weight"][ids]
            actor = -(w * torch.minimum(ratio * adv, ratio.clamp(0.82, 1.18) * adv)).mean()
            value_loss = (w * F.smooth_l1_loss(value, batch["value"][ids], reduction="none")).mean()
            entropy = -(w * (pi * logp).sum(1)).mean()
            gain = cohort[index, selected]
            target = batch["cohort"][ids]
            changed = batch["changed"][ids]
            errors = 0.5 * F.smooth_l1_loss(gain, target, reduction="none").mean(1)
            errors += 0.5 * (gain.sum(1) - target.sum(1)).square()
            return_loss = (w * changed * errors).sum() / (w * changed).sum().clamp_min(1.0)
            choices = rng.choice(len(witness), min(32, len(witness)), replace=False)
            sampled = [witness[k] for k in choices]
            scores_w, _ = model(*pack([f for f, _ in sampled]))
            imitation = F.cross_entropy(scores_w, torch.tensor([a for _, a in sampled]))
            loss = actor + 0.22 * value_loss + 0.34 * return_loss + 0.09 * imitation - 0.012 * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite counterfactual PPO update")
            optimizer.step()
            history.append(
                [
                    float(v.detach())
                    for v in (
                        actor,
                        value_loss,
                        return_loss,
                        imitation,
                        entropy,
                        norm,
                        ((ratio - 1) - log_ratio).mean(),
                    )
                ]
            )
    names = (
        "actor_loss",
        "critic_loss",
        "cross_shop_loss",
        "tree_loss",
        "entropy",
        "gradient_norm",
        "approx_kl",
    )
    return dict(zip(names, np.mean(history, axis=0), strict=True), optimizer_steps=len(history))
