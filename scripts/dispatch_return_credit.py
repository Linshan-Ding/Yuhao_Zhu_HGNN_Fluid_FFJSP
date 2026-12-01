"""Assign realized order gains to the dispatches of an entire scheduling trajectory."""
from dataclasses import dataclass

import numpy as np

from agent.tree_baseline import conservative_choice
from attribute_drl_dispatch import terminal_count
from build_policy_consistent_returns import settle
from environment.env import NOT_ARRIVED
from environment.public import SchedulingEnv


@dataclass
class TrajectoryCredit:
    reference_completed: int
    completed: int
    gains: list
    contested_choices: list
    decisions: list
    replay_steps: int
    suffix_steps: int


class ReferenceContinuation:
    """One fixed order stream and one public reference policy own a private suffix cache."""

    def __init__(self, shop, cfg, menus):
        self.shop = shop
        self.cfg = cfg
        self.menus = menus
        self.memo = {}
        env = SchedulingEnv(shop, cfg)
        if env.done:
            raise ValueError('An order stream must have at least one legal decision')
        first = self.reference_action(env)
        self.initial, self.reference_steps, _ = settle(env.state_dict(), first, menus, self.memo)

    def reference_action(self, env):
        if len(env.candidate_actions()) == 1:
            return 0
        return conservative_choice(self.menus.get(env.public_state())[1])

    def trace(self, actions):
        """Settle realized returns after the actor has committed its complete action trace.

        G_t is the vector of terminal order outcomes after t trajectory actions and a switch to
        the reference. Consecutive vectors agree wherever both policies select the same action.
        The remaining differences telescope separately for each order, including skipped orders.
        """
        env = SchedulingEnv(self.shop, self.cfg)
        last = self.initial
        per_order = np.zeros(self.shop.order_count, dtype=np.int32)
        gains, choices, changes = [], [], []
        auxiliary = 0
        for position, raw_action in enumerate(actions):
            if env.done:
                raise ValueError('Actions extend past the terminal order stream')
            raw = env.candidate_actions()
            actual = raw.index(tuple(raw_action))
            if len(raw) > 1:
                choices.append((position, actual))
            reference = self.reference_action(env)
            gain = 0
            if actual != reference:
                outcomes, steps, _ = settle(env.state_dict(), actual, self.menus, self.memo)
                auxiliary += steps
                paid = outcomes.astype(np.int32) - last
                per_order += paid
                gain = int(paid.sum())
                seen = env.status != NOT_ARRIVED
                changes.append(dict(step=position, chosen=actual, reference=reference,
                                    arrived_gain=int(paid[seen].sum()), future_gain=int(paid[~seen].sum()),
                                    gained_orders=np.flatnonzero(paid > 0).tolist(),
                                    lost_orders=np.flatnonzero(paid < 0).tolist(),
                                    suffix_steps=steps))
                last = outcomes
            gains.append(gain)
            env.step(raw[actual])
        completed = terminal_count(env)
        if (not np.array_equal(last, env.order_outcome)
                or not np.array_equal(per_order, env.order_outcome - self.initial)
                or sum(gains) != completed - int(self.initial.sum())):
            raise ValueError('The attributed returns disagree with the actual terminal orders')
        return TrajectoryCredit(int(self.initial.sum()), completed, gains, choices, changes, env.step_count, auxiliary)
