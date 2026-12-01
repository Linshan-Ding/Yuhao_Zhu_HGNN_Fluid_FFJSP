"""Replay each known-order rollout in the scheduling environment on a small shop."""
import numpy as np
import pytest

from agent.dispatch_redesign import LegalRolloutPolicy, _KnownRollout, _catalog, _fluid_prices
from configs.config import Config
from data.generator import Instance
from environment.interfaces import Dispatch, Wait
from environment.public import SchedulingEnv


class _RecordingRollout(_KnownRollout):
    def trace(self, first, expert):
        self.decisions = [(self.origin, first)]
        _, new_completions = self.evaluate(first, expert)
        return self.decisions, new_completions

    def _choose(self, stages, ready, free, now, expert):
        action = super()._choose(stages, ready, free, now, expert)
        if action is not None:
            self.decisions.append((now, action))
        return action


def test_known_order_rollouts_match_legal_event_replay():
    # Each product prefers a different machine at each of the two stages.
    proc = np.array([[1., 5., 0., 0.], [0., 0., 3., 1.],
                     [3., 1., 0., 0.], [0., 0., 1., 5.]])
    instance = Instance("synthetic", "test", 2, 2, (2, 2), proc,
                        np.array([0, 1, 0, 1, 0, 1]), np.array([0., 0., .25, .7, .8, 1.3]),
                        np.array([4., 3., 3., 4.2, 7., 6.]), {"DDT": 2.0})
    config = Config(dict(action_space=dict(exposure="edd", exposure_threshold=1.0, allow_noop=True),
                         episode=dict(max_decision_steps=1000)))
    env, policy = SchedulingEnv(instance, config), LegalRolloutPolicy()
    key = proc.shape, instance.stage_count, proc.tobytes()
    catalog, prices = _catalog(*key), _fluid_prices(*key)
    saw_wait = saw_running_final = False
    while not env.done:
        state = env.public_state()
        # Final operations started before the snapshot enter the true terminal
        # count. The rollout scores only rewards earned by subsequent dispatches.
        running_final = sum(
            1 for m, o in enumerate(state.machine_busy)
            if o >= 0 and state.stage[o] + 1 == instance.stage_count
            and state.machine_free[m] <= state.instance.due_dates[o] + 1e-9
        )
        saw_running_final |= running_final > 0
        rollout = _RecordingRollout(state, catalog, prices)
        public_order = {k: o for o, k in rollout.local.items()}
        for task, machine, order in state.raw_actions:
            first = (-1, -1) if task < 0 else (rollout.local[order], machine)
            for expert in ("urgency", "work", "capacity"):
                decisions, new_completions = rollout.trace(first, expert)
                branch = state.fork([], [], [])
                for now, (k, m) in decisions:
                    assert not branch.done
                    assert branch.now == pytest.approx(now, abs=1e-9, rel=0)
                    # step enforces order readiness, machine availability,
                    # eligibility, and the exact wait-for-a-faster-machine rule.
                    branch.step(Wait() if k < 0 else Dispatch(public_order[k], m))
                    saw_wait |= k < 0
                assert branch.done and not branch.truncated
                assert branch.n_completed == state.completed + running_final + new_completions
        env.step(policy.act_public(state))
    assert saw_wait and saw_running_final
