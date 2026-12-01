"""Causal and legal actions for the new policy and paired, seed-balanced pilot estimates."""
from pathlib import Path

import numpy as np
import pytest

from agent.dispatch_redesign import LegalRolloutPolicy, ReservationPolicy
from configs.experiment import config, environment_config
from data.generator import Instance
from environment.interfaces import Dispatch, Wait
from environment.public import SchedulingEnv


def workcell(arrivals, dues):
    instance = Instance('private-id', 'private-tier', 1, 1, (2,), np.array([[10, 2]], dtype=np.float32),
                        np.zeros(len(dues), dtype=np.int64), np.array(arrivals, dtype=float),
                        np.array(dues, dtype=float), {'DDT': 10.})
    return SchedulingEnv(instance, environment_config(config(True)))


@pytest.mark.parametrize('policy_cls', [ReservationPolicy, LegalRolloutPolicy])
def test_causal_wait_and_replan_without_side_effects(policy_cls):
    # Identical prefixes, different hidden suffixes. Waiting is essential for the urgent second order.
    a = workcell([0, .25, 3.5], [5, 5, 30])
    b = workcell([0, .25, 20, 22], [5, 5, 30, 40])
    policy = policy_cls()
    for env in (a, b):
        env.step(Dispatch(0, 1))
        assert env.now == .25
        state = env.public_state()
        released = tuple(state.machine_free)
        assert state.instance.order_count == 2 and state.instance.instance_id == 'public'
        assert policy.act_public(state) == policy.act_public(state) == Wait()
        assert tuple(env.machine_free_at) == released and env.step_count == 1
        env.step(Wait())
        assert policy.act_public(env.public_state()) == Dispatch(1, 1)
        with pytest.raises((TypeError, ValueError)):
            policy.act_public(env)
    assert a.step_count == b.step_count == 2


def test_effect_estimates_use_cases_and_seed_means(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    from compare_redesign_pilot import CELLS, effects
    cases = [dict(cell=c) for c in range(len(CELLS)) for _ in range(3)]
    def sample(values):
        return [dict(cell=c['cell'], eta=values[i % 3], decision_seconds=.02, steps=2)
                for i, c in enumerate(cases)]
    data = {('design', 'r02'): [sample([.5, .5, .75])],
            ('matched', 'full'): [sample([.5, 0., .5]), sample([.5, .5, .5]), sample([.5, .25, .5])]}
    ref = next(r for r in effects(cases, data, 2) if r['family'] == 'matched')
    assert (ref['wins'], ref['ties'], ref['losses'], ref['cells_won']) == (36, 18, 0, 18)
    assert ref['lead'] == pytest.approx(1/6)
    assert ref['ci_lo'] < ref['lead'] < ref['ci_hi']
    assert ref['decision_ms'] == pytest.approx(10)
