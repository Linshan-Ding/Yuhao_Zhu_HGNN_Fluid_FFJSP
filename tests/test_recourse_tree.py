"""Check conditional search against official event trajectories and uncoupled hidden suffixes."""
from dataclasses import replace

import numpy as np

from agent.recourse_features import public_catalog
from agent.recourse_scenarios import _Scenarios, paired_futures, scenario_outcomes
from agent.recourse_tree import encode_tree, tree_outcomes
from configs.config import Config
from data.generator import Instance
from environment.interfaces import Dispatch
from environment.public import SchedulingEnv


def _shop():
    p = np.array([[1., 5., 0., 0.], [0., 0., 3., 1.], [3., 1., 0., 0.],
                  [0., 0., 1., 5.], [1., 0., 0., 0.], [0., 0., 0., 7.]])
    instance = Instance("synthetic", "test", 3, 2, (2, 2), p, np.array([0, 1, 2, 0]),
                        np.array([0., 0., .5, 2.]), np.array([4., 4., 12., 9.]), {"DDT": 4.0})
    config = Config(dict(action_space=dict(exposure="edd", exposure_threshold=1.0, allow_noop=True),
                         episode=dict(max_decision_steps=500)))
    return SchedulingEnv(instance, config)


def test_conditional_improvement_matches_event_replay():
    env = _shop()
    changed = gained = False
    while not env.done:
        state = env.public_state()
        cat = public_catalog(state)
        draws = paired_futures(state, cat)
        native, trace, _ = tree_outcomes(state, cat, draws, audit=(1, 0, 1))
        official, official_trace, _ = tree_outcomes(state, cat, draws, audit=(1, 0, 1), reference=True)
        np.testing.assert_allclose(native, official, atol=1e-9, rtol=1e-10)
        np.testing.assert_allclose(trace, official_trace, atol=1e-9, rtol=0)
        assert np.all(native[:, :, :, 6] >= 0)
        # On the known-only anchor the measured local gain equals the actual
        # difference in final count for exactly the same first action and expert.
        fixed, _ = scenario_outcomes(state, cat, draws)
        np.testing.assert_array_equal(native[0, :, :, 0] - fixed[0, :, :, 0], native[0, :, :, 6])
        changed |= np.any(native[:, :, :, 7] > 0)
        gained |= np.any(native[:, :, :, 6] > 0)
        _, m, o = state.raw_actions[0]
        env.step(Dispatch(int(state.original_ids[o]), m))
    assert changed and gained


def test_conditional_decisions_ignore_unrevealed_scenario_suffix():
    state = _shop().public_state()
    cat = public_catalog(state)
    draws = _Scenarios(np.array([1, 1]), np.array([[0], [2]]),
                       np.array([[3.], [3.]]), np.array([[8.], [30.]]))
    for a in range(len(state.raw_actions)):
        for expert in range(3):
            _, first, _ = tree_outcomes(state, cat, draws, audit=(0, a, expert))
            _, second, _ = tree_outcomes(state, cat, draws, audit=(1, a, expert))
            np.testing.assert_array_equal(first[first[:, 0] < 3.0], second[second[:, 0] < 3.0])
    x = encode_tree(state)
    assert x.shape == (len(state.raw_actions), 40) and x.dtype == np.float32
    flipped = replace(state, raw_actions=tuple(reversed(state.raw_actions)))
    np.testing.assert_allclose(encode_tree(flipped), x[::-1], atol=1e-6)
