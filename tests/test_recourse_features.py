"""Public input isolation, action alignment, and paired event-clock replay."""
from dataclasses import replace

import numpy as np

from agent.recourse_features import FEATURE_DIM, PRIOR_INDEX, encode_public, feature_names, public_catalog
from agent.recourse_scenarios import paired_futures, scenario_outcomes
from configs.config import Config
from data.generator import Instance
from environment.interfaces import Dispatch
from environment.public import SchedulingEnv


def _shop(products, arrivals, deadlines):
    proc = np.array([[1., 5., 0., 0.], [0., 0., 3., 1.], [3., 1., 0., 0.],
                     [0., 0., 1., 5.], [1., 0., 0., 0.], [0., 0., 0., 7.]])
    instance = Instance("synthetic", "test", 3, 2, (2, 2), proc, np.asarray(products),
                        np.asarray(arrivals), np.asarray(deadlines), {"DDT": 4.0})
    cfg = Config(dict(action_space=dict(exposure="edd", exposure_threshold=1.0, allow_noop=True),
                      episode=dict(max_decision_steps=500)))
    return SchedulingEnv(instance, cfg)


def test_public_rows_hide_suffix_and_preserve_candidate_permutation():
    left = _shop([0, 1, 2, 0], [0., 0., .5, 2.], [4., 4., 12., 9.]).public_state()
    # Different unrevealed orders and original indices, same arrived prefix.
    right = _shop([2, 0, 2, 1], [6., 0., 14., 0.], [11., 4., 50., 4.]).public_state()
    assert tuple(left.original_ids) != tuple(right.original_ids)
    assert left.raw_actions == right.raw_actions
    assert feature_names[PRIOR_INDEX] == "recourse_prior"
    flipped = replace(left, raw_actions=tuple(reversed(left.raw_actions)))
    for level in (1, 2):
        x = encode_public(left, level)
        assert x.shape == (len(left.raw_actions), FEATURE_DIM) and x.dtype == np.float32
        assert np.isfinite(x).all()
        np.testing.assert_array_equal(x, encode_public(right, level))
        np.testing.assert_allclose(x[::-1], encode_public(flipped, level), atol=1e-6)
        if level == 1:
            assert not x[:, 29:].any()
        else:
            assert np.any(x[:, 29] > 0)


def test_paired_branch_statistics_match_official_events():
    env = _shop([0, 1, 2, 0], [0., 0., .5, 2.], [4., 4., 12., 9.])
    saw_wait = saw_future = False
    while not env.done:
        state = env.public_state()
        catalog = public_catalog(state)
        draws = paired_futures(state, catalog)
        audit = (int(np.argmax(draws.count)), 0, 1)
        native, trace = scenario_outcomes(state, catalog, draws, audit=audit)
        official, official_trace = scenario_outcomes(state, catalog, draws, audit=audit, reference=True)
        np.testing.assert_allclose(native, official, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(trace, official_trace, rtol=0.0, atol=1e-9)
        saw_wait |= any(task < 0 for task, _, _ in state.raw_actions)
        saw_future |= np.any(draws.count > 0)
        _, machine, order = state.raw_actions[0]
        env.step(Dispatch(int(state.original_ids[order]), machine))
    assert saw_wait and saw_future
