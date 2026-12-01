"""Anchor equivalence, same-arrival pairing, public isolation and release observations."""
from dataclasses import replace

import numpy as np

from agent.dispatch_redesign import _KnownRollout, _catalog, _fluid_prices
from agent.event_frontier import encode_frontier, frontier_design, frontier_outcomes
from agent.recourse_features import public_catalog
from configs.config import Config
from data.generator import Instance
from environment.interfaces import Dispatch
from environment.public import SchedulingEnv


def _env(shifted=False):
    proc = np.array([[1., 5., 0., 0.], [0., 0., 3., 1.], [3., 1., 0., 0.],
                     [0., 0., 1., 5.], [1., 0., 0., 0.], [0., 0., 0., 7.]])
    products, arrivals, due = ([0, 1, 2, 0], [0., 0., .5, 2.], [4., 4., 12., 9.])
    if shifted:
        products, arrivals, due = ([2, 0, 2, 1], [3., 0., 14., 0.], [18., 4., 30., 4.])
    inst = Instance("synthetic", "test", 3, 2, (2, 2), proc, np.array(products),
                    np.array(arrivals), np.array(due), {"DDT": 4.0})
    cfg = Config(dict(action_space=dict(exposure="edd", exposure_threshold=1.0, allow_noop=True),
                      episode=dict(max_decision_steps=1000)))
    return SchedulingEnv(inst, cfg)


def _known_value(state):
    table = np.asarray(state.instance.proc_times, dtype=np.float64)
    key = table.shape, state.instance.stage_count, table.tobytes()
    rule = _KnownRollout(state, _catalog(*key), _fluid_prices(*key))
    values = []
    for t, m, o in state.raw_actions:
        first = (-1, -1) if t < 0 else (rule.local[o], m)
        u = sorted(rule.evaluate(first, expert) for expert in ("urgency", "work", "capacity"))
        values.append(.75 * u[-1][0] + .25 * u[1][0])
    return np.asarray(values) - np.mean(values)


def test_anchor_release_and_paired_differences_match_environment():
    env = _env()
    saw_wait = saw_two_orders = saw_delay = False
    while not env.done:
        state = env.public_state()
        cat = public_catalog(state)
        design, weights = frontier_design(state, cat)
        assert np.isclose(weights.sum(), 1.0) and np.all(weights > 0)
        assert set(design.product[design.count == 1, 0]) == set(range(state.instance.product_count))
        saw_two_orders |= np.any(design.count == 2)
        key = (len(design.count) - 1, 0, 1)
        native, trace, work = frontier_outcomes(state, cat, design, audit=key)
        official, reference_trace, _ = frontier_outcomes(state, cat, design, audit=key, reference=True)
        np.testing.assert_allclose(native, official, atol=1e-9, rtol=1e-10)
        np.testing.assert_allclose(trace, reference_trace, atol=1e-9, rtol=0)
        assert work["rollouts"] == len(design.count) * len(state.raw_actions) * 3
        assert work["arrival_observations"] == design.count.sum() * len(state.raw_actions) * 3
        x = encode_frontier(state)
        np.testing.assert_allclose(x[:, 28], _known_value(state), atol=2e-6)
        saw_wait |= np.any(x[:, 0] == 1)
        saw_delay |= np.any(x[:, 32:34] > 0)
        _, m, o = state.raw_actions[0]
        env.step(Dispatch(int(state.original_ids[o]), m))
    assert saw_two_orders and saw_wait and saw_delay


def test_frontier_ignores_real_future_and_respects_action_order():
    state, other = _env().public_state(), _env(shifted=True).public_state()
    assert tuple(state.original_ids) != tuple(other.original_ids)
    x = encode_frontier(state)
    assert x.dtype == np.float32 and x.shape == (len(state.raw_actions), 40)
    np.testing.assert_array_equal(x, encode_frontier(other))
    flipped = replace(state, raw_actions=tuple(reversed(state.raw_actions)))
    np.testing.assert_allclose(x[::-1], encode_frontier(flipped), atol=1e-6)
