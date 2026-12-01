"""Independently enumerate the official simulator's legal tree on a synthetic shop."""
from dataclasses import replace

import numpy as np

from agent.belief_beam import beam_outcomes, encode_beam
from agent.dispatch_redesign import _KnownRollout, _catalog, _fluid_prices
from configs.config import Config
from data.generator import Instance
from environment.interfaces import Dispatch, Wait
from environment.public import SchedulingEnv


def _public(alternate_suffix=False):
    proc = np.array([[1., 4., 0.], [0., 0., 2.], [4., 1., 0.], [0., 0., 1.]])
    products, arrivals, due = [0, 1, 0, 1], [0., 0., 0., 7.], [5., 4.5, 6., 20.]
    if alternate_suffix:
        products, arrivals, due = [1, 0, 1, 0], [18., 0., 0., 0.], [30., 5., 4.5, 6.]
    inst = Instance("synthetic", "test", 2, 2, (2, 1), proc, np.array(products),
                    np.array(arrivals), np.array(due), {"DDT": 3.})
    cfg = Config(dict(action_space=dict(exposure="edd", exposure_threshold=1.0, allow_noop=True),
                      episode=dict(max_decision_steps=1000)))
    return SchedulingEnv(inst, cfg).public_state()


def _exhaustive(state):
    table = np.asarray(state.instance.proc_times, dtype=np.float64)
    key = table.shape, state.instance.stage_count, table.tobytes()
    prices = _fluid_prices(*key)
    legacy = _KnownRollout(state, _catalog(*key), prices)
    root_clock, scale = state.now, state.t_ref
    memo = {}
    waits = 0

    def action_value(snapshot, raw):
        nonlocal waits
        t, m, o = raw
        branch = snapshot.fork([], [], [])
        credit = 0.0
        count = 0
        if t < 0:
            action = Wait()
            waits += 1
        else:
            action = Dispatch(o, m)
            duration = float(table[t, m])
            credit -= legacy.pressure * .8 * duration * prices.machine[m]
            end = snapshot.now + duration
            if snapshot.stage[o] + 1 == state.instance.stage_count and end <= snapshot.instance.due_dates[o] + 1e-9:
                count = 1
                credit += 1 + .12 * scale / (scale + end - root_clock)
        branch.step(action)
        if branch.done:
            assert not branch.truncated
            clearance = np.dot(prices.machine, np.maximum(branch.machine_free_at - root_clock, 0))
            return count, credit - legacy.pressure * .2 * clearance
        nxt = branch.public_state()
        key = (nxt.now, nxt.status.tobytes(), nxt.stage.tobytes(), nxt.machine_free.tobytes(), nxt.machine_busy.tobytes())
        if key not in memo:
            children = [action_value(nxt, candidate) for candidate in nxt.raw_actions]
            memo[key] = (max(v[0] for v in children), max(v[1] for v in children))
        n, v = memo[key]
        return count + n, credit + v

    exact = np.array([action_value(state, raw) for raw in state.raw_actions])
    shallow = []
    for t, m, o in state.raw_actions:
        first = (-1, -1) if t < 0 else (legacy.local[o], m)
        values = sorted(legacy.evaluate(first, e) for e in ("urgency", "work", "capacity"))
        shallow.append(.75 * values[-1][0] + .25 * values[1][0])
    return exact, shallow, waits


def test_beam_bounds_and_deep_completion_against_official_exhaustion():
    state = _public()
    exact, shallow, waits = _exhaustive(state)
    assert waits > 0
    narrow = beam_outcomes(state, width=1, depth=1)
    assert np.all(narrow[:, 4] <= exact[:, 0]) and np.all(exact[:, 0] <= narrow[:, 5])
    assert np.all(narrow[:, 2] <= exact[:, 1] + 1e-9) and np.all(exact[:, 1] <= narrow[:, 3] + 1e-9)
    deep = beam_outcomes(state, width=256, depth=32)
    np.testing.assert_array_equal(deep[:, 4], exact[:, 0])
    np.testing.assert_array_equal(deep[:, 5], exact[:, 0])
    np.testing.assert_allclose(deep[:, 2], exact[:, 1], atol=1e-9)
    np.testing.assert_allclose(deep[:, 3], exact[:, 1], atol=1e-9)
    np.testing.assert_allclose(deep[:, 1], shallow, atol=1e-9)
    assert deep[:, 15].max() >= 3
    assert np.all(deep[:, 0] >= deep[:, 1] - 1e-10)


def test_beam_uses_only_public_data_and_preserves_action_order():
    state, other = _public(), _public(alternate_suffix=True)
    assert tuple(state.original_ids) != tuple(other.original_ids)
    x = encode_beam(state)
    assert x.shape == (len(state.raw_actions), 40) and x.dtype == np.float32
    np.testing.assert_array_equal(x, encode_beam(other))
    reversed_state = replace(state, raw_actions=tuple(reversed(state.raw_actions)))
    np.testing.assert_allclose(x[::-1], encode_beam(reversed_state), atol=1e-6)
