"""Verify executable options, counterfactual isolation and an equal-budget ablation."""
from dataclasses import replace

import numpy as np
import torch

from agent.neural_continuation import ContinuationMLP, continuation_outcomes, pack_parameters
from agent.option_search import fixed_option_parameters, option_outcomes, option_values
from agent.recourse_features import public_catalog
from agent.recourse_scenarios import _Scenarios, paired_futures
from configs.config import Config
from data.generator import Instance
from environment.env import IN_PROCESS, WAITING
from environment.interfaces import Dispatch, Wait
from environment.public import SchedulingEnv


def _state(busy=False, alternate=False):
    if busy:
        rng = np.random.default_rng(3100)
        proc = np.zeros((9, 6))
        for j in range(3):
            proc[j::3, 2 * j:2 * j + 2] = rng.integers(1, 9, (3, 2))
        p = rng.integers(0, 3, 7)
        fast = np.where(proc > 0, proc, np.inf).min(axis=1).reshape(3, 3).sum(axis=1)
        a = np.zeros(7)
        d = fast[p] * rng.uniform(1.15, 2.5, len(p))
        sizes, scale = (2, 2, 2), float(fast.mean())
    else:
        proc = np.array([[1., 5., 0., 0.], [0., 0., 3., 1.], [3., 1., 0., 0.],
                         [0., 0., 1., 5.], [1., 0., 0., 0.], [0., 0., 0., 7.]])
        p, a, d = [0, 1, 2, 0], [0., 0., .5, 2.], [4., 4., 12., 9.]
        if alternate:
            p, a, d = [2, 0, 2, 1], [8., 0., 17., 0.], [19., 4., 31., 4.]
        sizes, scale = (2, 2), 4.
    inst = Instance("synthetic", "test", 3, len(sizes), sizes, proc, np.asarray(p), np.asarray(a), np.asarray(d),
                    {"DDT": scale})
    cfg = Config(dict(action_space=dict(exposure="hopeful_first", exposure_threshold=1.5, allow_noop=True),
                      episode=dict(max_decision_steps=1000)))
    return SchedulingEnv(inst, cfg).public_state()


def _parameters():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return pack_parameters(ContinuationMLP())


def test_actual_option_actions_replay_and_hidden_suffixes_do_not_change_decisions():
    state, packed = _state(), _parameters()
    draws = paired_futures(state, public_catalog(state))
    active = np.flatnonzero((state.status == WAITING) | (state.status == IN_PROCESS))
    for s, new in enumerate(draws.count):
        target = np.r_[active, np.arange(len(state.status), len(state.status) + new)]
        for a in range(len(state.raw_actions)):
            raw, trace, work = option_outcomes(state, packed, draws=draws, audit=(s, a, 4))
            env = state.fork(draws.product[s, :new], state.now + draws.arrival[s, :new],
                             state.now + draws.due[s, :new])
            for t, order, machine in trace:
                assert abs(env.now - state.now - t) <= 1e-9
                env.step(Wait() if order < 0 else Dispatch(int(target[int(order)]), int(machine)))
            assert env.done and not env.truncated
            assert raw[s, a, 4, 0] == (env.order_outcome[target] == 1).sum()
            assert raw[s, a, 4, 4] == (env.order_outcome[target[len(active):]] == 1).sum()
            assert raw[s, a, 4, 6] == len(trace) - 1
            assert work["inner_rollouts"] == 4 * work["distinct_inner_actions"]
            assert work["executed_searches"] == work["unique_public_prefixes"] + work["prefix_cache_hits"]
    two_suffixes = _Scenarios(np.array([0, 1, 1]), np.array([[0], [0], [2]]),
                              np.array([[0.], [3.], [3.]]), np.array([[0.], [6.], [30.]]))
    for a in range(len(state.raw_actions)):
        prefixes = []
        for s in (1, 2):
            _, trace, _ = option_outcomes(state, packed, draws=two_suffixes, audit=(s, a, 4))
            prefixes.append(trace[trace[:, 0] < 3.])
        np.testing.assert_array_equal(*prefixes)
    x = option_values(state, packed)
    np.testing.assert_array_equal(x, option_values(_state(alternate=True), packed))
    np.testing.assert_allclose(x[::-1], option_values(replace(state, raw_actions=tuple(reversed(state.raw_actions))),
                                                       packed), atol=1e-6)


def test_first_option_equates_to_all_independently_replayed_feasible_pairs():
    state, weights = _state(busy=True), _parameters()
    empty = _Scenarios(np.array([0]), np.zeros((1, 1), dtype=np.int32), np.zeros((1, 1)), np.zeros((1, 1)))
    a = 0
    direct, _, _ = continuation_outcomes(state, weights, draws=empty)
    incumbent = max(range(4), key=lambda e: (direct[0, a, e, 1], direct[0, a, e, 0]))
    _, trace, _ = continuation_outcomes(state, weights, draws=empty, audit=(0, a, incumbent))
    branch = state.fork([], [], [])
    _, machine, order = state.raw_actions[a]
    branch.step(Dispatch(order, machine))
    sub = branch.public_state()
    assert sub.now == state.now and len(sub.raw_actions) > 1
    _, k, m = trace[1]
    anchor = next(i for i, (task, machine, o) in enumerate(sub.raw_actions)
                  if (k < 0 and task < 0) or (task >= 0 and sub.original_ids[o] == k and machine == m))
    options, _, _ = continuation_outcomes(sub, weights, draws=empty)
    floor = options[0, anchor, incumbent, 0]
    allowed = options[0, :, :, 0] >= floor
    improvement = options[0, :, :, 1][allowed].max() - options[0, anchor, incumbent, 1]
    executed, _, _ = option_outcomes(state, weights, draws=empty, width=32, depth=1)
    np.testing.assert_allclose(executed[0, a, 4, 1], direct[0, a, incumbent, 1] + improvement, atol=1e-8)
    assert executed[0, a, 4, 0] >= direct[0, a, incumbent, 0]


def test_none_has_identical_budget_path_and_scorer_can_change_executed_count():
    state, learned = _state(busy=True), _parameters()
    fixed, _, work = option_outcomes(state, None)
    identical, _, same_work = option_outcomes(state, fixed_option_parameters())
    np.testing.assert_array_equal(fixed, identical)
    assert work == same_work
    actual, _, learned_work = option_outcomes(state, learned)
    np.testing.assert_array_equal(actual[:, :, :3], fixed[:, :, :3])
    assert actual.shape == fixed.shape and learned_work["outer_rollouts"] == work["outer_rollouts"]
    assert np.any(actual[:, :, 4, 0] != fixed[:, :, 4, 0])
    for raw in (actual, fixed):
        assert np.all(raw[0, :, 4, 1] >= raw[0, :, :4, 1].max(axis=1) - 1e-8)
