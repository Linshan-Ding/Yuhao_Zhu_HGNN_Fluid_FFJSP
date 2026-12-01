"""Frozen learned parameters must actually control legal counterfactual continuations."""
from dataclasses import replace

import numpy as np
import torch

from agent.dispatch_redesign import _KnownRollout, _catalog
from agent.event_frontier import _price_for
from agent.neural_continuation import (ContinuationMLP, POLICY_NAMES, continuation_outcomes, continuation_values,
                                      local_features, native_logits, pack_parameters, summarize_values, torch_logits)
from agent.recourse_features import public_catalog
from agent.recourse_scenarios import _Scenarios, paired_futures
from configs.config import Config
from data.generator import Instance
from environment.env import IN_PROCESS, WAITING
from environment.interfaces import Dispatch, Wait
from environment.public import SchedulingEnv


def _shop(scale=1., hidden=False):
    proc = np.array([[1., 5., 0., 0.], [0., 0., 3., 1.], [3., 1., 0., 0.],
                     [0., 0., 1., 5.], [1., 0., 0., 0.], [0., 0., 0., 7.]]) * scale
    p, a, d = [0, 1, 2, 0], [0., 0., .5, 2.], [4., 4., 12., 9.]
    if hidden:
        p, a, d = [2, 0, 1, 1], [7., 0., 9., 0.], [22., 4., 13., 4.]
    inst = Instance("synthetic", "test", 3, 2, (2, 2), proc, np.array(p), np.array(a) * scale,
                    np.array(d) * scale, {"DDT": 4.0 * scale})
    cfg = Config(dict(action_space=dict(exposure="hopeful_first", exposure_threshold=1.5, allow_noop=True),
                      episode=dict(max_decision_steps=1000)))
    return SchedulingEnv(inst, cfg)


def _policy(sign):
    policy = ContinuationMLP()
    with torch.no_grad():
        for p in policy.parameters():
            p.zero_()
        policy.hidden.weight[0, 2] = 1.
        policy.readout.weight[0, 0] = sign
    return policy


def _official(state, policy, draws, s, a, e):
    inst, cat = state.instance, public_catalog(state)
    prices = _price_for(state, cat)
    legacy = _catalog(cat.durations.shape, inst.stage_count, cat.durations.tobytes())
    active = np.flatnonzero((state.status == WAITING) | (state.status == IN_PROCESS))
    new = draws.count[s]
    env = state.fork(draws.product[s, :new], state.now + draws.arrival[s, :new], state.now + draws.due[s, :new])
    targets = np.r_[active, np.arange(len(state.status), len(state.status) + new)]
    compact = {int(o): i for i, o in enumerate(targets)}
    t, m, o = state.raw_actions[a]
    action = Wait() if t < 0 else Dispatch(o, m)
    paid = np.zeros(len(env.status))
    prompt = 0.0
    for i, k in enumerate(state.machine_busy):
        if k >= 0 and state.stage[k] + 1 == inst.stage_count and state.machine_free[i] <= inst.due_dates[k] + 1e-9:
            prompt += state.t_ref / (state.t_ref + state.machine_free[i] - state.now)
    waits = scored = candidates = 0
    trace = []
    while not env.done:
        wait = isinstance(action, Wait)
        k, m = (-1, -1) if wait else (compact[action.order], action.machine)
        waits += bool(trace) and wait
        trace.append((env.now - state.now, k, m))
        if not wait:
            o = action.order
            task = env.problem.task_of(o, int(env.stage[o]))
            duration = float(inst.proc_times[task, m])
            paid[o] += duration * prices.machine[m]
            end = env.now + duration
            if env.stage[o] + 1 == inst.stage_count and end <= env.inst.due_dates[o] + 1e-9:
                prompt += state.t_ref / (state.t_ref + end - state.now)
        env.step(action)
        if env.done:
            break
        public = env.public_state()
        if e == 3:
            if len(public.raw_actions) > 1:
                scored += 1
                candidates += len(public.raw_actions)
            with torch.no_grad():
                idx = int(torch_logits(policy, public).argmax())
            t, m, o = public.raw_actions[idx]
            action = Wait() if t < 0 else Dispatch(int(public.original_ids[o]), m)
        else:
            rule = _KnownRollout(public, legacy, prices)
            k, m = rule._choose(rule.stages, rule.ready, rule.free, env.now, POLICY_NAMES[e])
            if k < 0:
                action = Wait()
            else:
                o = next(i for i, idx in rule.local.items() if idx == k)
                action = Dispatch(int(public.original_ids[o]), m)
    good = env.order_outcome[targets] == 1
    count, work = int(good.sum()), float(paid.sum())
    clearance = np.dot(prices.machine, np.maximum(env.machine_free_at - state.now, 0))
    rho = (len(state.status) + 3.) * prices.takt / (state.now - inst.arrival_times.min() + 4 * prices.takt)
    value = count + .12 * prompt - .8 * rho / (1 + rho) * (.8 * work + .2 * clearance)
    return [count, value, paid[targets[~good]].sum(), work, good[len(active):].sum(), clearance,
            len(trace) - 1, waits, scored, candidates], trace


def test_paired_returns_and_side_steps_replay_in_official_environment():
    state, policy = _shop().public_state(), _policy(-2.)
    draws = paired_futures(state, public_catalog(state))
    key = (2, 1, 3)
    raw, trace, costs = continuation_outcomes(state, pack_parameters(policy), draws=draws, audit=key)
    for s, a, e in np.ndindex(raw.shape[:3]):
        row, actual_trace = _official(state, policy, draws, s, a, e)
        np.testing.assert_allclose(raw[s, a, e], row, atol=1e-9, rtol=0)
        if key == (s, a, e):
            np.testing.assert_allclose(trace, actual_trace, atol=1e-9)
    assert costs["rollouts"] == np.prod(raw.shape[:3])
    assert costs["branch_steps"] == costs["rollouts"] + costs["neural_suffix_steps"] + costs["rule_suffix_steps"]
    assert costs["neural_candidate_scores"] >= 2 * costs["neural_scoring_decisions"] > 0
    values = summarize_values(raw)
    np.testing.assert_allclose(values[:, 0] - values[:, 5], values[:, 6], atol=2e-6)
    assert np.all(values[:, 9] <= values[:, 6] + 1e-6)


def test_weight_intervention_gradient_scaling_and_public_isolation():
    state = _shop().public_state()
    short, long = _policy(-2.), _policy(+2.)
    packed = pack_parameters(short)
    scores = torch_logits(short, state)
    np.testing.assert_allclose(scores.detach().numpy(), native_logits(state, packed), atol=2e-6)
    scores.softmax(0)[0].backward()
    assert torch.count_nonzero(short.readout.weight.grad)
    short_out, _, _ = continuation_outcomes(state, packed)
    long_out, _, _ = continuation_outcomes(state, pack_parameters(long.state_dict()))
    np.testing.assert_array_equal(short_out[:, :, :3], long_out[:, :, :3])
    assert np.any(short_out[:, :, 3, 0] != long_out[:, :, 3, 0])
    x = local_features(state)
    np.testing.assert_allclose(x, local_features(_shop(scale=10.).public_state()), atol=2e-6)
    v = continuation_values(state, packed)
    other = _shop(hidden=True).public_state()
    assert tuple(state.original_ids) != tuple(other.original_ids)
    np.testing.assert_array_equal(x, local_features(other))
    np.testing.assert_array_equal(v, continuation_values(other, packed))
    flipped = replace(state, raw_actions=tuple(reversed(state.raw_actions)))
    np.testing.assert_allclose(v[::-1], continuation_values(flipped, packed), atol=2e-6)


def test_neural_suffix_cannot_read_later_synthetic_orders_and_ties_use_raw_order():
    state = _shop().public_state()
    policy = _policy(0.)
    draws = _Scenarios(np.array([0, 1, 1]), np.array([[0], [0], [2]]),
                       np.array([[0.], [3.], [3.]]), np.array([[0.], [6.], [30.]]))
    for a in range(len(state.raw_actions)):
        traces = []
        for s in (1, 2):
            _, audit, _ = continuation_outcomes(state, policy, draws=draws, audit=(s, a, 3))
            _, official = _official(state, policy, draws, s, a, 3)
            np.testing.assert_allclose(audit, official, atol=1e-9)
            traces.append(audit[audit[:, 0] < 3])
        np.testing.assert_array_equal(*traces)
