"""Verify the paired estimator, its cost controls, and visible-information boundary."""
from dataclasses import replace

import numpy as np
import torch

from agent.neural_continuation import continuation_outcomes
from agent.option_search import fixed_option_parameters, option_outcomes
from agent.paired_option_value import _nodes, _predict, paired_diagnostics, paired_frame, reference_score
from agent.recourse_features import public_catalog
from agent.search_value import search_features
from configs.config import Config
from data.generator import Instance
from environment.public import SchedulingEnv


def _state(alternate=False):
    proc = np.array([[1., 5., 0., 0.], [0., 0., 3., 1.], [3., 1., 0., 0.],
                     [0., 0., 1., 5.], [1., 0., 0., 0.], [0., 0., 0., 7.]])
    p, a, d = [0, 1, 2, 0], [0., 0., .5, 2.], [4., 4., 12., 9.]
    if alternate:
        p, a, d = [2, 0, 2, 1], [8., 0., 17., 0.], [19., 4., 31., 4.]
    inst = Instance("synthetic", "test", 3, 2, (2, 2), proc, np.array(p), np.array(a), np.array(d), {"DDT":4.})
    cfg = Config(dict(action_space=dict(exposure="hopeful_first", exposure_threshold=1.5, allow_noop=True),
                      episode=dict(max_decision_steps=1000)))
    return SchedulingEnv(inst, cfg).public_state()


SPEC = dict(demand_weight=.6, paired_replicates=2, paired_low_per_rep=4, paired_high_per_rep=2)


def test_multifidelity_formula_from_independent_full_low_and_high_replay():
    state = _state()
    base = search_features(state, SPEC)
    snapshot = base.copy()
    x, diag = paired_diagnostics(state, SPEC, base=base)
    np.testing.assert_array_equal(snapshot, base)
    np.testing.assert_array_equal(x[:, :29], base[:, :29])
    catalog = public_catalog(state)
    nodes = _nodes(31127, 2, 4)
    subset = np.array([0, 1, 4, 5])
    lo, _, _ = continuation_outcomes(state, fixed_option_parameters(), draws=_predict(state, catalog, nodes))
    hi, _, _ = option_outcomes(state, None, draws=_predict(state, catalog, nodes[subset]))
    anchor = base[:, 28].argmax()
    actions = np.arange(len(base))
    ctr = [max(range(4), key=lambda p: (lo[0, a, p, 1], lo[0, a, p, 0])) for a in actions]
    low = lo[1:, actions, ctr, 1] - lo[0, actions, ctr, 1]
    high = hi[1:, :, 4, 1] - hi[0, :, 4, 1]
    low -= low[:, [anchor]]
    high -= high[:, [anchor]]
    groups = np.array([low[:4].mean(0) + (high[:2] - low[[0, 1]]).mean(0),
                       low[4:].mean(0) + (high[2:] - low[[4, 5]]).mean(0)])
    excess = np.sign(base[:, 38]) * np.maximum(abs(base[:, 38]) - base[:, 39], 0)
    known = base[:, 28] - .6 * excess
    target = known - known[anchor] + .6 * groups
    np.testing.assert_allclose(x[:, 30], low.mean(0), atol=1e-6)
    np.testing.assert_allclose(x[:, 31], high.mean(0), atol=1e-6)
    np.testing.assert_allclose(x[:, 32], groups.mean(0), atol=1e-6)
    np.testing.assert_allclose(x[:, 33], target.std(0, ddof=1)/np.sqrt(2), atol=1e-6)
    np.testing.assert_allclose(x[:, 36], abs(high - low[subset]).mean(0), atol=1e-6)
    np.testing.assert_allclose(x[:, 38], target.mean(0), atol=1e-6)
    np.testing.assert_allclose(x[:, 39], target.min(0), atol=1e-6)
    np.testing.assert_allclose(diag["target_replicates"], target, atol=1e-6)
    assert diag["paired_nodes"] == 4 and diag["low_only_nodes"] == 4


def test_full_matching_collapses_to_high_estimate_and_fixed_ablation_matches_effort():
    state = _state()
    spec = dict(SPEC, paired_high_per_rep=4)
    x, d = paired_diagnostics(state, spec)
    identical, work = paired_diagnostics(state, spec, fixed_option_parameters())
    np.testing.assert_array_equal(x, identical)
    assert d["work"] == work["work"]
    np.testing.assert_allclose(x[:, 31], x[:, 32], atol=1e-6)
    assert d["low_only_nodes"] == d["work"]["low_only_steps"] == 0
    assert d["work"]["high_outer_steps"] + d["work"]["high_inner_steps"] == d["work"]["total_steps"]
    _, learned = paired_diagnostics(state, spec, np.zeros_like(fixed_option_parameters()))
    assert learned["paired_nodes"] == d["paired_nodes"]
    assert learned["work"]["high_outer_rollouts"] == d["work"]["high_outer_rollouts"]


def test_public_suffix_invariance_candidate_order_and_torch_numpy_reference():
    state, hidden = _state(), _state(alternate=True)
    assert tuple(state.original_ids) != tuple(hidden.original_ids)
    x = paired_frame(state, SPEC)
    assert x.dtype == np.float32 and x.shape == (len(state.raw_actions), 40)
    np.testing.assert_array_equal(x, paired_frame(hidden, SPEC))
    flipped = replace(state, raw_actions=tuple(reversed(state.raw_actions)))
    np.testing.assert_allclose(x[::-1], paired_frame(flipped, SPEC), atol=2e-6)
    couple = np.stack((x, x.copy()))
    couple[1, 1, 38], couple[1, 1, 39] = 1.5, .2
    mask = np.ones(couple.shape[:2], dtype=bool)
    mask[1, 0] = False
    actual = reference_score(torch.as_tensor(couple), torch.as_tensor(mask)).numpy()
    np.testing.assert_array_equal(actual, reference_score(couple, mask))
    assert actual[1, 1] == 1.5 and np.isneginf(actual[1, 0])
