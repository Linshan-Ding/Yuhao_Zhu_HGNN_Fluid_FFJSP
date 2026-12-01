"""Multi-fidelity common-random-number estimates relative to the incumbent legal move."""
from functools import lru_cache

import numpy as np
import torch

from agent.neural_continuation import continuation_outcomes
from agent.option_search import fixed_option_parameters, option_outcomes
from agent.recourse_features import FEATURE_DIM, PRIOR_INDEX, _local_features, feature_names, public_catalog
from agent.recourse_scenarios import _Scenarios
from environment.public import PublicSchedulingState


PAIRED_NAMES = feature_names[:28] + (
    "strong_incumbent_prior", "incumbent_relative_prior", "low_paired_marginal", "high_paired_marginal",
    "multifidelity_paired_marginal", "target_scramble_se", "direct_scorer_vs_rule_advantage",
    "executed_option_vs_rule_advantage", "mean_absolute_fidelity_disagreement", "positive_scramble_share",
    "paired_action_target", "worst_scramble_action_target",
)


@lru_cache(maxsize=32)
def _nodes(seed, groups, low):
    from scipy.stats import qmc

    exponent = int(low).bit_length() - 1
    return np.concatenate([qmc.Sobol(d=18, scramble=True, seed=seed + i).random_base2(exponent).reshape(-1, 6, 3)
                           for i in range(groups)])


def _predict(state, catalog, points):
    # Same public renewal, product-mix and due-allowance model as the incumbent.
    # Randomized integration nodes are independent of all environment seeds.
    inst = state.instance
    seen = inst.order_product
    age = state.now - float(inst.arrival_times.min())
    gap = (age + 6 * catalog.takt) / (len(seen) + 5)
    mix = (np.bincount(seen, minlength=inst.product_count) + 6) / (len(seen) + 6 * inst.product_count)
    ratios = np.sort((inst.due_dates - inst.arrival_times) / catalog.remaining[seen, 0])
    times = (-gap * np.log1p(-points[:, :, 0])).cumsum(axis=1)
    horizon = min(4.5 * gap, max(1.8 * gap, 1.4 * float(state.t_ref)))
    count = (times <= horizon).sum(axis=1)
    product = np.searchsorted(np.cumsum(mix), points[:, :, 1], side="right").clip(0, inst.product_count - 1)
    allowance = ratios[np.minimum((points[:, :, 2] * len(ratios)).astype(int), len(ratios) - 1)]
    blanks = np.zeros((1, times.shape[1]))
    return _Scenarios(np.r_[0, count].astype(np.int32), np.vstack((blanks, product)).astype(np.int32),
                      np.vstack((blanks, times)), np.vstack((blanks, times + allowance * catalog.remaining[product, 0])))


def _root_controller(raw):
    # One direct controller per candidate, selected on known orders only. The
    # high-fidelity option uses exactly this incumbent before its first conflict.
    values = raw[0, :, :4, 1]
    counts = raw[0, :, :4, 0]
    return np.where(values == values.max(axis=1, keepdims=True), counts, -np.inf).argmax(axis=1)


def _relative(matrix, anchor):
    return matrix - matrix[:, anchor, None]


def _dimensions(spec):
    groups = spec.get("paired_replicates", 4)
    low = spec.get("paired_low_per_rep", 8)
    high = spec.get("paired_high_per_rep", 2)
    if (not all(isinstance(x, int) for x in (groups, low, high)) or groups < 2 or high < 1 or low < high
            or (low & (low - 1)) or (high & (high - 1))):
        raise ValueError("Use at least two scrambles with nested positive power-of-two sample sizes")
    return groups, low, high


def paired_diagnostics(state, spec, parameters=None, base=None):
    """Return [A,40] and estimators, replicate values, and actual model-step accounting.

    The optional base must be the unmodified R5 search_features frame. Estimates
    are relative to that policy's greedy root action. The fixed fourth expert
    used for parameters=None has the identical native MLP shape and search path.
    """
    if not isinstance(state, PublicSchedulingState):
        raise TypeError("paired option values require a PublicSchedulingState")
    spec = {} if spec is None else spec
    groups, low, high = _dimensions(spec)
    width = spec.get("paired_width", 6)
    depth = spec.get("paired_depth", 2)
    seed = spec.get("paired_seed", 31127)
    weight = float(spec.get("demand_weight", .6))
    n = len(state.raw_actions)
    base_supplied = base is not None
    context = dict(width=width, depth=depth, seed=seed, scrambles=groups, low_per_scramble=low,
                   high_per_scramble=high, base_supplied=base_supplied,
                   work_scope="Additional paired model paths, excluding incumbent R5 feature construction")
    if base is not None and np.shape(base) != (n, FEATURE_DIM):
        raise ValueError("base must be the unmodified action-aligned R5 feature frame")
    empty_work = dict(low_only_steps=0, high_outer_steps=0, high_inner_steps=0, total_steps=0,
                      low_only_rollouts=0, high_outer_rollouts=0, high_inner_rollouts=0, high_prefixes=0,
                      low_candidate_scores=0, high_candidate_scores=0, total_candidate_scores=0)
    if n <= 1:
        if base is not None:
            frame = np.array(base, dtype=np.float32, copy=True)
        elif n:
            frame = _local_features(state, public_catalog(state))
        else:
            frame = np.empty((0, FEATURE_DIM), dtype=np.float32)
        frame[:, PRIOR_INDEX:] = 0.0
        return frame, dict(**context, anchor=0 if n else None, paired_nodes=0, low_only_nodes=0, work=empty_work,
                           target_replicates=np.zeros((groups,n)).tolist())
    if base is None:
        from agent.search_value import search_features
        base = search_features(state, {"demand_weight":weight})
    frame = np.array(base, dtype=np.float32, copy=True)
    prior = frame[:, PRIOR_INDEX].astype(np.float64)
    anchor = int(prior.argmax())
    old_marginal, old_se = frame[:, 38].astype(np.float64), frame[:, 39].astype(np.float64)
    old_excess = np.sign(old_marginal) * np.maximum(np.abs(old_marginal) - old_se, 0.0)
    # Recover the existing known-order beam value without running it twice.
    # The R5 mean centering cancels in a pairwise difference.
    beam_diff = (prior - prior[anchor]) - weight * (old_excess - old_excess[anchor])
    catalog = public_catalog(state)
    points = _nodes(seed, groups, low)
    grid = np.arange(groups * low).reshape(groups, low)
    matched, remainder = grid[:, :high].ravel(), grid[:, high:].ravel()
    packed = fixed_option_parameters() if parameters is None else parameters
    high_raw, _, high_work = option_outcomes(state, packed, draws=_predict(state, catalog, points[matched]),
                                             width=width, depth=depth)
    controller = _root_controller(high_raw)
    action = np.arange(n)
    cheap_s = np.empty((groups * low, n, 4))
    cheap_s[matched] = high_raw[1:, :, :4, 1]
    low_work = dict(branch_steps=0, rollouts=0, neural_candidate_scores=0)
    if len(remainder):
        low_raw, _, low_work = continuation_outcomes(state, packed, draws=_predict(state, catalog, points[remainder]))
        cheap_s[remainder] = low_raw[1:, :, :, 1]
    low_zero = high_raw[0, action, controller, 1]
    low_pair = _relative(cheap_s[:, action, controller] - low_zero, anchor)
    hi_value = high_raw[1:, :, 4, 1]
    high_pair = _relative(hi_value - high_raw[0, :, 4, 1], anchor)
    correction = high_pair - low_pair[matched]
    low_groups = low_pair.reshape(groups, low, n).mean(axis=1)
    mf_groups = low_groups + correction.reshape(groups, high, n).mean(axis=1)
    target = beam_diff + weight * mf_groups

    rule = cheap_s[:, :, :3].mean(axis=0).argmax(axis=1)
    # Compare both continuations with the same fixed rule on their paired draws.
    direct_over_rule = _relative(cheap_s[:, :, 3] - cheap_s[:, action, rule], anchor)
    option_over_rule = _relative(hi_value - cheap_s[matched][:, action, rule], anchor)
    frame[:, 29] = prior - prior[anchor]
    frame[:, 30] = low_groups.mean(axis=0)
    frame[:, 31] = high_pair.mean(axis=0)
    frame[:, 32] = mf_groups.mean(axis=0)
    frame[:, 33] = target.std(axis=0, ddof=1) / np.sqrt(groups)
    frame[:, 34] = direct_over_rule.mean(axis=0)
    frame[:, 35] = option_over_rule.mean(axis=0)
    frame[:, 36] = np.abs(correction).mean(axis=0)
    frame[:, 37] = (target > 1e-10).mean(axis=0)
    frame[:, 38] = target.mean(axis=0)
    frame[:, 39] = target.min(axis=0)
    work = dict(low_only_steps=low_work["branch_steps"], high_outer_steps=high_work["outer_steps"],
                high_inner_steps=high_work["inner_steps"], total_steps=low_work["branch_steps"] + high_work["total_steps"],
                low_only_rollouts=low_work["rollouts"], high_outer_rollouts=high_work["outer_rollouts"],
                high_inner_rollouts=high_work["inner_rollouts"], high_prefixes=high_work["unique_public_prefixes"],
                low_candidate_scores=low_work["neural_candidate_scores"], high_candidate_scores=high_work["total_candidate_scores"],
                total_candidate_scores=low_work["neural_candidate_scores"] + high_work["total_candidate_scores"])
    return frame, dict(**context, anchor=anchor, paired_nodes=len(matched), low_only_nodes=len(remainder),
                       work=work, target_replicates=target.tolist())


def paired_frame(state, spec, parameters=None, base=None):
    """Action-aligned float32 features. Column 28 retains the incumbent R5 prior."""
    return paired_diagnostics(state, spec, parameters, base)[0]


def reference_score(x, mask=None):
    """Replace the incumbent only for positive target advantage in every scramble.

    For the training-free comparison generate the frame with parameters=None.
    The same high/low sample, width and depth budgets apply to the learned path.
    """
    if isinstance(x, torch.Tensor):
        score = torch.where(x[..., 39] > 1e-10, x[..., 38], x[..., 29])
        return score if mask is None else score.masked_fill(~mask, -torch.inf)
    x = np.asarray(x)
    score = np.where(x[..., 39] > 1e-10, x[..., 38], x[..., 29])
    return score if mask is None else np.where(mask, score, -np.inf)
