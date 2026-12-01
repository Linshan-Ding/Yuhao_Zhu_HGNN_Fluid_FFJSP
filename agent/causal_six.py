"""Action-aligned terminal evidence from the frozen public six-offer scheduling policy."""
from functools import lru_cache

import numpy as np
from scipy.stats import qmc

from agent.belief_beam import beam_outcomes
from agent.predictive_demand import demand_shocks
from agent.recourse_features import public_catalog
from agent.recourse_scenarios import scenario_outcomes
from environment.public import PublicSchedulingState

from ._causal_six_native import closed_margins, prefix_outcomes
from ._causal_six_population import belief, closed_worlds, future_draws


@lru_cache(maxsize=1)
def _prefix_nodes():
    return np.concatenate([qmc.Sobol(d=18, scramble=True, seed=312581 + i).random_base2(2).reshape(4, 6, 3)
                           for i in range(2)])


def _population_prior(state, catalog, posterior):
    known = beam_outcomes(state, catalog)[:, 0]
    known = (known - known.mean()).astype(np.float32)
    cheap = future_draws(state, posterior, demand_shocks(), 7193, 1, 32)
    raw, _ = scenario_outcomes(state, catalog, cheap)
    base, arrivals = raw[0, :, :, 1], raw[1:, :, :, 1]
    order = np.argsort(.5 * (base + arrivals.mean(0)), axis=1)
    i = np.arange(len(base))
    diff = arrivals - base
    effects = .75 * diff[:, i, order[:, -1]] + .25 * diff[:, i, order[:, 1]]
    effects -= effects.mean(1, keepdims=True)
    mean, se = effects.mean(0), effects.std(0) / np.sqrt(len(effects))
    supported = np.sign(mean) * np.maximum(np.abs(mean) - se, 0.)
    entry = known.copy()
    entry += .6 * (supported - supported.mean())

    draws = future_draws(state, posterior, _prefix_nodes(), 312581, 2, 4)
    forecast, work = prefix_outcomes(state, catalog, draws)
    anchor = int(entry.argmax())
    marginal = forecast[1:, :, 0] - forecast[:1, :, 0]
    marginal = marginal - marginal[:, anchor, None]
    groups = marginal.reshape(2, 4, len(entry)).mean(1)
    mean, se = groups.mean(0), np.abs(groups[0] - groups[1]) / 2
    supported = np.sign(mean) * np.maximum(np.abs(mean) - se, 0.)
    raw_prior = .55 * (entry - entry[anchor]) + .45 * ((known - known[anchor]) + .85 * supported)
    counts = forecast[1:, :, 4]
    count_margin = (counts - counts[:, anchor, None]).mean(0)
    # The teacher's two selection columns are stored in a float32 frame.
    return raw_prior.astype(np.float32), count_margin.astype(np.float32), work


def strong_return(state: PublicSchedulingState):
    """Score each legal action in the exact order of state.raw_actions.

    Returns the winning row, float32 physical scores [A], centered float32
    population prior [A], float32 paired count margins [A,2], boolean queried
    mask [A], and the integer native dispatch/wait work of the two metered
    searches. The work omits the common known W12D4 and cheap 32-world terms.
    Unqueried rows have zero paired margins. A query has up to three rows.
    Tied top physical scores have an explicit winner chosen by the prior then
    by the stable order of the queried candidates.
    """
    if not isinstance(state, PublicSchedulingState):
        raise TypeError('A public arrived-order scheduling state is required')
    if not state.raw_actions:
        raise ValueError('A decision must have at least one legal action')
    catalog = public_catalog(state)
    posterior = belief(state)
    p, count, native_work = _population_prior(state, catalog, posterior)
    anchor = int(p.argmax())
    prior = p - p[anchor]
    scores = prior.copy()
    signed = np.zeros((len(prior), 2), np.float32)
    queried = np.zeros(len(prior), dtype=bool)
    first = state.raw_actions[anchor]
    rivals = []
    for i in np.argsort(-p, kind='stable'):
        task, machine, job = state.raw_actions[i]
        conflicts = first[0] < 0 or task < 0 or first[1] == machine or first[2] == job
        if i != anchor and conflicts and (p[anchor] - p[i] <= 1 or count[i] > count[anchor]):
            rivals.append(int(i))
    if not rivals:
        return anchor, scores, prior, signed, queried, native_work

    best_count = max(rivals, key=lambda i: (count[i], p[i], -i))
    rows = np.array(list(dict.fromkeys((anchor, rivals[0], best_count))), dtype=np.intp)
    margins, work = closed_margins(state, catalog, rows, closed_worlds(state, posterior))
    groups = margins.reshape(2, 4, len(rows)).mean(1).T
    queried[rows] = True
    signed[rows] = groups
    eligible = np.flatnonzero((groups >= .25 - 1e-8).all(1))
    winner = anchor
    if len(eligible):
        mean = groups.mean(1)
        scores[rows[eligible]] = mean[eligible]
        winner = int(rows[max(eligible, key=lambda i: (mean[i], p[rows[i]], -i))])
    return winner, scores, prior, signed, queried, native_work + work
