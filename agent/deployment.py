"""Load a published online scheduling policy using numerical tensors only."""
import json
from pathlib import Path

import numpy as np
import torch

from result.storage import digest, state_hash

DEFAULT_RELEASE = Path(__file__).resolve().parents[1] / 'docs/drl-epoch-pilot/weights'


def build_policy(spec):
    architecture = spec.get('architecture')
    if architecture == 'resource_price':
        from agent.price_family import build_price_policy
        return build_price_policy(spec)
    if architecture == 'population_tree':
        from agent.tree_dispatch import TreeActorCritic
        return TreeActorCritic(spec)
    if architecture == 'query_actor':
        from agent.query_dispatch import QueryActorCritic
        return QueryActorCritic(spec)
    if architecture == 'forecast_actor':
        from agent.forecast_actor import ForecastActorCritic
        return ForecastActorCritic(spec)
    if architecture == 'intervention_actor':
        from agent.intervention_actor import InterventionActor
        return InterventionActor(spec)
    if architecture == 'paired_policy':
        from agent.paired_policy import PairedImprovementActor
        return PairedImprovementActor(spec)
    if architecture == 'option_iteration':
        from agent.option_iteration import OptionIterationActor
        return OptionIterationActor(spec)
    if architecture == 'neural_planning':
        from agent.neural_planning import NeuralPlanningActor
        return NeuralPlanningActor(spec)
    if architecture == 'search_value':
        from agent.search_value import SearchValueActorCritic
        return SearchValueActorCritic(spec)
    if architecture == 'frontier_recourse':
        from agent.frontier_actor import FrontierActorCritic
        return FrontierActorCritic(spec)
    if architecture == 'distributional_recourse':
        from agent.recourse_actor_critic import RecourseActorCritic
        return RecourseActorCritic(spec)
    if architecture is None and spec['feature_level'] in (1, 2):
        from agent.dispatch_actor_critic import DispatchActorCritic
        return DispatchActorCritic(spec)
    raise ValueError(f'Unknown policy architecture {architecture!r}')


def load_deployed(seed=1, directory=DEFAULT_RELEASE):
    """Return a CPU policy exposing act_public(PublicSchedulingState)."""
    root = Path(directory)
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if manifest['format'] != 1 or seed not in (1, 2, 3):
        raise ValueError('Expected weights format 1 and a seed in 1, 2, 3')
    ref = manifest['weights'][str(seed)]
    file = root/f'seed{seed}.npz'
    if digest(file) != ref['sha256']:
        raise ValueError(f'Weights file changed: {file}')
    policy = build_policy(manifest['spec'])
    with np.load(file, allow_pickle=False) as archive:
        tensors = {key: torch.from_numpy(archive[key]) for key in archive.files}
    if state_hash(tensors) != ref['network_sha256']:
        raise ValueError(f'Tensor identity mismatch: {file}')
    policy.load_state_dict(tensors, strict=True)
    return policy.eval()
