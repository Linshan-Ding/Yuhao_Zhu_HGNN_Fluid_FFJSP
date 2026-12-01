"""Train every registered learning method for the small redesign comparison."""
import argparse
import json

from _bootstrap import ROOT
from configs.experiment import METHODS, config, job
from result.storage import atomic_json, digest, run_lock
from scripts.pipeline import execute, prepare_study

STUDY = ROOT / 'result/redesign_pilot_20261127'
BUDGET = 16_384
SEEDS = (1, 2, 3)


def control_specs():
    cfg = config()
    cfg['purpose'] = 'redesign-pilot'
    data = ROOT / cfg['experiment']['data']
    cfg['teacher'] = json.loads((data / 'teacher.json').read_text(encoding='utf-8'))['rule']
    if cfg['teacher'] != 'SPT':
        raise ValueError('Frozen validation teacher changed')
    cfg['demonstration']['steps'] = 2_000
    cfg['training']['milestones'] = [BUDGET]
    # Interleave heavy replay methods with small on-policy models.
    order = ('dqn', 'full', 'no_graph', 'no_scenario', 'no_demo', 'hgnn',
             'ddqn', 'ppo', 'dual_attention', 'impact_only', 'a2c')
    if set(order) != set(METHODS):
        raise ValueError('The published comparator roster has changed')
    return cfg, data, [job(cfg, method, seed, BUDGET, 'control')
                       for seed in SEEDS for method in order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('jobs must be positive')
    cfg, data, specs = control_specs()
    root = STUDY / 'controls'
    with run_lock(root):
        prepare_study(cfg, root, data, specs)
        protocol = ROOT / 'docs/redesign-pilot/protocol.md'
        atomic_json(root / 'design.json', {'protocol': digest(protocol), 'jobs': len(specs),
                                          'training_interactions': len(specs) * BUDGET})
        execute(specs, root, data, args.jobs, specs)


if __name__ == '__main__':
    main()
