"""Dispatch a CSV scheduling instance with a released deep policy."""
import argparse
import json
from pathlib import Path

from _bootstrap import ROOT
import torch

from agent.deployment import load_deployed
from agent.posterior_release import RELEASE, load_posterior
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from run_redesign_pilot import episode


def dispatch(case_path, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    policy = load_posterior(seed) if (RELEASE/"manifest.json").is_file() else load_deployed(seed)
    case = load_instance_csv(case_path, tier='dispatch', instance_id=case_path.stem)
    outcome, _ = episode(policy, 'design', case, environment_config(config()))
    return dict(case=case.instance_id, seed=seed, **outcome)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path)
    parser.add_argument('--seed', type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    print(json.dumps(dispatch(args.case, args.seed), ensure_ascii=False, indent=2))
