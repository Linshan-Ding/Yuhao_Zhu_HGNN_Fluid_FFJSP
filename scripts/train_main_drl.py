"""Train the released main policy for 1,500 full CS24 epochs, with restart and verified reuse."""
import argparse
import json

from _bootstrap import ROOT
from agent.deployment import DEFAULT_RELEASE
from agent.posterior_release import RELEASE
from restore_drl_round import restore


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=(1,2,3),default=1)
    args=parser.parse_args()
    if (RELEASE/"manifest.json").is_file():
        from train_paired_dispatch import train
        from run_paired_search import prepare_training_inputs
        prepare_training_inputs()
        method=json.loads((RELEASE/"manifest.json").read_text(encoding="utf-8"))["method_id"]
        train(method,args.seed)
        print(f"Verified 1,500 complete epochs for {method}, seed {args.seed}")
        return
    release=json.loads((DEFAULT_RELEASE/'manifest.json').read_text(encoding='utf-8'))
    spec=release['spec'];number=spec['round']
    if release.get('method_id') in ('fixed_mix_ppo','price_only_ppo'):
        from train_price_family import train as train_variant
        restore(number)
        train_variant(release['method_id'],args.seed)
        print(f"Verified 1,500 complete epochs for {release['method_id']}, seed {args.seed}")
        return
    restore(number)
    architecture=spec.get('architecture')
    if architecture=='option_quantile_q':
        from train_option_q import train
    elif architecture=='resource_price':
        from train_resource_prices import train
    elif architecture=='experience_graph':
        from train_experience_graph import train
    elif architecture=='reference_advantage':
        from train_order_return import train
    elif architecture=='population_tree':
        from train_tree_policy import train
    elif architecture=='query_actor':
        from train_query_policy import train
    elif architecture=='forecast_actor':
        from train_forecast_policy import train
    elif architecture=='intervention_actor':
        from train_intervention_policy import train
    elif architecture=='paired_policy':
        from train_paired_policy import train
    elif architecture=='option_iteration':
        from train_option_iteration import train
    elif architecture=='neural_planning':
        from train_neural_planning import train
    elif architecture=='search_value':
        from fit_search_epochs import train
    elif architecture=='frontier_recourse':
        from fit_frontier_epochs import train
    elif architecture=='distributional_recourse':
        from fit_recourse_epochs import train
    elif architecture is None:
        from train_drl_epochs import train
    else:
        raise ValueError(f'Unsupported release architecture {architecture}')
    train(number,args.seed)
    print(f'Verified 1,500 completed epochs for seed {args.seed} in result/drl_epoch_pilot/rounds/r{number:02}/seed{args.seed}')


if __name__=='__main__':
    main()
