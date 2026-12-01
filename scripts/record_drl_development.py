"""Publish a fixed/development rejection without creating an independent confirmation panel."""
import argparse
import shutil

from _bootstrap import ROOT
from evaluate_drl_epochs import artifact,deep_entries,roster
from plot_drl_epochs import live_curves
from report_drl_epochs import collect,control_rows,stats,verified_history
from result.storage import atomic_json,digest,write_csv
from train_drl_epochs import PROTOCOL,STUDY,read,round_path


def record(number):
    selected=deep_entries(number);evidence=PROTOCOL.parent/'evidence'/'development_only'/f'r{number:02}'
    for e in selected:verified_history(e,physical=True)
    entries=[*roster(),*selected,*deep_entries(number,'initial'),deep_entries(number,'prior_only')[0]]
    architecture=read(round_path(number)/'freeze.json')['spec'].get('architecture')
    if architecture in ('query_actor','population_tree'):entries.extend(deep_entries(number,'transfer_only'))
    if architecture=='reference_advantage':
        for group in ('cohort_only','actor_only'):
            entries.extend(deep_entries(number,group))
    grouped,raw=collect(1,entries);rows=stats(1,grouped,number);external=control_rows(rows)
    deep=next(r for r in rows if r['family']=='deep');fixed=max(r['cs24'] for r in external);dev=max(r['eta'] for r in external)
    if len(external)!=31 or (deep['cs24']>fixed+1e-10 and deep['eta']>dev+1e-10):
        raise ValueError('This command records only ineligible fixed/development candidates')
    evidence.mkdir(parents=True,exist_ok=True);write_csv(evidence/'scores.csv',raw);write_csv(evidence/'methods.csv',rows)
    live_curves(number,evidence/'curves')
    freeze=round_path(number)/'freeze.json';shutil.copyfile(freeze,evidence/'freeze.json')
    if read(freeze)['spec'].get('architecture')=='population_tree':
        from publish_drl_epochs import tree_training_work
        tree_training_work(selected,evidence/'training_compute.json')
    if architecture=='reference_advantage':
        from summarize_order_return import export as export_order_returns
        atomic_json(evidence/'training_compute.json',export_order_returns(number,evidence/'curves',physical=True))
    summary=dict(round=number,eligible_for_independent_confirmation=False,external_groups=31,
                 fixed_three_seed_mean=deep['cs24'],best_control_fixed=fixed,development_eta=deep['eta'],best_control_development=dev,
                 weights=[artifact(e) for e in selected],training_freeze=digest(freeze),
                 files={f.relative_to(evidence).as_posix():digest(f) for f in sorted(evidence.rglob('*')) if f.is_file() and f.name!='decision.json'})
    atomic_json(evidence/'decision.json',summary);return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round',type=int,required=True)
    print(record(p.parse_args().round))
