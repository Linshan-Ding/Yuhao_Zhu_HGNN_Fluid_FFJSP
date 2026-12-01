"""Independently recompute the reported rankings from the published per-case scores."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from _bootstrap import ROOT
from drl_evaluation_snapshot import verify_snapshot
import numpy as np
import torch

from agent.deployment import load_deployed
from configs.experiment import ALL_RULES, METHODS, config, environment_config
from data.generator import save_instance_csv
from result.storage import digest, read_csv
from evaluate_drl_epochs import DETERMINISTIC_VIEWS, mechanism_views
import run_redesign_pilot as old


def verify_training_curves(root,rounds):
    hist=defaultdict(list)
    for r in read_csv(root/'curves/epochs.csv'):
        hist[int(r['round']),int(r['seed'])].append(r)
    jobs=read_csv(root/'evidence/training_jobs.csv')
    expected={(n,s) for n in rounds for s in (1,2,3)}
    if set(hist)!=expected or len(jobs)!=len(expected):
        raise ValueError('Training matrix is incomplete')
    for job in jobs:
        key=(int(job['round']),int(job['seed']))
        if key not in expected:
            raise ValueError(f'Duplicate or unknown training job: {key}')
        expected.remove(key)
        rows=hist[key]
        if [int(r['epoch']) for r in rows]!=list(range(1,1501)):
            raise ValueError(f'Missing complete epochs: {key}')
        for r in rows:
            count=int(r['completed'])
            eta=float(r['eta'])
            if (int(r['orders'])!=24 or not 0<=count<=24 or not np.isfinite(eta)
                    or abs(eta-count/24)>1e-10 or int(r['steps'])<1):
                raise ValueError(f'Inconsistent training return: {key}, epoch {r["epoch"]}')
        if sum(int(r['steps']) for r in rows)!=int(job['real_steps']):
            raise ValueError(f'Training curve and interaction budget disagree: {key}')
    return sum(map(len,hist.values()))


def verify_replay_totals(receipt, jobs, training_case):
    """Reconcile the complete multi-round physical replay ledger with the published training jobs."""
    last_round=int(receipt['through_round'])
    expected={(n,s) for n in range(1,last_round+1) for s in (1,2,3)}
    if last_round<1 or receipt['jobs']!=len(expected) or receipt['case_sha256']!=training_case:
        raise ValueError('Incorrect case or job matrix in the complete training replay ledger')
    registered={(int(r['round']),int(r['seed'])):r for r in jobs}
    if len(registered)!=len(jobs) or not registered.keys()<=expected:
        raise ValueError('The physical replay ledger omits or duplicates a published training job')
    totals=dict(episodes=0,steps=0,orders_resolved=0,on_time_orders=0)
    for item in receipt['receipts']:
        ident=item['identity'];key=(ident['round'],ident['seed']);job=registered.get(key)
        if (key not in expected or ident['case']!=training_case or item['episodes']!=1500
                or item['orders_resolved']!=24*item['episodes'] or item['steps']<item['episodes']
                or not 0<=item['on_time_orders']<=item['orders_resolved']
                or (job and (job['manifest_sha']!=ident['completion'] or int(job['real_steps'])!=item['steps']))):
            raise ValueError(f'Inconsistent physical training replay for {key}')
        expected.remove(key)
        for field in totals:totals[field]+=item[field]
    if expected or totals!=receipt['totals']:
        raise ValueError('Physical training replay totals differ from the underlying jobs')
    return totals


def verified_panel_scores(rows,manifest,expected_groups):
    units={r['case']:(int(r['cell']),int(r['orders'])) for r in manifest}
    if len(units)!=len(manifest) or any(orders<=0 for _,orders in units.values()):
        raise ValueError('Invalid case or order count in the published panel')
    observed=defaultdict(dict)
    for r in rows:
        group=(r['family'],r['method']);case=r['case'];seed=int(r['seed'])
        count,orders,eta=int(r['completed']),int(r['orders']),float(r['eta'])
        unit=(case,seed)
        if (group not in expected_groups or unit in observed[group] or units.get(case)!=(int(r['cell']),orders)
                or not 0<=count<=orders or not np.isfinite(eta) or abs(eta-count/orders)>1e-10):
            raise ValueError(f'Unexpected or inconsistent policy outcome: {group}, {unit}')
        observed[group][unit]=eta
    if set(observed)!=expected_groups:
        raise ValueError('A published comparator or evaluated model is missing')
    means={};anchors={}
    for group,scores in observed.items():
        family=group[0]
        seeds=(0,) if family in ('rule','planner') else (1,) if family in DETERMINISTIC_VIEWS else (1,2,3)
        if set(scores)!={(case,seed) for case in units for seed in seeds}:
            raise ValueError(f'Missing or unexpected case or training seed: {group}')
        means[group]=float(np.mean([scores[case,seed] for case,(cell,_) in units.items() if cell>=0 for seed in seeds]))
        if any(cell<0 for cell,_ in units.values()):
            anchors[group]=float(np.mean([scores[case,seed] for case,(cell,_) in units.items() if cell<0 for seed in seeds]))
    return means,anchors


def verify(replay=False):
    from agent.deployment import DEFAULT_RELEASE
    active=DEFAULT_RELEASE/'manifest.json'
    if active.is_file() and json.loads(active.read_text(encoding='utf-8')).get('method_id') in ('capacity_ppo','fixed_mix_ppo','price_only_ppo'):
        from verify_price_release import verify as verify_capped
        return verify_capped(replay)
    root=ROOT/'docs/drl-epoch-pilot'
    release=json.loads((root/'release_manifest.json').read_text(encoding='utf-8'))
    for item,expected in release['files'].items():
        if digest(root/item)!=expected:
            raise ValueError(f'Published file differs: {item}')
    panel=release['panel']; method=f'r{release["round"]:02}'
    selected=json.loads((root/'evidence/selection.json').read_text(encoding='utf-8'))
    if selected['round']!=release['round'] or selected['panel']!=panel:
        raise ValueError('Released policy differs from the frozen selection')
    weights=json.loads((root/'weights/manifest.json').read_text(encoding='utf-8'))
    if (selected['finals']!=[weights['weights'][str(s)]['checkpoint_sha256'] for s in (1,2,3)]
            or weights['selection']!=digest(root/'evidence/selection.json')
            or selected['protocol']!=weights['protocol'] or selected['protocol']!=digest(root/'protocol.md')
            or selected['mechanism_protocol']!=digest(root/'mechanism-check.md')):
        raise ValueError('Checkpoint or protocol identity differs from the frozen selection')
    spec=weights['spec']
    extra={'query_actor':('query_protocol','query-intervention-check.md'),
           'reference_advantage':('credit_protocol','return-credit-check.md'),
           'population_tree':('tree_protocol','population-tree-check.md'),
           'intervention_actor':('intervention_protocol','closed-return-check.md'),
           'forecast_actor':('attainable_protocol','attainable-return-check.md')}.get(spec.get('architecture'))
    if extra and selected.get(extra[0])!=digest(root/extra[1]):
        raise ValueError('The architecture-specific learning contribution protocol changed')
    if any(digest(ROOT/f)!=h for f,h in selected.get('evaluation_sources',{}).items()):
        raise ValueError('The independent comparison code differs from the release')
    if selected.get('evaluation_sources'):
        verify_snapshot(root/'evidence/evaluation_source.zip', selected['evaluation_sources'])
    required_controls={(f,m) for f in ('fixed','stream') for m in METHODS}
    required_controls.update(('rule',m) for m in ALL_RULES)
    required_controls.update((('planner','reservation'),('planner','legal_rollout')))
    mechanisms=mechanism_views(spec.get('architecture'))
    summary={'verified_training_epochs':verify_training_curves(root,selected['rounds'])}
    if 'curves/fixed_epoch_comparison.json' in release['files']:
        from plot_drl_training_comparison import verify_comparison
        summary['fixed_epoch_comparison']=verify_comparison(root,release['round'],selected['finals'])
    audits=json.loads((root/'evidence/complete_training_replays.json').read_text(encoding='utf-8'))
    jobs={int(r['seed']):r for r in read_csv(root/'evidence/training_jobs.csv') if int(r['round'])==release['round']}
    if sorted(proof['identity']['seed'] for proof in audits)!=[1,2,3]:
        raise ValueError('Incomplete physical training replays')
    for proof in audits:
        job=jobs[proof['identity']['seed']]
        if (proof['identity']['round']!=release['round'] or proof['identity']['completion']!=job['manifest_sha']
                or proof['episodes']!=1500 or proof['steps']!=int(job['real_steps']) or proof['orders_resolved']!=24*1500):
            raise ValueError('Physical training replays disagree with the sealed jobs')
    summary['physically_audited_selected_training_epochs']=sum(p['episodes'] for p in audits)
    all_replays=root/'evidence/engineering/all_executed_training_replays.json'
    if all_replays.is_file():
        receipt=json.loads(all_replays.read_text(encoding='utf-8'))
        summary['all_physical_training_replays']=verify_replay_totals(receipt,read_csv(root/'evidence/training_jobs.csv'),audits[0]['identity']['case'])
    for group in (1,panel):
        rows=read_csv(root/'evidence'/f'panel_{group}_scores.csv')
        file='development_cases.json' if group==1 else 'confirmation_cases.json'
        manifest=json.loads((root/'evidence'/file).read_text(encoding='utf-8'))
        cells=[int(r['cell']) for r in manifest]
        if (sorted(cells)!=([-1]+list(range(18)) if group==1 else sorted(list(range(18))*3))
                or len({r['sha'] for r in manifest})!=len(manifest)):
            raise ValueError('Published cases do not match their evaluation design')
        rounds=selected['rounds'] if group==1 else [release['round']]
        groups=required_controls|{('deep',f'r{n:02}') for n in rounds}|{(f,method) for f in mechanisms}
        scores,anchors=verified_panel_scores(rows,manifest,groups)
        controls={k:v for k,v in scores.items() if k[0] in ('fixed','stream','rule','planner')}
        leader=max(controls,key=controls.get)
        if set(controls)!=required_controls or scores['deep',method]<=controls[leader]:
            raise ValueError(f'Ranking does not meet the stopping rule on panel {group}')
        if group==panel and any((f,method) not in scores or scores['deep',method]<=scores[f,method] for f in mechanisms):
            raise ValueError('Training did not improve on initialization and the search-only policy')
        if group==1:
            if anchors['deep',method]<=max(anchors[k] for k in controls):
                raise ValueError('Fixed-case comparison failed')
        summary[group]=dict(trained=scores['deep',method],strongest='/'.join(leader),comparison=controls[leader])
    if replay:
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        weights={s:load_deployed(s) for s in (1,2,3)}
        expected={(int(r['seed']),r['case']):r for r in rows if r['family']=='deep'}
        known=json.loads((root/'evidence/confirmation_cases.json').read_text(encoding='utf-8'))
        with TemporaryDirectory() as tmp:
            for r in known:
                replicate=int(r['case'].rsplit('r',1)[1])
                inst=old.cell_case(panel,r['cell'],replicate)
                if digest(save_instance_csv(inst,Path(tmp)/r['file']))!=r['sha']:
                    raise ValueError(f'Generated instance differs: {r["case"]}')
                for seed,policy in weights.items():
                    score,_=old.episode(policy,'design',inst,environment_config(config()))
                    row=expected[seed,r['case']]
                    if score['trace_sha']!=row['trace_sha'] or score['completed']!=int(row['completed']):
                        raise ValueError(f'Action replay differs: {seed} {r["case"]}')
        summary['verified_traces']=len(expected)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',action='store_true')
    print(json.dumps(verify(p.parse_args().replay),indent=2))
