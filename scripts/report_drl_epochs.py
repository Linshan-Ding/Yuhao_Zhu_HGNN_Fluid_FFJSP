"""Verify real epoch histories, freeze a candidate and report paired DRL controls."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

from _bootstrap import ROOT
import numpy as np
import torch

from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from environment.public import SchedulingEnv
from result.storage import atomic_json, digest, object_hash, read_csv, run_lock, state_hash, write_csv
from evaluate_drl_epochs import DETERMINISTIC_VIEWS, artifact, cases, deep_entries, evaluated, eval_path, mechanism_views, roster, selection
from train_drl_epochs import ANCHOR, CASE, PROTOCOL, STUDY, read, round_path


def verify_forecast_comparison(proposal,previous,reference,allowance):
    proof=proposal['comparison'];values=proof['candidate_model'];utility=proof['candidate_utility']
    if values is not None:
        if len(values)!=len(reference) or any(abs(values[r['index']]-r['eta'])>1e-10 for r in proof['screen']):
            raise ValueError('Inconsistent training-portfolio measurements')
        by_cell=(np.asarray(values)-reference).reshape(-1,18).mean(0)
        expected=.85*by_cell.mean()+.15*by_cell.reshape(3,6).mean(1).min()
        if abs(expected-utility)>1e-10:
            raise ValueError('Inconsistent training-portfolio utility')
    fresh=proof['fresh']
    if fresh:
        diffs=[(r['returned'][1]-r['returned'][0])/r['orders'] for r in fresh]
        if len(fresh)!=2 or any(abs(d-r['gain'])>1e-10 for d,r in zip(diffs,fresh)):
            raise ValueError('Inconsistent fresh-shop paired returns')
        gain=proposal['anchor']-previous['incumbent']['anchor']
        if proposal['accepted']!=(np.mean(diffs)>=(-allowance if gain else 0)-1e-10):
            raise ValueError('Fresh-shop evidence disagrees with the recorded policy decision')
    if proposal['accepted'] and values is not None:
        if values!=proposal['incumbent']['model'] or abs(utility-proposal['incumbent']['utility'])>1e-10:
            raise ValueError('The retained training-portfolio evidence changed')


def verify_query_batch(record,previous):
    rows=record['rows'];probes=record['paired'];proposals=record['proposals'];update=record['update']
    expected=['exploration']*4+['greedy_reference']+['single_intervention']*4+['ppo_proposal','paired_return_projection','ppo_return_projection']
    if [r['role'] for r in rows]!=expected or len(probes)!=4 or len(proposals)!=3:
        raise ValueError('Incomplete query-policy real-epoch budget')
    ref=rows[4];retained=ref['completed'];weight=update['starting_sha']
    if previous and (previous['retained_sha']!=weight or previous['retained']!=retained):
        raise ValueError('The next batch did not start from the retained policy')
    for paired,actual in zip(probes,rows[5:9],strict=True):
        step=paired['step']
        if (not 0<=step<min(len(ref['actions']),len(actual['actions'])) or ref['actions'][:step]!=actual['actions'][:step]
                or ref['actions'][step]==actual['actions'][step] or actual['deviations']!=1 or paired['source']==paired['alternative']
                or paired['reference_trace']!=object_hash(ref['actions']) or paired['alternative_trace']!=object_hash(actual['actions'])
                or (paired['reference'],paired['observed'],paired['gain'])!=(ref['completed'],actual['completed'],actual['completed']-ref['completed'])):
            raise ValueError('A reported single-dispatch intervention does not reproduce its observed paired return')
    for proposal,row in zip(proposals,rows[9:],strict=True):
        if proposal['role']!=row['role'] or proposal['observed']!=row['completed'] or proposal['previous']!=retained:
            raise ValueError('Proposal differs from the recorded physical epoch')
        if proposal['accepted']:
            if row['completed']<retained or proposal['measured'] is None:raise ValueError('Unverified policy improvement')
            retained=row['completed'];weight=proposal['candidate_sha']
        if retained!=proposal['retained'] or weight!=proposal['retained_sha']:raise ValueError('A different policy was retained')
    if retained!=update['incumbent_orders']:raise ValueError('Incorrect final batch return')
    return proposals[-1]


def verify_tree_batch(record,previous,start_eta,allowance):
    rows=record['rows'];u=record['update'];proposals=record['proposals']
    wanted=['on_policy_ppo']*3+['tree_explore','tree_prefix','tree_explore','tree_prefix','tree_best','greedy_reference',
                                   'persistent_ppo','tree_projection','ppo_tree_projection']
    if [r['role'] for r in rows]!=wanted or len(proposals)!=3 or u['observed_tree_episodes']!=u['epoch']:
        raise ValueError('Incomplete real experience-tree training batch')
    retained=rows[8]['completed'];weight=u['starting_sha'];utility=0. if previous is None else previous['retained_utility']
    if previous and (previous['retained']!=retained or previous['retained_sha']!=weight):
        raise ValueError('The population-tested incumbent changed between batches')
    pair=record['challenge']
    if pair and (pair['gain']!=pair['returned']-pair['reference'] or pair['alternative']==pair['source']):
        raise ValueError('Inconsistent matched whole-shop intervention')
    for p,r in zip(proposals,rows[9:],strict=True):
        if p['role']!=r['role'] or p['observed']!=r['completed'] or p['previous']!=retained:
            raise ValueError('Invalid recorded proposal episode')
        tested=p['portfolio'];take=False
        if r['completed']>=retained:
            if tested is None or len(tested)!=len(start_eta):raise ValueError('Competitive proposal lacks population evidence')
            for a in tested:
                if not 0<=a['completed']<=a['orders'] or abs(a['eta']-a['completed']/a['orders'])>1e-10:
                    raise ValueError('Invalid terminal outcome on a generating shop')
            d=np.asarray([a['eta'] for a in tested])-start_eta
            v=.85*d.mean()+.15*d.reshape(-1,18).mean(0).reshape(3,6).mean(1).min()
            if abs(v-p['utility'])>1e-10:raise ValueError('Whole-shop utility is inconsistent')
            take=(r['completed']>retained and v>=-allowance) or (r['completed']==retained and v>utility+1e-10)
        if take!=p['accepted']:raise ValueError('The saved population decision violates its frozen acceptance rule')
        if take:retained=r['completed'];utility=p['utility'];weight=p['candidate_sha']
        if retained!=p['retained'] or weight!=p['retained_sha'] or abs(utility-p['retained_utility'])>1e-10:
            raise ValueError('Recorded next policy differs from the accepted candidate')
    if retained!=u['incumbent_orders'] or u['witness_orders']<rows[8]['completed']:raise ValueError('Invalid retained scheduling return')
    return proposals[-1]


def verified_history(e, physical=False):
    root=e.run
    seal=read(root/'complete.json')
    meta=read(root.parent/'freeze.json')
    if seal['identity']!=object_hash(meta) or any(digest(root/name)!=h for name,h in seal['files'].items()):
        raise ValueError(f'Changed training evidence: {root}')
    compact=read_csv(root/'epochs.csv')
    updates=read_csv(root/'updates.csv')
    if len(compact)!=1500 or int(updates[-1]['epoch'])!=1500 or sum(int(r['optimizer_steps']) for r in updates)!=seal['optimizer_steps']:
        raise ValueError('Invalid epoch or optimizer count')
    if min(float(r['gradient_norm']) for r in updates)<=0:
        raise ValueError('Missing learning signal')
    if meta['spec'].get('architecture')=='forecast_actor':
        spec=meta['spec']
        reference=np.asarray(read(root/'model_portfolio.json')['search_returns'])
        for idx,row in enumerate(updates):
            expected=spec['posterior_steps'] if idx<spec['posterior_batches'] else 0
            if int(row['posterior_updates'])!=expected or int(row['offline_queries'])!=expected*spec['posterior_batchsize']:
                raise ValueError('The predeclared return-fitting schedule does not match the optimizer evidence')
    selected={1,750,1500,1+int(np.argmax([int(r['completed']) for r in compact]))}
    case=load_instance_csv(ANCHOR,tier='training-replay',instance_id=CASE)
    seen=0
    retained=None
    if meta['spec'].get('architecture')=='population_tree':
        start_eta=np.asarray([x['eta'] for x in read(root/'training_population.json')['initial']])
    for f in sorted((root/'batches').glob('*.json')):
        record=read(f)
        architecture=meta['spec'].get('architecture')
        if architecture=='query_actor':retained=verify_query_batch(record,retained)
        if architecture=='population_tree':retained=verify_tree_batch(record,retained,start_eta,meta['spec']['fixed_gain_allowance'])
        if architecture in ('option_iteration','paired_policy','intervention_actor','forecast_actor'):
            rows=record['rows'];proposals=record['proposals']
            num_ppo=7 if architecture=='forecast_actor' else 9
            if len(rows)!=12 or len(proposals)!=3 or any(r['role']!='exploratory_ppo' for r in rows[:num_ppo]):
                raise ValueError('Incorrect real search/proposal budget')
            if architecture=='forecast_actor':
                left,right=rows[7:9];step=left.get('paired_step')
                if (left['role']!='paired_reference' or right['role']!='paired_alternative'
                        or (step is None and left['actions']!=right['actions'])
                        or (step is not None and (step!=right['paired_step'] or left['actions'][:step]!=right['actions'][:step]
                            or left['actions'][step]==right['actions'][step]
                            or left['paired_delta']!=right['completed']-left['completed']
                            or right['paired_delta']!=left['paired_delta']))):
                    raise ValueError('Unmatched fixed-shop counterfactual episodes')
                if record['update']['batch']<=meta['spec']['posterior_batches']:
                    retained=None
                elif retained is None or record['update']['behavior_policy_sha']!=retained['network_sha'] or not record['update']['ppo_moments_reset']:
                    raise ValueError('On-policy PPO did not start from the retained dispatch policy')
            for r,p in zip(rows[9:],proposals,strict=True):
                if r['role']!=p['role'] or r['completed']!=p['anchor']:
                    raise ValueError('Real proposal return does not match the training trace')
                if retained and not p['accepted'] and (retained['network_sha']!=p['network_sha'] or retained['incumbent']!=p['incumbent']):
                    raise ValueError('A rejected proposal changed the deployment policy')
                if (p['accepted'] and p['anchor']!=p['incumbent']['anchor']) or (retained and p['incumbent']['anchor']<retained['incumbent']['anchor']):
                    raise ValueError('Invalid accepted policy transition')
                if architecture=='forecast_actor':
                    proof=p['projection']
                    verify_forecast_comparison(p,retained,reference,meta['spec']['fixed_gain_allowance'])
                    if p['accepted'] and p['candidate_sha']!=p['network_sha']:
                        raise ValueError('A different network was retained than the one actually evaluated')
                    if 'witness_actions_sha' in proof and proof['witness_replayed']!=(proof['witness_actions_sha']==object_hash(r['actions'])):
                        raise ValueError('Recorded policy projection does not match its actual replay')
                retained=p
        for r in record['rows']:
            seen+=1
            csv=compact[seen-1]
            if (seen!=r['epoch'] or int(csv['completed'])!=r['completed'] or int(csv['steps'])!=r['steps']
                    or int(csv['epoch'])!=seen or len(r['actions'])!=r['steps'] or r['orders']!=case.order_count
                    or not 0<=r['completed']<=r['orders'] or abs(float(csv['eta'])-r['completed']/r['orders'])>1e-10):
                raise ValueError('Episode evidence differs from the recorded curve')
            if physical and seen in selected:
                env=SchedulingEnv(case,environment_config(config()))
                for action in r['actions']:
                    a=tuple(action)
                    if a not in env.candidate_actions():
                        raise ValueError('Illegal recorded action')
                    env.step(a)
                if not env.done or env.truncated or np.any(env.order_outcome<0) or env.n_completed!=r['completed']:
                    raise ValueError('Full trajectory does not reproduce the score')
    if seen!=1500:
        raise ValueError('Incorrect number of recovered episodes')
    initial=torch.load(root/'checkpoint_initial.pt',weights_only=False,map_location='cpu')
    final=torch.load(root/'checkpoint_final.pt',weights_only=False,map_location='cpu')
    if initial['model_sha']==final['model_sha']:
        # A constrained update may reject every new deployment policy. Retain the
        # negative result if the actual trained learner and its optimizer advanced.
        checkpoint=torch.load(root/'checkpoint_last.pt',weights_only=False,map_location='cpu')
        if (not retained or checkpoint.get('epoch')!=1500 or checkpoint.get('identity')!=seal['identity']
                or 'learner' not in checkpoint or not checkpoint.get('optimizer',{}).get('state')
                or state_hash(checkpoint['learner'])==initial['model_sha']):
            raise ValueError('No verified learning update')
    if retained and retained['retained_sha' if meta['spec'].get('architecture') in ('query_actor','population_tree') else 'network_sha']!=final['model_sha']:
        raise ValueError('Released network differs from the final retained policy')
    return compact,updates


def collect(panel, entries):
    groups=defaultdict(list)
    atom=[]
    for e in entries:
        rr=evaluated(panel,e)
        groups[(e.family,e.method)].append(np.asarray([r['eta'] for r in rr]))
        for r in rr:
            atom.append(dict(family=e.family,method=e.method,seed=e.seed,**{k:r[k] for k in
                        ('case','cell','completed','orders','eta','steps','waits','decision_seconds','trace_sha')}))
    return groups,atom


def stats(panel,groups,number):
    meta=[r for r,_ in cases(panel)]
    cells=np.array([r['cell'] for r in meta])
    reference=np.stack(groups['deep',f'r{number:02}']).mean(0)
    main=cells>=0
    strata=[np.flatnonzero(cells==i) for i in range(18)]
    rng=np.random.default_rng(27112026)
    # The development design contains one case per cell. Its cell-conditional
    # sampling uncertainty cannot be estimated from that single observation.
    indices=(np.concatenate([s[rng.integers(0,len(s),(5000,len(s)))] for s in strata],axis=1)
             if all(len(s)>1 for s in strata) else None)
    rows=[]
    for (family,method),seeds in groups.items():
        v=np.stack(seeds).mean(0)
        diff=reference-v
        win=int((diff[main]>1e-10).sum());loss=int((diff[main]<-1e-10).sum())
        lo,hi=(map(float,np.quantile(diff[indices].mean(1),[.025,.975])) if indices is not None else (None,None))
        rows.append(dict(family=family,method=method,seeds=len(seeds),eta=float(v[main].mean()),
                         lead=float(diff[main].mean()),lo=lo,hi=hi,wins=win,
                         ties=int(main.sum())-win-loss,losses=loss,
                         cell_wins=sum(int(diff[s].mean()>1e-10) for s in strata),
                         cs24=float(v[~main][0]) if np.any(~main) else None))
    return sorted(rows,key=lambda r:-r['eta'])


def control_rows(rows):
    return [r for r in rows if r['family'] in ('fixed','stream','rule','planner')]


def round_numbers():
    return sorted(int(p.parent.name[1:]) for p in (STUDY/'rounds').glob('r*/freeze.json'))


def select(number,panel):
    if panel<201:
        raise ValueError('Use a fresh confirmation panel starting at 201')
    path=STUDY/'selections'/f'{panel}.json'
    if path.exists():
        s=selection(panel)
        if s['round']!=number:
            raise ValueError('Confirmation selection already sealed')
        return s
    if (ROOT/'configs/price_comparison.json').is_file():
        raise ValueError('The historical 31-control study is closed to new panels. Use scripts/compare_price_family.py.')
    # Additional candidates may train on already available data while this one is running.
    # Later-numbered designs never affect an earlier candidate's frozen evaluation.
    rounds=[n for n in round_numbers() if n<=number]
    if len(rounds)<2 or number not in rounds:
        raise ValueError('At least two completed rounds are required')
    if panel>201 and read(STUDY/'reports'/str(panel-1)/'verdict.json')['passed']:
        raise ValueError('A previous confirmation already passed')
    if (STUDY/'panels'/str(panel)).exists() or (STUDY/'eval'/str(panel)).exists():
        raise ValueError('Confirmation already opened')
    candidates=[e for n in rounds for e in deep_entries(n)]
    for e in candidates:
        verified_history(e,physical=True)
    g,_=collect(1,[*roster(),*candidates])
    rr=stats(1,g,number);controls=control_rows(rr)
    chosen=next(r for r in rr if r['family']=='deep' and r['method']==f'r{number:02}')
    if len(controls)!=31 or min(r['lead'] for r in controls)<=1e-10 or chosen['cs24']<=max(r['cs24'] for r in controls)+1e-10:
        raise ValueError('Development or fixed-instance condition has not passed')
    s=dict(round=number,panel=panel,rounds=rounds,finals=[artifact(e) for e in deep_entries(number)],
           protocol=digest(PROTOCOL),mechanism_protocol=digest(PROTOCOL.with_name('mechanism-check.md')),
           utc=datetime.now(timezone.utc).isoformat(),development=rr)
    if read(round_path(number)/'freeze.json')['spec'].get('architecture')=='intervention_actor':
        s['intervention_protocol']=digest(PROTOCOL.with_name('closed-return-check.md'))
    if read(round_path(number)/'freeze.json')['spec'].get('architecture')=='forecast_actor':
        s['attainable_protocol']=digest(PROTOCOL.with_name('attainable-return-check.md'))
    if read(round_path(number)/'freeze.json')['spec'].get('architecture')=='query_actor':
        s['query_protocol']=digest(PROTOCOL.with_name('query-intervention-check.md'))
    if read(round_path(number)/'freeze.json')['spec'].get('architecture')=='population_tree':
        s['tree_protocol']=digest(PROTOCOL.with_name('population-tree-check.md'))
        frozen=read(round_path(number)/'freeze.json')
        if any(digest(ROOT/n)!=h for n,h in frozen['files'].items()):
            raise ValueError('Training sources changed before independent confirmation')
        s['evaluation_sources']={name:digest(ROOT/name) for name in
            ('scripts/evaluate_drl_epochs.py','scripts/report_drl_epochs.py','scripts/confirm_drl.py',
             'scripts/drl_uncertainty.py','scripts/run_redesign_pilot.py','agent/deployment.py','agent/tree_baseline.py')}
    with run_lock(path.parent):
        if path.exists():
            raise ValueError('Concurrent confirmation choice')
        atomic_json(path,s)
    return s


def report(panel):
    s=selection(panel);number=s['round'];dest=STUDY/'reports'/str(panel)
    for p,rounds in [(1,s['rounds']),(panel,[number])]:
        arch=read(round_path(number)/'freeze.json')['spec']['architecture']
        entries=[*roster(),*(e for n in rounds for e in deep_entries(n))]
        for mode in mechanism_views(arch):
            extra=deep_entries(number,mode)
            entries.extend(extra[:1] if mode in DETERMINISTIC_VIEWS else extra)
        g,atoms=collect(p,entries); rr=stats(p,g,number)
        write_csv(dest/f'panel_{p}_effects.csv',rr)
        write_csv(dest/f'panel_{p}_scores.csv',atoms)
        cell_rows=[]
        meta=[r for r,_ in cases(p)]
        for (family,method),v in g.items():
            by_case=np.stack(v).mean(0)
            for cell in range(18):
                pos=[i for i,r in enumerate(meta) if r['cell']==cell]
                cell_rows.append(dict(family=family,method=method,cell=cell,cases=len(pos),orders=meta[pos[0]]['orders'],
                                      rho=meta[pos[0]]['rho'],due=meta[pos[0]]['due'],eta=by_case[pos].mean()))
        write_csv(dest/f'panel_{p}_cells.csv',cell_rows)
        if p==panel:
            controls=control_rows(rr)
            strongest=max(controls,key=lambda r:r['eta'])
            chosen=next(r for r in rr if r['family']=='deep')
            mechanisms={r['family']:r for r in rr if r['family'] in mechanism_views(arch)}
            seed_rows=[]
            for seed,values in enumerate(g['deep',f'r{number:02}'],1):
                for key in ((strongest['family'],strongest['method']),('prior_only',f'r{number:02}'),('initial',f'r{number:02}')):
                    baseline=g[key][seed-1] if key[0]=='initial' else np.stack(g[key]).mean(0)
                    d=values-baseline
                    seed_rows.append(dict(seed=seed,against='/'.join(key),cases=len(d),eta=values.mean(),
                                          lead=d.mean(),wins=int((d>1e-10).sum()),ties=int((abs(d)<=1e-10).sum()),
                                          losses=int((d < -1e-10).sum())))
            write_csv(dest/'confirmation_seed_effects.csv',seed_rows)
            comparator=np.maximum.reduce([np.stack(v).mean(0) for (f,m),v in g.items() if f in ('fixed','stream','rule','planner')])
            d=np.stack(g['deep',f'r{number:02}']).mean(0)-comparator
            ranking=dict(wins=int((d>1e-10).sum()),ties=int((abs(d)<=1e-10).sum()),losses=int((d < -1e-10).sum()))
    external=len(controls)==31 and all(r['lead']>1e-10 for r in controls)
    learning=all(r['lead']>1e-10 for r in mechanisms.values())
    verdict=dict(round=number,panel=panel,passed=external and learning,external_passed=external,
                 learned_gain_passed=learning,mechanisms=mechanisms,
                 selected=chosen,strongest=strongest,simultaneous=ranking,
                 selection=digest(STUDY/'selections'/f'{panel}.json'),
                 files={p.name:digest(p) for p in dest.glob('*.csv')})
    atomic_json(dest/'verdict.json',verdict)
    return verdict


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('select','report'))
    parser.add_argument('--round',type=int)
    parser.add_argument('--panel',type=int,default=201)
    args=parser.parse_args()
    if args.action=='select':
        s=select(args.round,args.panel)
        cases(args.panel)
        print('Frozen',s['round'],s['panel'],s['utc'])
    else:
        print(json.dumps(report(args.panel),ensure_ascii=False))


if __name__=='__main__':
    main()
