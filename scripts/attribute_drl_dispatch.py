"""Attribute a terminal fulfilment gap to individual changes of dispatch on the same order stream."""
import argparse
from collections import Counter
from dataclasses import asdict
import inspect

from _bootstrap import ROOT
import numpy as np
import torch

from configs.experiment import config, environment_config
from environment.public import SchedulingEnv
from evaluate_drl_epochs import cases, deep_entries, evaluated, load, selection
from result.storage import atomic_json, object_hash
from train_drl_epochs import STUDY, read


def dynamic_key(env):
    arrays=(env.status,env.stage,env.machine_free_at,env.machine_busy_with,
            env.machine_busy_time,env.order_outcome)
    return (env.now,env.step_count,env.n_completed,env.n_discarded,*(a.tobytes() for a in arrays))


def terminal_count(env):
    if not env.done or env.truncated or np.any(env.order_outcome<0) or env.n_completed!=env.order_outcome.sum():
        raise ValueError('The policy continuation did not determine every terminal order outcome')
    return int(env.n_completed)


def attribute_case(instance,cfg,trained,baseline,expected,reference):
    """Switch one more prefix action from baseline to trained, settling the entire remaining shop."""
    env=SchedulingEnv(instance,cfg)
    actions={};outcomes={};suffix_steps=0

    def base_action(branch):
        key=dynamic_key(branch)
        if key not in actions:
            actions[key]=baseline.act_public(branch.public_state())
        return actions[key]

    def finish(branch):
        nonlocal suffix_steps
        visited=[]
        while not branch.done:
            k=dynamic_key(branch)
            if k in outcomes:
                total=outcomes[k]
                break
            visited.append(k)
            branch.step(base_action(branch));suffix_steps+=1
        else:
            total=terminal_count(branch)
        for k in visited:
            outcomes[k]=total
        return total

    original=finish(SchedulingEnv(instance,cfg));last=original
    if original!=int(reference['completed']):
        raise ValueError('The reference continuation did not reproduce its sealed outcome')
    changes=[];trace=[]
    while not env.done:
        public=env.public_state();action=trained.act_public(public);ref=base_action(env)
        _,_,info=env.step(action)
        trace.append(dict(step=env.step_count,action=asdict(action),completed=int(info['d_completed'])))
        if action!=ref:
            new=finish(SchedulingEnv.from_state_dict(env.state_dict()))
            changes.append(dict(step=env.step_count,visible_orders=len(public.status),legal_actions=len(public.raw_actions),
                                action=asdict(action),baseline_action=asdict(ref),before=last,after=new,gain=new-last))
            last=new
    final=terminal_count(env)
    if (final!=int(expected['completed']) or last!=final or object_hash(trace)!=expected['trace_sha']
            or sum(event['gain'] for event in changes)!=final-original):
        raise ValueError('The action contributions do not sum to the reproduced terminal difference')
    return dict(case=expected['case'],cell=expected['cell'],orders=instance.order_count,seed_steps=env.step_count,
                reference_completed=original,trained_completed=final,gain=final-original,
                counterfactual_steps=suffix_steps,trace_sha=expected['trace_sha'],changes=changes)


def kernel_identity():
    return object_hash([inspect.getsource(f) for f in (dynamic_key,terminal_count,attribute_case)])


def evidence_directory():
    return STUDY/'qa'/'dispatch_attribution'/kernel_identity()[:16]


def audit(number,panel,seed,view):
    if panel!=1:
        verdict=read(STUDY/'reports'/str(panel)/'verdict.json')
        if verdict['round']!=number or selection(panel)['round']!=number:
            raise ValueError('Case attribution requires a completed confirmation for this frozen candidate')
    trained_entry=deep_entries(number)[seed-1]
    control_seed=1 if view=='prior_only' else seed
    baseline_entry=deep_entries(number,view)[control_seed-1]
    main=evaluated(panel,trained_entry);base=evaluated(panel,baseline_entry)
    identity=dict(round=number,panel=panel,seed=seed,view=view,source=kernel_identity(),
                  main=object_hash([(r['case'],r['trace_sha'],r['completed']) for r in main]),
                  reference=object_hash([(r['case'],r['trace_sha'],r['completed']) for r in base]))
    root=evidence_directory()/f'r{number:02}_p{panel}_{view}_s{seed}'
    root.mkdir(parents=True,exist_ok=True)
    main_model,_=load(trained_entry);base_model,_=load(baseline_entry)
    cfg=environment_config(config());evidence=[]
    for (meta,inst),expected,reference in zip(cases(panel),main,base,strict=True):
        if meta['case']!=expected['case'] or meta['case']!=reference['case']:
            raise ValueError('Unpaired case in dispatch attribution')
        path=root/f'{meta["case"]}.json'
        if path.exists():
            record=read(path)
            if (record['identity']!=identity or record['hash']!=object_hash(record['evidence'])
                    or record['evidence']['trace_sha']!=expected['trace_sha']):
                raise ValueError(f'Attribution cache differs: {path}')
            ev=record['evidence']
        else:
            ev=attribute_case(inst,cfg,main_model,base_model,expected,reference)
            atomic_json(path,dict(identity=identity,hash=object_hash(ev),evidence=ev))
        evidence.append(ev)
    summary={}
    for label,rows in [('fixed',[r for r in evidence if r['cell']<0]),('panel',[r for r in evidence if r['cell']>=0])]:
        if not rows:continue
        gains=[q['gain'] for r in rows for q in r['changes']]
        summary[label]=dict(cases=len(rows),changed_actions=len(gains),positive=sum(v>0 for v in gains),
            neutral=sum(v==0 for v in gains),negative=sum(v<0 for v in gains),net_orders=sum(gains),
            decision_steps=sum(r['seed_steps'] for r in rows),counterfactual_steps=sum(r['counterfactual_steps'] for r in rows),
            equal_case_gap=float(np.mean([r['gain']/r['orders'] for r in rows])))
    result=dict(identity=identity,summary=summary,case_hashes={r['case']:object_hash(r) for r in evidence},
                interpretation='Realized single-stream prefix replacements with causal baseline continuation. '
                'Contributions telescope exactly within a case. Different changes on the same case are dependent.')
    atomic_json(root/'summary.json',result)
    return result


def change_type(event):
    before=event['baseline_action'];after=event['action']
    if not before:
        return 'dispatch_instead_of_wait'
    if not after:
        return 'wait_instead_of_dispatch'
    if before['order']==after['order']:
        return 'machine_for_same_order'
    if before['machine']==after['machine']:
        return 'order_on_same_machine'
    return 'order_and_machine'


def summarize(number,panel,view):
    folder=evidence_directory()
    records=[]
    for seed in (1,2,3):
        root=folder/f'r{number:02}_p{panel}_{view}_s{seed}'
        info=read(root/'summary.json')
        if (info['identity']['source']!=kernel_identity() or info['identity']['view']!=view
                or info['identity']['round']!=number or info['identity']['panel']!=panel or info['identity']['seed']!=seed):
            raise ValueError('Incompatible attribution study')
        for case,expected in info['case_hashes'].items():
            row=read(root/f'{case}.json')
            r=row['evidence']
            if (row['identity']!=info['identity'] or row['hash']!=expected or object_hash(r)!=expected
                    or sum(a['gain'] for a in r['changes'])!=r['trained_completed']-r['reference_completed']):
                raise ValueError(f'Inconsistent dispatch evidence for {case}')
            records.append((seed,r))
    output={}
    for name,rows in [('fixed',[(s,r) for s,r in records if r['cell']<0]),
                      ('panel',[(s,r) for s,r in records if r['cell']>=0])]:
        if not rows:
            continue
        classes={};outcome=Counter();action_changes=0
        for _,r in rows:
            for event in r['changes']:
                label=change_type(event);effect=event['gain'];sign='gain' if effect>0 else 'loss' if effect<0 else 'tie'
                classes.setdefault(label,Counter())[sign]+=1;classes[label]['net_orders']+=effect
                outcome[sign]+=1;outcome['positive_orders']+=max(effect,0);outcome['lost_orders']+=max(-effect,0)
                action_changes+=1
        output[name]=dict(cases=len({r['case'] for _,r in rows}),seeds=3,trajectories=len(rows),changed_actions=action_changes,
            steps=sum(r['seed_steps'] for _,r in rows),counterfactual_steps=sum(r['counterfactual_steps'] for _,r in rows),
            changes_by_kind={k:dict(v) for k,v in sorted(classes.items())},**outcome,
            equal_case_gap=float(np.mean([r['gain']/r['orders'] for _,r in rows])),
            by_case=[dict(seed=s,case=r['case'],orders=r['orders'],gain=r['gain'],changed=len(r['changes']),
                          hash=object_hash(r)) for s,r in rows])
    result=dict(round=number,panel=panel,baseline=view,summary=output,
                interpretation='Successive prefixes use one additional learned dispatch, followed by a causal baseline '
                'on the same real stream. Only terminal fulfilment differences are counted. Attribution is order-dependent.')
    atomic_json(folder/f'r{number:02}_p{panel}_{view}.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--round',type=int,required=True);p.add_argument('--panel',type=int,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--seed',type=int,choices=(1,2,3))
    mode.add_argument('--summarize',action='store_true')
    p.add_argument('--baseline',choices=('prior_only','attainable_only','transfer_only'),default='prior_only')
    a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.summarize:
        r=summarize(a.round,a.panel,a.baseline)
        print({k:{key:v for key,v in row.items() if key!='by_case'} for k,row in r['summary'].items()},flush=True)
    else:
        print(audit(a.round,a.panel,a.seed,a.baseline)['summary'],flush=True)
