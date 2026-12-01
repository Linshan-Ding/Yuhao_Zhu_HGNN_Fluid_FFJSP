"""Paired fixed-instance and transfer evaluation for the deep epoch study."""
import argparse
from dataclasses import dataclass
from functools import lru_cache
import json

from _bootstrap import ROOT
import numpy as np
import torch

from agent.deployment import build_policy
from agent.rules import RulePolicy
from configs.experiment import RunSpec, config, environment_config
from data.generator import load_instance_csv, save_instance_csv
from result.evaluation import load_policy
from result.provenance import evaluation_hash
from result.storage import atomic_json, digest, object_hash, run_lock, state_hash
from environment.interfaces import Dispatch, Wait
import run_redesign_pilot as old
from compare_redesign_pilot import verified_scores as verify_previous_scores
from train_drl_epoch_controls import ARCHIVE, CASE, FAMILIES, STUDY, specs_for
from train_drl_epochs import PROTOCOL, read, round_path

DEEP_VIEWS=('initial','deep','neural_only','prior_only','reset_continuation','shallow_prior','paired_search','option_prior',
            'closed_search','attainable_only','cheap_only','transfer_only','six_only')
DETERMINISTIC_VIEWS=('prior_only','shallow_prior','paired_search','option_prior','closed_search','cheap_only','six_only')


def mechanism_views(architecture):
    groups=['initial','neural_only','prior_only']
    if architecture=='population_tree':
        return [*groups,'cheap_only','transfer_only','six_only','shallow_prior','option_prior','paired_search','closed_search']
    if architecture=='query_actor':
        return [*groups,'cheap_only','transfer_only','shallow_prior','option_prior','paired_search','closed_search']
    if architecture in ('neural_planning','option_iteration','paired_policy'):
        groups.append('reset_continuation')
    if architecture in ('option_iteration','paired_policy','intervention_actor','forecast_actor'):
        groups.append('shallow_prior')
    if architecture in ('intervention_actor','forecast_actor'):
        groups.extend(('paired_search','option_prior'))
    if architecture=='forecast_actor':
        groups.extend(('closed_search','attainable_only'))
    return groups


@dataclass(frozen=True)
class Entry:
    family: str
    method: str
    seed: int
    run: object = None
    spec: object = None
    previous: tuple | None = None

    @property
    def key(self):
        return self.family,self.method,self.seed


@lru_cache
def roster():
    entries=[]
    for key,run,spec in old.controls('all'):
        family,method,seed=key
        entries.append(Entry({'archive':'fixed','matched':'stream','rule':'rule'}[family],method,seed,run,spec,key))
    for family in FAMILIES:
        for spec in specs_for(family)[1]:
            entries.append(Entry('fixed',spec.method,spec.seed,STUDY/'controls'/family/'runs'/spec.name,spec))
    for n in (1,2):
        entries.append(Entry('planner',['reservation','legal_rollout'][n-1],0,previous=('design',f'r{n:02}',0)))
    if len(entries)!=75 or len({e.key for e in entries})!=75:
        raise ValueError('Control roster is incomplete')
    return tuple(entries)


def deep_entries(n,family='deep'):
    return [Entry(family,f'r{n:02}',s,round_path(n)/f'seed{s}') for s in (1,2,3)]


def artifact(e):
    if e.family=='rule':
        return e.method
    if e.family=='planner':
        n=1 if e.method=='reservation' else 2
        p=old.round_root(n)
        r=read(p/'freeze.json')
        if digest(p/'source.py')!=r['policy']:
            raise ValueError('Planner snapshot changed')
        return object_hash(r)
    if e.family in DEEP_VIEWS:
        p=e.run/('checkpoint_initial.pt' if e.family=='initial' else 'checkpoint_final.pt')
        seal=read(e.run/'complete.json')
        if seal['epoch']!=1500 or seal['seed']!=e.seed or seal['files'][p.name]!=digest(p):
            raise ValueError(f'Invalid trained policy: {p}')
        if e.family=='reset_continuation':
            initial=e.run/'checkpoint_initial.pt'
            if digest(initial)!=seal['files'][initial.name]:
                raise ValueError('Initial executable policy checkpoint changed')
            return object_hash([seal['files'][p.name],seal['files'][initial.name],'reset_target_only'])
        if e.family in ('paired_search','option_prior','closed_search'):
            n={'paired_search':8,'option_prior':7,'closed_search':9}[e.family]
            return object_hash([seal['files'][p.name],digest(ROOT/f'configs/drl_rounds/r{n:02}.json'),e.family])
        return seal['files'][p.name]
    p=e.run/e.spec.final_checkpoint
    h=read(e.run/'completion_manifest.json')['files'][p.name]
    status=read(e.run/'status.json')
    if digest(p)!=h or status['status']!='complete' or (e.family=='fixed' and status['epochs']!=1500):
        raise ValueError(f'Unverified control: {p}')
    return h


def load(e):
    if e.family=='rule':
        return RulePolicy(e.method),False
    if e.family=='planner':
        return old.candidate(1 if e.method=='reservation' else 2)[0],True
    if e.family in DEEP_VIEWS:
        cp=e.run/('checkpoint_initial.pt' if e.family=='initial' else 'checkpoint_final.pt')
        saved=torch.load(cp,map_location='cpu',weights_only=False)
        ident=read(e.run.parent/'freeze.json')
        if (saved['identity']!=object_hash(ident) or saved['model_sha']!=state_hash(saved['model'])
                or saved['seed']!=e.seed or saved['epoch']!=(0 if e.family=='initial' else 1500)):
            raise ValueError(f'Checkpoint metadata mismatch: {cp}')
        if saved['spec'].get('architecture')=='population_tree' and e.family in ('deep','initial','neural_only','prior_only','cheap_only','transfer_only','six_only'):
            if e.family in ('prior_only','six_only'):
                from agent.tree_baseline import RecourseReference
                return RecourseReference(saved['spec'],e.family),True
            if e.family=='cheap_only':
                from agent.forecast_actor import ForecastSearch
                return ForecastSearch(saved['spec']),True
            model=build_policy(saved['spec']).eval();model.load_state_dict(saved['model']);model.view=e.family
            return model,True
        if saved['spec'].get('architecture')=='query_actor' and e.family in ('deep','initial','neural_only','prior_only','cheap_only','transfer_only'):
            model=build_policy(saved['spec']).eval();model.load_state_dict(saved['model'])
            model.view='adviser_only' if e.family=='prior_only' else e.family
            return model,True
        if e.family=='prior_only' and saved['spec'].get('architecture')=='intervention_actor':
            from agent.intervention_actor import ClosedSearchPolicy
            return ClosedSearchPolicy(saved['spec']),True
        if e.family=='prior_only' and saved['spec'].get('architecture')=='forecast_actor':
            from agent.forecast_actor import ForecastSearch
            return ForecastSearch(saved['spec']),True
        if e.family=='closed_search':
            from agent.intervention_actor import ClosedSearchPolicy
            return ClosedSearchPolicy(read(ROOT/'configs/drl_rounds/r09.json')),True
        if e.family=='paired_search':
            from agent.paired_policy import PairedSearchPolicy
            return PairedSearchPolicy(read(ROOT/'configs/drl_rounds/r08.json')),True
        if e.family=='option_prior':
            from agent.option_iteration import StaticOptionSearch
            return StaticOptionSearch(read(ROOT/'configs/drl_rounds/r07.json')),True
        if e.family=='prior_only' and saved['spec'].get('architecture')=='paired_policy':
            from agent.paired_policy import PairedSearchPolicy
            return PairedSearchPolicy(saved['spec']),True
        if e.family=='prior_only' and saved['spec'].get('architecture')=='option_iteration':
            from agent.option_iteration import StaticOptionSearch
            return StaticOptionSearch(saved['spec']),True
        if e.family in ('prior_only','shallow_prior'):
            return SearchPrior(saved['spec']),True
        model=build_policy(saved['spec']).eval()
        model.load_state_dict(saved['model'])
        if e.family=='reset_continuation':
            init=torch.load(e.run/'checkpoint_initial.pt',map_location='cpu',weights_only=False)
            model.target.load_state_dict({k.removeprefix('target.'):v for k,v in init['model'].items() if k.startswith('target.')})
            model._packed=None
        if e.family=='neural_only':
            with torch.no_grad():
                model.skip.weight.zero_()
        if e.family=='attainable_only':
            with torch.no_grad():
                model.ppo.weight.zero_();model.projection.weight.zero_()
        return model,True
    return load_policy(e.run/e.spec.final_checkpoint,e.spec)[0],False


class SearchPrior:
    """Mechanism ablation using only the untrained public action-value estimate."""
    def __init__(self, spec):
        self.spec=spec

    def act_public(self,state):
        i=0
        if len(state.raw_actions)>1:
            if self.spec.get('architecture') in ('search_value','neural_planning','option_iteration','paired_policy','intervention_actor','forecast_actor','query_actor','population_tree'):
                from agent.search_value import search_features
                frame=search_features(state,self.spec)
            elif self.spec.get('encoder')=='event_frontier':
                from agent.event_frontier import encode_frontier
                frame=encode_frontier(state)
            elif self.spec.get('encoder')=='conditional_tree':
                from agent.recourse_tree import encode_tree
                frame=encode_tree(state)
            else:
                from agent.recourse_features import encode_public
                frame=encode_public(state,self.spec['feature_level'])
            i=int(frame[:,28].argmax())
        t,m,o=state.raw_actions[i]
        return Wait() if t<0 else Dispatch(int(state.original_ids[o]),int(m))


def selection(panel):
    s=read(STUDY/'selections'/f'{panel}.json')
    if (s['panel']!=panel or s['protocol']!=digest(PROTOCOL)
            or s['mechanism_protocol']!=digest(PROTOCOL.with_name('mechanism-check.md'))):
        raise ValueError('Wrong confirmation selection')
    if s['finals']!=[artifact(e) for e in deep_entries(s['round'])]:
        raise ValueError('Selected weights changed')
    if 'intervention_protocol' in s and s['intervention_protocol']!=digest(PROTOCOL.with_name('closed-return-check.md')):
        raise ValueError('Closed-return confirmation protocol changed')
    if 'attainable_protocol' in s and s['attainable_protocol']!=digest(PROTOCOL.with_name('attainable-return-check.md')):
        raise ValueError('Attainable-return confirmation protocol changed')
    for field,file in (('query_protocol','query-intervention-check.md'),('tree_protocol','population-tree-check.md')):
        if field in s and s[field]!=digest(PROTOCOL.with_name(file)):
            raise ValueError('The scheduling policy improvement protocol changed')
    if any(digest(ROOT/f)!=h for f,h in s.get('evaluation_sources',{}).items()):
        raise ValueError('Independent evaluation source differs from the frozen decision')
    return s


@lru_cache(maxsize=3)
def cases(panel):
    if panel==1:
        return old.panel_data(1)
    if panel<201:
        raise ValueError('Use development panel 1 or confirmation panels from 201')
    selection(panel)
    root=STUDY/'panels'/str(panel)
    p=root/'manifest.json'
    if not p.is_file():
        with run_lock(root):
            if not p.is_file():
                m=[]
                for cell,(orders,rho,due) in enumerate(old.CELLS):
                    for rep in range(3):
                        inst=old.cell_case(panel,cell,rep)
                        f=save_instance_csv(inst,root/f'{inst.instance_id}.csv')
                        m.append(dict(case=inst.instance_id,file=f.name,sha=digest(f),cell=cell,orders=orders,rho=rho,due=due))
                atomic_json(p,m)
    meta=read(p)
    earlier={r['sha'] for f in (old.STUDY/'panels').glob('*/manifest.json') for r in read(f)}
    earlier.update(r['sha'] for f in root.parent.glob('*/manifest.json') if int(f.parent.name)<panel for r in read(f))
    if len(meta)!=54 or len({r['sha'] for r in meta})!=54 or any(r['sha'] in earlier for r in meta):
        raise ValueError('Duplicate confirmation case')
    result=[]
    for r in meta:
        f=root/r['file']
        if digest(f)!=r['sha']:
            raise ValueError(f'Case changed: {f}')
        result.append((r,load_instance_csv(f,tier='drl-confirm',instance_id=r['case'])))
    return result


def eval_path(panel,e):
    return STUDY/'eval'/str(panel)/e.family/f'{e.method}_s{e.seed}'


def header(panel,e):
    return dict(key=list(e.key),artifact=artifact(e),protocol=digest(PROTOCOL),environment=evaluation_hash(),
                episode=old.EPISODE_HASH,panel=object_hash([r for r,_ in cases(panel)]))


def evaluated(panel,e,run_missing=False):
    if panel!=1 and e.family in DEEP_VIEWS and e.method!=f'r{selection(panel)["round"]:02}':
        raise ValueError('Only the frozen candidate can be opened on this panel')
    key=header(panel,e)
    inputs=cases(panel)
    if panel==1 and e.previous:
        return verify_previous_scores(panel,e.previous,key['artifact'],[r for r,_ in inputs])
    root=eval_path(panel,e);marker=root/'complete.json'
    if not marker.exists() and run_missing:
        with run_lock(root):
            if not marker.exists():
                policy,is_public=load(e)
                scores=[];traces=[]
                cfg=environment_config(config())
                for r,inst in inputs:
                    metrics,trace=old.episode(policy,'design' if is_public else 'reference',inst,cfg)
                    scores.append(dict(case=r['case'],cell=r['cell'],**metrics))
                    traces.append(dict(case=r['case'],trace=trace))
                atomic_json(root/'scores.json',scores)
                (root/'actions.jsonl').write_text(''.join(json.dumps(t,separators=(',',':'))+'\n' for t in traces),encoding='utf-8')
                atomic_json(marker,dict(identity=key,files={f:digest(root/f) for f in ('scores.json','actions.jsonl')}))
    seal=read(marker)
    if seal['identity']!=key or set(seal['files'])!={'scores.json','actions.jsonl'} or any(digest(root/f)!=h for f,h in seal['files'].items()):
        raise ValueError(f'Changed evaluation: {root}')
    scores=read(root/'scores.json')
    with (root/'actions.jsonl').open(encoding='utf-8') as f:
        for (case,_),row,line in zip(inputs,scores,f,strict=True):
            raw=json.loads(line);tr=raw['trace']
            if (row['case']!=case['case'] or raw['case']!=case['case'] or row['orders']!=case['orders']
                    or object_hash(tr)!=row['trace_sha'] or len(tr)!=row['steps']
                    or sum(v['completed'] for v in tr)!=row['completed'] or len(set(row['fulfilled']))!=row['completed']
                    or not math_close(row['eta'],row['completed']/row['orders'])):
                raise ValueError(f'Outcome and trajectory disagree: {root}')
    return scores


def math_close(x,y):
    return abs(x-y)<1e-10


def show(panel,e):
    rows=evaluated(panel,e,True)
    mean=np.mean([r['eta'] for r in rows if r['cell']>=0])
    anchor=[r['completed'] for r in rows if r['cell']<0]
    print(*e.key,f'{100*mean:.3f}%',anchor,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=(*DEEP_VIEWS,'controls','new-controls'))
    parser.add_argument('--round',type=int,default=1)
    parser.add_argument('--panel',type=int,default=1)
    parser.add_argument('--seed',type=int,choices=(0,1,2,3))
    parser.add_argument('--control-family',choices=('fixed','stream','rule','planner'))
    parser.add_argument('--ready-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    entries=roster() if args.group in ('controls','new-controls') else deep_entries(args.round,args.group)
    if args.control_family and args.group not in ('controls','new-controls'):
        parser.error('--control-family applies to comparator evaluations')
    for e in entries:
        if args.control_family and e.family!=args.control_family:
            continue
        if args.seed is not None and e.seed!=args.seed:
            continue
        if args.group=='new-controls' and e.previous:
            continue
        if args.ready_only and e.run and not (e.run/('complete.json' if args.group in DEEP_VIEWS else 'completion_manifest.json')).is_file():
            continue
        if args.ready_only and e.family in ('fixed','stream') and read(e.run/'status.json')['status']!='complete':
            continue
        show(args.panel,e)


if __name__=='__main__':
    main()
