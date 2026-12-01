"""Separate actor learning from exploration annealing on the same fully settled fixed shop."""
import argparse
from copy import deepcopy
import hashlib
import json
import time
from zipfile import ZIP_DEFLATED, ZipFile

from _bootstrap import ROOT
import numpy as np
import torch

from agent.tree_dispatch import TreeActorCritic, pack_tree
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from dispatch_experience_tree import ExperienceTree, tree_episode
from environment.public import SchedulingEnv
from result.storage import atomic_json, digest, object_hash, replace_file, run_lock, state_hash
from train_drl_epochs import ANCHOR, PROTOCOL, STUDY, read, round_path
from tree_policy_learning import PublicMenus


REPEATS = 96
DRAW_SEED = 59153317
CONDITIONS = ('initial_early', 'initial_late', 'learned_early', 'learned_late')


def actors(run, frozen, seed):
    seal = read(run/'complete.json')
    if (seal['identity'] != object_hash(frozen) or seal['epoch'] != 1500 or seal['seed'] != seed or
            any(digest(run/name) != seal['files'][name] for name in
                ('checkpoint_initial.pt','checkpoint_last.pt','checkpoint_final.pt','batches/0001.json'))):
        raise ValueError('Expected a sealed 1,500-epoch candidate with the original actor and learner')
    initial, final, retained = [torch.load(run/name,map_location='cpu',weights_only=False) for name in
                                ('checkpoint_initial.pt','checkpoint_last.pt','checkpoint_final.pt')]
    if any(c['identity']!=seal['identity'] or c['seed']!=seed for c in (initial,final,retained)):
        raise ValueError('Candidate identity changed across training checkpoints')
    a=TreeActorCritic(frozen['spec']).eval();a.load_state_dict(initial['model'])
    b=deepcopy(a);b.load_state_dict(final['learner'])
    start=deepcopy(initial['model'])
    # Both adviser ensembles and their decision thresholds were frozen after pretraining.
    # The training initializer on disk predates that pretraining. Reconstitute the actual start of PPO.
    for k,v in final['learner'].items():
        if k.startswith(('returns.','backup.')) or k in ('threshold','gain_threshold'):
            if not torch.equal(v,retained['model'][k]):
                raise ValueError('A fixed adviser differs in the persistent and deployed actors')
            start[k]=v
    a.load_state_dict(start)
    if (not torch.equal(a.projection.weight,b.projection.weight) or a.projection.weight.count_nonzero()
            or torch.equal(a.actor.weight,b.actor.weight)):
        raise ValueError('The controlled comparison requires the actual pre- and post-training sampling actors')
    return {'initial':a,'learned':b},seal


def factorial(rows):
    if [r['replicate'] for r in rows]!=list(range(REPEATS)):
        raise ValueError('Missing or duplicate common random draw')
    scores={k:np.asarray([r['conditions'][k]['completed'] for r in rows],dtype=float) for k in CONDITIONS}
    if any(not np.isfinite(v).all() or np.any((v<0)|(v>24)|(v!=np.rint(v))) for v in scores.values()):
        raise ValueError('Invalid settled fulfilment count in the paired exploration diagnostic')
    rng=np.random.default_rng(634515)
    draws=rng.integers(REPEATS,size=(10000,REPEATS))
    effects={}
    differences={
        'weights_at_early_noise':scores['learned_early']-scores['initial_early'],
        'weights_at_late_noise':scores['learned_late']-scores['initial_late'],
        'annealing_initial_weights':scores['initial_late']-scores['initial_early'],
        'annealing_learned_weights':scores['learned_late']-scores['learned_early'],
    }
    differences['interaction']=differences['weights_at_late_noise']-differences['weights_at_early_noise']
    for key,d in differences.items():
        measured=d/24
        lo,hi=np.quantile(measured[draws].mean(1),[.025,.975])
        effects[key]=dict(mean_orders=d.mean(),eta_difference=measured.mean(),lo=lo,hi=hi,
                          positive=int((d>0).sum()),equal=int((d==0).sum()),negative=int((d<0).sum()))
    return {k:dict(mean_orders=v.mean(),mean_eta=v.mean()/24) for k,v in scores.items()},effects


def audit(number,seed):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    root=round_path(number);frozen=read(root/'freeze.json');spec=frozen['spec'];run=root/f'seed{seed}'
    if spec['architecture']!='population_tree' or spec['epochs']!=1500 or digest(ANCHOR)!=frozen['training_case']:
        raise ValueError('This diagnostic uses the registered scheduling-tree PPO schedule')
    sources=('scripts/train_tree_policy.py','scripts/dispatch_experience_tree.py','agent/tree_dispatch.py','scripts/tree_policy_learning.py')
    if any(digest(ROOT/k)!=frozen['files'][k] for k in sources):raise ValueError('The frozen training sampler changed')
    models,seal=actors(run,frozen,seed)
    settings={n:dict(temperature=1.22-.48*t/1500,epsilon=.095-.065*t/1500) for n,t in (('early',0),('late',1488))}
    identity=dict(round=number,seed=seed,case=digest(ANCHOR),training_receipt=digest(run/'complete.json'),
        train_sources={k:frozen['files'][k] for k in sources},program=digest(__file__),repeats=REPEATS,draw_domain=DRAW_SEED,
        behavior={k:state_hash(m.state_dict()) for k,m in models.items()},sampling=settings,
        conditioned_on='A single fixed order stream and two sampling policies from the same training run. '
                       'Intervals resample only exploration randomness. These episodes are evaluation work.')
    dest=STUDY/'qa/exploration_factorial'/f'r{number:02}_s{seed}'/object_hash(identity)[:16]
    cfg=environment_config(config());shop=load_instance_csv(ANCHOR);menus=PublicMenus(spec);cache={k:{} for k in models}

    def sample(actor,noise,rng):
        row,_=tree_episode(models[actor],shop,cfg,menus,ExperienceTree(),rng,cache[actor],'ppo',packer=pack_tree,
                           ppo_trace=[],role='on_policy_ppo',**settings[noise])
        return {k:row[k] for k in ('actions','completed','steps','sampled_decisions')}

    with run_lock(dest):
        marker=dest/'selection.json'
        if marker.is_file() and read(marker)!=identity:raise ValueError('The paired exploration design changed')
        atomic_json(marker,identity)
        actual=read(run/'batches/0001.json')['rows'][:3]
        rng=np.random.default_rng(np.random.SeedSequence([16723817,seed]));initial_check=[]
        for event in actual:
            duplicate=sample('initial','early',rng);h=object_hash(duplicate['actions'])
            if h!=object_hash(event['actions']) or event['completed']!=duplicate['completed']:
                raise ValueError('Reconstructed behavior failed to reproduce an actual first-batch PPO trajectory')
            initial_check.append(h)
        parts=[];files=[marker,ROOT/'scripts/audit_drl_exploration.py',run/'batches/0001.json'];physical_steps=0
        started=time.monotonic()
        for rep in range(REPEATS):
            file=dest/f'draw_{rep:03}.json'
            if not file.is_file():
                scores={}
                for condition in CONDITIONS:
                    actor,noise=condition.split('_');rng=np.random.default_rng(np.random.SeedSequence([DRAW_SEED,seed,rep]))
                    scores[condition]=sample(actor,noise,rng)
                body=dict(replicate=rep,conditions=scores)
                atomic_json(file,dict(identity=object_hash(identity),payload=body,sha256=object_hash(body)))
            item=read(file);body=item['payload']
            if (item['identity']!=object_hash(identity) or item['sha256']!=object_hash(body) or body['replicate']!=rep
                    or set(body['conditions'])!=set(CONDITIONS)):
                raise ValueError('Changed evaluation draw or missing actor/sampling condition')
            for case in body['conditions'].values():
                env=SchedulingEnv(shop,cfg)
                for act in case['actions']:
                    a=tuple(act)
                    if env.done or a not in env.candidate_actions():raise ValueError('Invalid stored evaluation action')
                    env.step(a)
                if (not env.done or env.truncated or np.any(env.order_outcome<0) or case['completed']!=env.n_completed
                        or case['steps']!=env.step_count):raise ValueError('A paired draw does not reproduce its terminal score')
                physical_steps+=env.step_count
            parts.append(body);files.append(file)
            if (rep+1)%24==0:print(f'Verified {rep+1}/{REPEATS} four-way exploration draws',flush=True)
        summaries,effects=factorial(parts)
        summary=dict(identity=identity,conditions=summaries,effects=effects,first_ppo_action_hashes=initial_check,
            original_first_ppo_steps=sum(r['steps'] for r in actual),evaluation_steps=physical_steps,
            independent_action_replay_steps=physical_steps,factorial_episodes=4*REPEATS,
            initial_behavior_replays=len(actual),independent_trajectory_replays=4*REPEATS,
            elapsed_seconds_this_invocation=time.monotonic()-started,metered_native_steps_this_invocation=menus.native_work,
            final_checkpoint=seal['files']['checkpoint_final.pt'])
        atomic_json(dest/'summary.json',summary);files.append(dest/'summary.json')
        output=PROTOCOL.parent/'evidence/engineering'/f'r{number:02}_s{seed}_exploration_factorial.zip'
        tmp=output.with_suffix('.partial');hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        with ZipFile(tmp,'w',compression=ZIP_DEFLATED) as archive:
            for name in hashes:archive.write(ROOT/name,name)
            archive.writestr('manifest.json',json.dumps(dict(files=hashes),indent=2))
        with ZipFile(tmp) as archive:
            if archive.testzip() or any(hashlib.sha256(archive.read(k)).hexdigest()!=h for k,h in hashes.items()):
                raise ValueError('The portable exploration diagnostic is corrupt')
        replace_file(tmp,output)
        print(output,summary['conditions'],summary['effects'],flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round',type=int,required=True)
    p.add_argument('--seed',type=int,choices=(1,2,3),required=True);a=p.parse_args();audit(a.round,a.seed)
