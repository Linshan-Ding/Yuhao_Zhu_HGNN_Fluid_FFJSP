"""Fit a search-conditioned actor–critic and calibrate its action heads on bootstrapped full episodes."""
import argparse
from collections import OrderedDict
from pathlib import Path
import time

from _bootstrap import ROOT
import numpy as np
import torch
from torch.nn import functional as F

from agent.dispatch_actor_critic import action_batch
from agent.search_value import SearchValueActorCritic, search_features
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from fit_frontier_epochs import FrontierFrames, augment_queries
from fit_recourse_epochs import paired_targets, update
from result.provenance import source_hash
from result.storage import atomic_json, atomic_torch_save, digest, object_hash, run_lock, write_csv
from train_drl_epochs import ANCHOR, CASE, PROTOCOL, learning_batch, light, read, rollout, round_path


class SearchFrames(FrontierFrames):
    def __init__(self,spec):
        self.encode=lambda state:search_features(state,spec)
        self.cache,self.states=OrderedDict(),{}


def freeze(number):
    root=round_path(number); cfg=ROOT/f'configs/drl_rounds/r{number:02}.json'; spec=read(cfg)
    if number!=spec['round'] or spec['epochs']!=config()['instance_study']['epochs']:
        raise ValueError('Incorrect training budget')
    if not (ROOT/'agent/belief_beam.py').is_file():
        raise ValueError('Missing public beam search')
    sources={Path(__file__),PROTOCOL,cfg}
    for pattern in ('agent/recourse*','agent/event_frontier*','agent/belief_beam*','agent/search_value.py','agent/predictive_demand.py',
                    'agent/frontier_actor.py','agent/dispatch_*.py','scripts/fit_*epochs.py','scripts/train_drl_epochs.py'):
        sources.update(p for p in ROOT.glob(pattern) if p.suffix in ('.py','.cpp','.h'))
    ident=dict(spec=spec,files={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(sources)},
               environment=source_hash(),training_case=digest(ANCHOR),seeds=[1,2,3])
    with run_lock(root):
        marker=root/'freeze.json'
        if marker.exists() and read(marker)!=ident:
            raise ValueError('Frozen training identity changed')
        for p in sources:
            copied=root/'source'/p.relative_to(ROOT)
            if copied.exists() and digest(copied)!=digest(p):
                raise ValueError(f'Frozen source changed: {copied}')
            if not copied.exists():
                copied.parent.mkdir(parents=True,exist_ok=True);copied.write_bytes(p.read_bytes())
        atomic_json(marker,ident)
    return ident


def bootstrap_fit(model,opt,batch,traces,pairs,spec,rng):
    frames,actions,_,_,returns=batch
    # Resample whole episodes so actions from a single stochastic trajectory keep
    # their dependence. Each head sees its own draw from this batch of episodes.
    member_episode=rng.integers(0,len(traces),(len(traces),spec['heads']))
    episode_weights=np.stack([np.bincount(member_episode[:,h],minlength=len(traces)) for h in range(spec['heads'])],1)
    weights=np.repeat(episode_weights,[len(t) for t in traces],axis=0)
    losses=[];spreads=[]
    if pairs:
        px,pm=action_batch([p[0] for p in pairs]); ii=torch.arange(len(pairs))
        aa,bb=(torch.tensor([p[k] for p in pairs]) for k in (1,2))
        delta=torch.tensor([p[3]*.25 for p in pairs],dtype=torch.float32)
    for _ in range(spec['bootstrap_passes']):
        idx=rng.choice(len(frames),min(spec['bootstrap_batch'],len(frames)),replace=False)
        x,m=action_batch([frames[i] for i in idx]); at=torch.arange(len(idx))
        _,val,_,heads=model.estimates(x,m)
        predicted=heads[at,actions[idx]]
        target=(returns[idx]-val.detach())[:,None].expand_as(predicted)
        weight=torch.as_tensor(weights[idx],dtype=torch.float32)
        loss=(F.smooth_l1_loss(predicted,target,reduction='none')*weight).sum()/weight.sum().clamp_min(1)
        if pairs:
            estimates=model.estimates(px,pm)[3]
            diff=estimates[ii,aa]-estimates[ii,bb]
            include=torch.as_tensor(rng.random(tuple(diff.shape))<.7,dtype=torch.float32)
            err=F.smooth_l1_loss(diff,delta[:,None].expand_as(diff),reduction='none')
            loss=loss+(err*include).sum()/include.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(grad):
            raise FloatingPointError('Nonfinite bootstrap value gradient')
        opt.step();losses.append(float(loss.detach()));spreads.append(float(predicted.detach().std(1,unbiased=False).mean()))
    return dict(bootstrap_loss=np.mean(losses),head_disagreement=np.mean(spreads),bootstrap_steps=len(losses))


def seal(run,identity,model,seed,epoch,steps,imagined,batches):
    rows=[];updates=[]; files=[]
    for i in range(1,batches+1):
        name=f'batches/{i:04}.json';part=read(run/name);files.append(name)
        rows.extend({k:v for k,v in r.items() if k!='actions'} for r in part['rows']);updates.append(part['update'])
    if [r['epoch'] for r in rows]!=list(range(1,identity['spec']['epochs']+1)):
        raise ValueError('Missing complete training episodes')
    write_csv(run/'epochs.csv',rows);write_csv(run/'updates.csv',updates)
    atomic_torch_save(light(model,seed,epoch,identity),run/'checkpoint_final.pt')
    files.extend(('checkpoint_final.pt','checkpoint_initial.pt','epochs.csv','updates.csv'))
    atomic_json(run/'complete.json',dict(identity=object_hash(identity),seed=seed,epoch=epoch,steps=steps,
                imagined_steps=imagined,optimizer_steps=sum(r['optimizer_steps'] for r in updates),
                seconds=updates[-1]['seconds'],files={p:digest(run/p) for p in files}))


def train(number,seed):
    root=round_path(number);identity=read(root/'freeze.json');spec=identity['spec'];run=root/f'seed{seed}'
    if (any(digest(ROOT/n)!=h for n,h in identity['files'].items()) or digest(ANCHOR)!=identity['training_case']
            or seed not in identity['seeds'] or source_hash()!=identity['environment']):
        raise ValueError('Frozen training inputs changed')
    with run_lock(run):
        if (run/'complete.json').is_file():
            record=read(run/'complete.json')
            if record['identity']!=object_hash(identity) or any(digest(run/n)!=h for n,h in record['files'].items()):
                raise ValueError('Completed training evidence changed')
            return
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
        rng=np.random.default_rng(np.random.SeedSequence([seed,20261127]))
        branch=np.random.default_rng(np.random.SeedSequence([seed,20261127,number]))
        model=SearchValueActorCritic(spec);opt=torch.optim.Adam(model.parameters(),lr=spec['learning_rate'])
        frames=SearchFrames(spec);inst=load_instance_csv(ANCHOR,tier='train',instance_id=CASE);cfg=environment_config(config())
        epoch=batch_id=steps=imagined=0;elapsed=0.;elite=None;memory=[]
        last=run/'checkpoint_last.pt'
        if last.exists():
            cp=torch.load(last,map_location='cpu',weights_only=False)
            if cp['identity']!=object_hash(identity) or cp['seed']!=seed:
                raise ValueError('Invalid recovery checkpoint')
            model.load_state_dict(cp['model']);opt.load_state_dict(cp['optimizer'])
            rng.bit_generator.state=cp['rng'];branch.bit_generator.state=cp['branch_rng'];torch.set_rng_state(cp['torch_rng'])
            epoch,batch_id,steps,imagined,elapsed,elite,memory=(cp[k] for k in ('epoch','batch_no','steps','imagined','seconds','elite','memory'))
        else:
            atomic_torch_save(light(model,seed,0,identity),run/'checkpoint_initial.pt')
        begin=time.monotonic()
        while epoch<spec['epochs']:
            n=min(spec['episodes_per_batch'],spec['epochs']-epoch);frac=epoch/(spec['epochs']-n)
            temp=(1-frac)*spec['temperature_start']+frac*spec['temperature_end']
            eps=(1-frac)*spec['epsilon_start']+frac*spec['epsilon_end']
            traces,rows=rollout(model,frames,inst,cfg,n,temp,eps,rng)
            for i,(tr,r) in enumerate(zip(traces,rows)):
                r.update(epoch=epoch+i+1,decisions=len(tr))
                if tr and (elite is None or r['completed']>elite['completed']):
                    elite=dict(completed=r['completed'],frames=[a[0] for a in tr],actions=[a[1] for a in tr],found_epoch=r['epoch'])
            added,walk=augment_queries(frames,model,branch,spec)
            pairs,cost=paired_targets(model,frames,branch,spec)
            replay=[memory[int(i)] for i in branch.choice(len(memory),min(len(memory),spec['query_replay']),replace=False)]
            memory=(memory+pairs)[-256:]
            minibatch=learning_batch(traces,[r['completed'] for r in rows],spec)
            diag=update(model,opt,minibatch,elite,pairs+replay,spec,rng,temp,eps,frac)
            boot=bootstrap_fit(model,opt,minibatch,traces,pairs+replay,spec,branch)
            diag.update(boot);diag['optimizer_steps']+=boot['bootstrap_steps']
            epoch+=n;batch_id+=1;steps+=sum(r['steps'] for r in rows);imagined+=walk+cost
            sec=elapsed+time.monotonic()-begin
            diag.update(epoch=epoch,batch=batch_id,steps=steps,imagined_steps=imagined,branch_steps=walk+cost,walk_steps=walk,
                        imagined_queries=added,queries=len(pairs),replayed_pairs=len(replay),
                        nonzero_pairs=sum(abs(p[3])>1e-6 for p in pairs),temperature=temp,epsilon=eps,
                        elite_completed=elite['completed'],elite_found=elite['found_epoch'],episode_eta=np.mean([r['eta'] for r in rows]),seconds=sec)
            atomic_json(run/'batches'/f'{batch_id:04}.json',dict(rows=rows,update=diag))
            cp=light(model,seed,epoch,identity);cp.update(optimizer=opt.state_dict(),rng=rng.bit_generator.state,
                      branch_rng=branch.bit_generator.state,torch_rng=torch.get_rng_state(),batch_no=batch_id,
                      steps=steps,imagined=imagined,seconds=sec,elite=elite,memory=memory)
            atomic_torch_save(cp,last)
            atomic_json(run/'progress.json',dict(epoch=epoch,batch=batch_id,steps=steps,imagined=imagined,
                        elite=elite['completed'],episode_eta=diag['episode_eta'],seconds=sec))
            if batch_id%10==0 or epoch==spec['epochs']:
                print(f'round={number} seed={seed} epoch={epoch} eta={diag["episode_eta"]:.3f} best={elite["completed"]}',flush=True)
        seal(run,identity,model,seed,epoch,steps,imagined,batch_id)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('train','freeze'))
    p.add_argument('--round',type=int,required=True);p.add_argument('--seed',type=int,choices=(1,2,3))
    a=p.parse_args()
    if a.action=='freeze':print('Round identity:',object_hash(freeze(a.round)))
    elif a.seed is None:p.error('training requires a seed')
    else:train(a.round,a.seed)
