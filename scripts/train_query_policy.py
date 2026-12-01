"""Train a paired-return scheduling actor with real single-dispatch interventions and recoverable full epochs."""
import argparse
from collections import OrderedDict
from copy import deepcopy
import os
from pathlib import Path
import time

from _bootstrap import ROOT
import numpy as np
import torch

from agent.dispatch_actor_critic import behavior
from agent.query_dispatch import QueryActorCritic,encode_menu,pack
from configs.experiment import config,environment_config
from data.generator import load_instance_csv
from environment.public import SchedulingEnv
from fit_search_epochs import seal
from query_learning import CounterfactualCorpus,Protection,ppo_step
from result.provenance import source_hash
from result.storage import atomic_json,atomic_torch_save,digest,object_hash,run_lock,state_hash
from train_drl_epochs import ANCHOR,CASE,PROTOCOL,advance,learning_batch,light,read,round_path


class FixedMenus:
    def __init__(self,spec):self.spec=spec;self.frames=OrderedDict();self.native_work=0

    def get(self,state):
        # This cache lives in one immutable shop. The outcome labels and actual future never enter encode_menu.
        key=(state.now,state.raw_actions,state.original_ids.tobytes(),state.status.tobytes(),state.stage.tobytes(),
             state.machine_free.tobytes(),state.machine_busy.tobytes(),state.machine_busy_time.tobytes(),state.outcomes.tobytes())
        if key not in self.frames:
            f,work=encode_menu(state,self.spec);self.frames[key]=f;self.native_work+=work
            if len(self.frames)>20000:self.frames.popitem(last=False)
        return key,self.frames[key]


@torch.no_grad()
def play(model,shop,cfg,pool,rng,cache,role,temperature=1.,epsilon=0.,intervention=None):
    env=SchedulingEnv(shop,cfg);actions=[];path=[];options=[];tr=[];altered=None;deviations=0
    stochastic=role=='exploration'
    while not env.done:
        raw=env.candidate_actions();act=raw[0]
        if len(raw)>1:
            k,f=pool.get(env.public_state())
            if k not in cache:
                logits,value=model(*pack([f]));cache[k]=(logits[0].numpy().copy(),float(value[0]))
            scores,value=cache[k];best=int(scores.argmax());choice=best
            if stochastic:
                z=(scores-scores.max())/temperature;q=np.exp(z);p=(1-epsilon)*q/q.sum()+epsilon/len(q)
                choice=min(len(q)-1,int(np.searchsorted(p.cumsum(),rng.random(),side='right')))
                tr.append([f,choice,float(np.log(p[choice])),value,0.])
            elif intervention is not None and env.step_count==intervention[0]:
                _,choice,expected=intervention
                if best!=expected or choice==best:raise ValueError('Counterfactual does not match its reference prefix')
                altered=(f,best,choice)
            path.append((f,choice));options.extend((env.step_count,i,best,float(scores[best]-scores[i])) for i in range(len(raw)) if i!=best)
            deviations+=int(choice!=best);act=raw[choice]
        advance(env,act,tr,actions)
    if env.truncated or np.any(env.order_outcome<0) or env.n_completed!=int(env.order_outcome.sum()) or env.step_count!=len(actions):
        raise ValueError('The scheduling epoch did not resolve every order')
    if intervention is not None and altered is None:raise ValueError('An assigned intervention did not execute')
    row=dict(role=role,completed=env.n_completed,orders=shop.order_count,eta=env.eta,steps=env.step_count,
             waits=env.stats.noop_used,actions=actions,sampled_decisions=len(tr),deviations=deviations)
    return row,path,options,tr,altered


def choose_probes(options,done,rng,count):
    remaining=[v for v in options if (v[0],v[1]) not in done]
    if len(remaining)<count:
        done.clear();remaining=options.copy()
    if not remaining:raise ValueError('The training case needs a contested dispatch')
    # Search small-margin rivals first while giving each existing intervention a positive sampling probability.
    keys=[.6*np.log1p(v[3])+rng.gumbel(0,.52) for v in remaining]
    return [remaining[i][:3] for i in np.argsort(keys)[:count]]


def remember(bank,row,path,reference=None):
    key=object_hash(row['actions']);dist=row['deviations']
    if reference is not None and row['completed']<=reference:return
    if key not in bank:bank[key]=dict(reward=row['completed'],cost=dist,path=path,trace=key,epoch=row.get('epoch'))
    ordered=sorted(bank.values(),key=lambda rec:(-rec['reward'],rec['cost'],len(rec['path']),rec['trace']))[:8]
    bank.clear();bank.update({r['trace']:r for r in ordered})


def freeze(n):
    spec=read(ROOT/f'configs/drl_rounds/r{n:02}.json');root=round_path(n)
    if spec['round']!=n or spec['epochs']!=config()['instance_study']['epochs'] or spec['epochs']!=1500:
        raise ValueError('The agreed fixed-case training budget is 1,500 complete epochs per seed')
    previous=read(round_path(10)/'freeze.json');files=previous['files'].copy()
    for name in spec['additional_sources']:files[name]=digest(ROOT/name)
    cfg=f'configs/drl_rounds/r{n:02}.json';files[cfg]=digest(ROOT/cfg)
    tag=dict(spec=spec,files=files,seeds=[1,2,3],environment=source_hash(),training_case=digest(ANCHOR))
    with run_lock(root):
        marker=root/'freeze.json'
        if marker.is_file() and read(marker)!=tag:raise ValueError('The round already has different frozen inputs')
        for name,h in files.items():
            src=ROOT/name;dest=root/'source'/name
            if digest(src)!=h or (dest.exists() and digest(dest)!=h):raise ValueError(f'Changed input {name}')
            if not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(src.read_bytes())
        atomic_json(marker,tag)
    return tag


def train(n,seed,*,qa_root=None,stop_at=None,asset=None):
    root=round_path(n) if qa_root is None else Path(qa_root);ident=read(root/'freeze.json');spec=ident['spec'];run=root/f'seed{seed}'
    if (seed not in ident['seeds'] or digest(ANCHOR)!=ident['training_case'] or ident['environment']!=source_hash()
        or (qa_root is None and any(digest(ROOT/f)!=h for f,h in ident['files'].items()))):raise ValueError('Training identities differ')
    with run_lock(run):
        if (run/'complete.json').is_file():
            cp=read(run/'complete.json')
            if cp['identity']!=object_hash(ident) or any(digest(run/f)!=h for f,h in cp['files'].items()):raise ValueError('Damaged complete training job')
            return
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
        rng=np.random.default_rng(np.random.SeedSequence([74810732,seed]));cfg=environment_config(config());fixed=load_instance_csv(ANCHOR,tier='training',instance_id=CASE)
        inc=QueryActorCritic(spec).eval();corpus=CounterfactualCorpus(asset);pool=FixedMenus(spec);last=run/'checkpoint_last.pt'
        if not last.exists():
            atomic_torch_save(light(inc,seed,0,ident),run/'checkpoint_initial.pt')
        started=time.monotonic();fit=corpus.pretrain(inc,spec);initial=deepcopy(inc);protect=Protection(initial,corpus,spec)
        epoch=batch=steps=accepted=work=0;elapsed=0.;current=None;bank={};tried={};inc_ev=protect.original_evidence
        if last.is_file():
            cp=torch.load(last,weights_only=False,map_location='cpu')
            if cp['identity']!=object_hash(ident) or cp['seed']!=seed:raise ValueError('Cannot restore a different training job')
            inc.load_state_dict(cp['model']);rng.bit_generator.state=cp['rng'];torch.set_rng_state(cp['torch_rng'])
            epoch,batch,steps,elapsed,work,bank,tried,current,inc_ev,accepted=[cp[k] for k in ('epoch','batch','steps','seconds','work','bank','tried','current','evidence','accepted')]
        else:atomic_json(run/'paired_calibration.json',dict(**fit,corpus=corpus.meta['asset_sha256'],training_case=digest(ANCHOR)))
        while epoch<spec['epochs'] and (stop_at is None or batch<stop_at):
            tick=time.monotonic();version=state_hash(inc.state_dict());seen={};rows=[];contests=[];traces=[];pairs=[];events=[]
            temperature=1.05-.53*epoch/spec['epochs'];epsilon=.075-.055*epoch/spec['epochs']
            for _ in range(4):
                row,path,_,trace,_=play(inc,fixed,cfg,pool,rng,seen,'exploration',temperature,epsilon)
                rows.append(row);traces.append(trace);remember(bank,row,path)
            ref,rootpath,options,_,_=play(inc,fixed,cfg,pool,rng,seen,'greedy_reference');rows.append(ref)
            if current is not None and current!=ref['completed']:raise ValueError('Retained policy changed on the fixed case')
            current=ref['completed'];key=object_hash(ref['actions']);done=tried.setdefault(key,set());probes=choose_probes(options,done,rng,4)
            if len(probes)!=4:raise ValueError('Four different real interventions are required')
            for step,alt,best in probes:
                row,path,_,_,pair=play(inc,fixed,cfg,pool,rng,seen,'single_intervention',intervention=(step,alt,best));rows.append(row)
                if ref['actions'][:step]!=row['actions'][:step] or ref['actions'][step]==row['actions'][step]:raise ValueError('Improper paired prefix')
                done.add((step,alt));gain=row['completed']-current;pairs.append((*pair,gain));remember(bank,row,path,current)
                contests.append(dict(step=step,source=best,alternative=alt,reference=current,observed=row['completed'],gain=gain,
                    reference_trace=key,alternative_trace=object_hash(row['actions'])))
            trained=deepcopy(inc);metrics=ppo_step(trained,learning_batch(traces,[r['completed'] for r in rows[:4]],spec),corpus,pairs,spec,rng,temperature,epsilon)
            best_witness=next(iter(bank.values()));before=current
            for idx in range(3):
                candidate=deepcopy(trained if idx in (0,2) else inc)
                projection=None
                if idx>0:projection=protect.project(candidate,best_witness['path'],spec)
                role=('ppo_proposal','paired_return_projection','ppo_return_projection')[idx]
                row,path,_,_,_=play(candidate,fixed,cfg,pool,rng,{},role);rows.append(row)
                old=current;measured=None;reason='lower fixed return';take=False
                if row['completed']>=old:
                    measured=protect.evidence(candidate);score=measured['utility']-spec['drift_charge']*measured['changed_rate'];prev=inc_ev['utility']-spec['drift_charge']*inc_ev['changed_rate']
                    take=(row['completed']>old and score>=protect.original_evidence['utility']-spec['fixed_gain_allowance']) or (row['completed']==old and score>prev+1e-7)
                    reason='paired training returns and occupancy' if take else 'insufficient paired utility'
                if take:inc.load_state_dict(candidate.state_dict());current=row['completed'];inc_ev=measured;accepted+=1
                remember(bank,row,path)
                events.append(dict(role=role,observed=row['completed'],accepted=take,reason=reason,previous=old,retained=current,
                    measured=measured,retained_evidence=inc_ev,witness=best_witness['trace'] if idx else None,projection=projection,
                    candidate_sha=state_hash(candidate.state_dict()),retained_sha=state_hash(inc.state_dict())))
            if len(rows)!=12:raise ValueError('Exactly twelve complete physical epochs per batch are required')
            for row in rows:epoch+=1;row['epoch']=epoch;steps+=row['steps']
            batch+=1;elapsed+=time.monotonic()-tick
            if batch==1:metrics['optimizer_steps']+=fit['optimizer_steps'];elapsed+=tick-started
            update=dict(**metrics,epoch=epoch,batch=batch,steps=steps,imagined_steps=0,seconds=elapsed,accepted_policies=accepted,
                        incumbent_orders=current,intervention_pairs=4,productive_pairs=sum(p[-1]>0 for p in pairs),
                        reference_start=before,starting_sha=version,transfer_utility=inc_ev['utility'],changed_training_share=inc_ev['changed_rate'],
                        native_steps=work+pool.native_work,pretraining_updates=fit['optimizer_steps'] if batch==1 else 0)
            atomic_json(run/'batches'/f'{batch:04}.json',dict(rows=rows,update=update,paired=contests,proposals=events))
            atomic_torch_save(dict(identity=object_hash(ident),seed=seed,model=inc.state_dict(),epoch=epoch,batch=batch,steps=steps,
                seconds=elapsed,bank=bank,tried=tried,current=current,evidence=inc_ev,accepted=accepted,rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),work=work+pool.native_work),last)
            atomic_json(run/'progress.json',dict(epoch=epoch,batch=batch,steps=steps,accepted=accepted,incumbent=current,
                  prospective_offline_return=inc_ev,seconds=elapsed,pid=os.getpid()))
            if batch%10==0:print(f'round={n} seed={seed} epoch={epoch} greedy={current} changed={inc_ev["changed_rate"]:.4f}',flush=True)
        if epoch==spec['epochs']:seal(run,ident,inc,seed,epoch,steps,0,batch)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('freeze','train'));p.add_argument('--round',type=int,default=11)
    p.add_argument('--seed',type=int,choices=(1,2,3),default=1);a=p.parse_args()
    freeze(a.round) if a.command=='freeze' else train(a.round,a.seed)
