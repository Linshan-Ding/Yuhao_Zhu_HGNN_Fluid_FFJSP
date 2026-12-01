"""Collect complete shop episodes, including paired interventions that execute the entire common prefix."""
from collections import OrderedDict

from _bootstrap import ROOT
import numpy as np
import torch

from agent.dispatch_actor_critic import behavior
from agent.forecast_actor import forecast_batch
from environment.public import SchedulingEnv
from train_drl_epochs import advance


class PublicFrames:
    def __init__(self,spec):
        self.spec=spec;self.cache=OrderedDict()

    def __call__(self,state):
        from agent.forecast_value import forecast_frame
        key=(state.now,state.raw_actions,state.original_ids.tobytes(),state.status.tobytes(),state.stage.tobytes(),
             state.machine_free.tobytes(),state.machine_busy.tobytes(),state.machine_busy_time.tobytes(),state.outcomes.tobytes())
        if key not in self.cache:
            f=forecast_frame(state,self.spec)
            if f.shape!=(len(state.raw_actions),52) or not np.isfinite(f).all() or np.count_nonzero(f[:,51]>.5)!=1:
                raise ValueError('Invalid public afterstate features')
            self.cache[key]=f
            if len(self.cache)>16000:self.cache.popitem(last=False)
        return self.cache[key]


def finished(env,actions,decisions,sampled,role):
    if (not env.done or env.truncated or np.any(env.order_outcome<0) or env.n_completed!=sum(env.order_outcome)
            or len(actions)!=env.step_count):
        raise ValueError('Unresolved order or missing action in a completed training episode')
    return dict(role=role,completed=env.n_completed,orders=env.inst.order_count,eta=env.eta,steps=env.step_count,
                waits=env.stats.noop_used,actions=actions,decisions=decisions,sampled_decisions=sampled,replayed_steps=0)


@torch.no_grad()
def exploratory(model,inst,cfg,pool,count,temp,eps,rng,prefixes=()):
    envs=[SchedulingEnv(inst,cfg) for _ in range(count)];traces=[[] for _ in envs]
    played=[[] for _ in envs];examples=[[] for _ in envs]
    while True:
        live=[];features=[]
        for i,env in enumerate(envs):
            while not env.done:
                raw=env.candidate_actions();step=env.step_count
                prefix=prefixes[i] if i<len(prefixes) else ()
                if step<len(prefix):
                    a=tuple(prefix[step])
                    if a not in raw:raise ValueError('A previously executed prefix must remain legal')
                    if len(raw)>1:examples[i].append((pool(env.public_state()),raw.index(a)))
                    advance(env,a,[],played[i])
                elif len(raw)==1:advance(env,raw[0],traces[i],played[i])
                else:
                    features.append(pool(env.public_state()));live.append(i);break
        if not live:break
        x,m=forecast_batch(features);logits,val=model(x,m);prob,lp=behavior(logits,m,temp,eps)
        sampled=(rng.random((len(live),1))>np.cumsum(prob.numpy(),axis=1)).sum(axis=1)
        for pos,i in enumerate(live):
            f=features[pos];choice=min(int(sampled[pos]),len(f)-1)
            traces[i].append([f,choice,float(lp[pos,choice]),float(val[pos]),0.]);examples[i].append((f,choice))
            env=envs[i];advance(env,env.candidate_actions()[choice],traces[i],played[i])
    rows=[finished(env,played[i],len(examples[i]),len(traces[i]),'exploratory_ppo') for i,env in enumerate(envs)]
    for row,prefix in zip(rows,prefixes):row['replayed_steps']=len(prefix)
    return traces,rows,examples


@torch.no_grad()
def greedy(model,inst,cfg,pool,role,*,intervene=None,record=True):
    env=SchedulingEnv(inst,cfg);played=[];examples=[];alternatives=[]
    while not env.done:
        raw=env.candidate_actions();i=0
        if len(raw)>1:
            f=pool(env.public_state());x,m=forecast_batch([f]);l=model(x,m)[0][0].numpy()
            i=int(np.argmax(l))
            if intervene is not None and env.step_count==intervene[0]:
                st,old,other,expected=intervene
                if old!=i or not np.array_equal(expected,f):
                    raise ValueError('The paired training roots are not identical')
                i=other
            if record:
                examples.append((f,i))
                alternatives.append((env.step_count,i,l.copy(),f))
        raw_action=raw[i];played.append(raw_action);env.step(raw_action)
    return finished(env,played,len(examples),0,role),examples,alternatives


def paired(model,inst,cfg,pool,rng):
    left,lex,choices=greedy(model,inst,cfg,pool,'paired_reference')
    if not choices:
        right,rex,_=greedy(model,inst,cfg,pool,'paired_alternative')
        return [left,right],[lex,rex],None
    options=[];weights=[]
    for step,action,score,frame in choices:
        other=np.argsort(-score,kind='stable');other=other[other!=action][:3]
        for alt in other:
            if np.max(np.abs(frame[alt]-frame[action]))<1e-6:continue
            # Sample within the strong feasible candidates, with nonzero probability for all three.
            margin=max(0.,float(score[action]-score[alt]))
            options.append((step,action,int(alt),frame))
            weights.append(.08+1/(1+margin)**1.5)
    if not options:
        right,rex,_=greedy(model,inst,cfg,pool,'paired_alternative')
        return [left,right],[lex,rex],None
    w=np.asarray(weights);chosen=options[int(rng.choice(len(w),p=w/w.sum()))]
    right,rex,_=greedy(model,inst,cfg,pool,'paired_alternative',intervene=chosen)
    step,old,alt,frame=chosen
    if left['actions'][:step]!=right['actions'][:step] or left['actions'][step]==right['actions'][step]:
        raise ValueError('Invalid common prefix for the complete training pair')
    delta=int(right['completed']-left['completed'])
    left['paired_step']=right['paired_step']=step;left['paired_delta']=right['paired_delta']=delta
    return [left,right],[lex,rex],(frame,alt,old,delta)


def keep_elite(bank,row,example,rng,limit):
    best=bank[0]['completed'] if bank else -1
    if row['completed']<best:return
    if row['completed']>best:bank.clear()
    if any(entry['raw']==row['actions'] for entry in bank):return
    item=dict(completed=row['completed'],raw=row['actions'],example=example,epoch=row['epoch'])
    if len(bank)<limit:bank.append(item)
    else:bank[int(rng.integers(len(bank)))]=item
