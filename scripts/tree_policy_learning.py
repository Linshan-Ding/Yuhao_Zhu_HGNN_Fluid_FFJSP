"""Neural policy iteration using whole-shop outcomes and a portfolio of independent training shops."""
from collections import OrderedDict
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_solve
import torch
from torch.nn import functional as F

from agent.dispatch_actor_critic import behavior
from agent.tree_dispatch import ALTERNATIVE,ADVISER,encode_tree,pack_tree
from attribute_drl_dispatch import terminal_count
from build_tree_corpus import population_shop
from environment.public import SchedulingEnv
from forecast_projection import threadpool_limits
from result.storage import digest,object_hash,state_hash
from train_drl_epochs import ROOT,read


class PublicMenus:
    """Only one shop owns each cache. The policy sees the arrived-order projection."""
    def __init__(self,spec,capacity=16000):
        self.spec=spec;self.frames=OrderedDict();self.capacity=capacity;self.native_work=0

    def get(self,s):
        key=(s.now,s.raw_actions,s.original_ids.tobytes(),s.status.tobytes(),s.stage.tobytes(),s.machine_free.tobytes(),
             s.machine_busy.tobytes(),s.machine_busy_time.tobytes(),s.outcomes.tobytes())
        if key not in self.frames:
            f,w=encode_tree(s,self.spec);self.frames[key]=f;self.native_work+=w
            if len(self.frames)>self.capacity:self.frames.popitem(last=False)
        return key,self.frames[key]


class BackupData:
    def __init__(self,path=None):
        p=Path(path) if path else ROOT/'configs/drl_rounds/assets/r12_tree_returns.npz'
        self.meta=read(p.with_suffix('.json'))
        if self.meta['sha256']!=digest(p):raise ValueError('The generated terminal-gain corpus changed')
        with np.load(p,allow_pickle=False) as d:
            self.x=[torch.from_numpy(d[k]) for k in ('a','b','context','backup')]
            self.y=torch.from_numpy(d['y']);self.ids=d['shop'];self.sizes=d['sizes']
        self.by_shop=[np.flatnonzero(self.ids==i) for i in range(144)]
        self.active=[i for i,v in enumerate(self.by_shop) if len(v)]

    def fit(self,model,seed,spec):
        history=[]
        for j,head in enumerate(model.backup):
            rng=np.random.default_rng(np.random.SeedSequence([5911409,j,seed]));shops=rng.choice(self.active,len(self.active))
            opt=torch.optim.AdamW(head.parameters(),lr=.00045,weight_decay=.015);head.train()
            for _ in range(spec['backup_fit_steps']):
                ix=np.asarray([rng.choice(self.by_shop[s]) for s in rng.choice(shops,64)])
                estimate,positive=head(*[x[ix] for x in self.x]);y=self.y[ix]
                loss=F.smooth_l1_loss(estimate,y,beta=.65)+.35*F.mse_loss(estimate,y)
                loss+=.12*F.binary_cross_entropy_with_logits(positive,(y>0).float())+.08*estimate.square().mean()
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step()
            head.eval();head.requires_grad_(False);history.append(float(loss.detach()))
        with torch.no_grad():q=torch.stack([h(*self.x)[0] for h in model.backup]).mean(0).numpy()
        y=self.y.numpy();supported=self.x[3][:,0].numpy()>0;fixed=(self.x[3][:,2].numpy()>=.25)&supported
        def case_average(weights):
            return np.asarray([weights[self.ids==i].sum()/self.sizes[i] for i in range(144,180)])
        ref=case_average(y*fixed);scores=[]
        for t in (-.18,-.08,0,.04,.08,.14,.22,.35,.6,1.):
            result=case_average(y*supported*(q>t));delta=result-ref
            scores.append((result.mean()-.5*delta.std(ddof=1)/6,-abs(t-.14),t))
        threshold=max(scores)[-1];model.gain_threshold.fill_(threshold)
        return dict(optimizer_steps=len(history)*spec['backup_fit_steps'],threshold=threshold,loss=history,
                    fit_rows=int((self.ids<144).sum()),tune_rows=int((self.ids>=144).sum()),sha256=self.meta['sha256'])


@torch.no_grad()
def closest_witness(model,bank):
    best=max(w['reward'] for w in bank.values())
    candidates=[w for w in bank.values() if w['reward']==best]
    frames=[f for w in candidates for f,_ in w['path']]
    wanted=[a for w in candidates for _,a in w['path']];changes=[];margins=[]
    for start in range(0,len(frames),96):
        part=frames[start:start+96];scores,_=model(*pack_tree(part));r=torch.arange(len(part))
        actions=torch.tensor(wanted[start:start+len(part)]);opt=scores.max(1)
        changes.extend((opt.indices!=actions).tolist());margins.extend((opt.values-scores[r,actions]).tolist())
    ranked=[];start=0
    for w in candidates:
        end=start+len(w['path']);ranked.append((sum(changes[start:end]),sum(margins[start:end]),w['trace'],w));start=end
    changed,margin,_,w=min(ranked,key=lambda item:item[:3])
    return w,changed,margin


class WholeShopPortfolio:
    def __init__(self,spec,seed,cfg):
        self.cfg=cfg
        self.shops=[population_shop(70811903+9353*seed,i) for i in range(spec['portfolio_worlds'])]
        self.menus=[PublicMenus(spec,950) for _ in self.shops]
        self.retained=None;self.retained_sha=None;self.actual_steps=0;self.reused=0

    @torch.no_grad()
    def play(self,model,i,challenge=None):
        env=SchedulingEnv(self.shops[i],self.cfg);actions=[];frames=[];picked=[];positions=[]
        while not env.done:
            raw=env.candidate_actions();a=0
            if len(raw)>1:
                _,f=self.menus[i].get(env.public_state());s,_=model(*pack_tree([f]));a=int(s[0].argmax())
                if challenge is not None and env.step_count==challenge[0]:a=challenge[1]
                frames.append(f);picked.append(a);positions.append(env.step_count)
            actions.append(raw[a]);env.step(raw[a])
        good=terminal_count(env);self.actual_steps+=env.step_count
        return dict(frames=frames,choices=picked,positions=positions,actions=actions,completed=good,orders=env.inst.order_count,
                    eta=good/env.inst.order_count,trace=object_hash(actions),steps=env.step_count)

    def retain(self,model,items):
        self.retained=items;self.retained_sha=state_hash(model.state_dict())

    @torch.no_grad()
    def evaluate(self,model):
        if self.retained is None:return [self.play(model,i) for i in range(len(self.shops))]
        if state_hash(model.state_dict())==self.retained_sha:
            self.reused+=len(self.retained);return self.retained
        result=[]
        for i,item in enumerate(self.retained):
            # Use the same single-menu tensor shapes as deployment. A padded
            # mixed batch can round a near tie differently on different kernels.
            if all(int(model(*pack_tree([frame]))[0][0].argmax())==old
                   for frame,old in zip(item['frames'],item['choices'],strict=True)):
                result.append(item);self.reused+=1
            else:result.append(self.play(model,i))
        return result

    def challenge(self,model,i,rng):
        initial=self.retained[i];options=[]
        for j,(f,a) in enumerate(zip(initial['frames'],initial['choices'],strict=True)):
            b=int(f[:,ALTERNATIVE].argmax());base=int(f[:,ADVISER].argmax())
            if b==a:b=base
            if b!=a:options.append((j,a,b))
        if not options:return None,None
        j,a,b=options[int(rng.integers(len(options)))];pos=initial['positions'][j];obs=self.play(model,i,(pos,b))
        if initial['actions'][:pos]!=obs['actions'][:pos] or initial['actions'][pos]==obs['actions'][pos]:
            raise ValueError('A generated intervention must change exactly the prescribed action after the identical prefix')
        record=dict(shop=i,step=pos,source=a,alternative=b,reference=initial['completed'],returned=obs['completed'],
                    gain=obs['completed']-initial['completed'],orders=obs['orders'],prefix_sha=object_hash(initial['actions'][:pos]),
                    reference_trace=initial['trace'],changed_trace=obs['trace'])
        return (initial['frames'][j],a,b,record['gain']),record

    @staticmethod
    def summarize(items):
        return [dict(completed=x['completed'],orders=x['orders'],eta=x['eta'],trace=x['trace'],steps=x['steps']) for x in items]


def portfolio_utility(items,baseline):
    d=np.asarray([r['eta'] for r in items])-baseline
    cell=d.reshape(-1,18).mean(0)
    return float(.85*d.mean()+.15*cell.reshape(3,6).mean(1).min())


@torch.no_grad()
def project(model,path,geometry,spec):
    scores,_,phi,_=model.components(*pack_tree([f for f,_ in path]));score=scores.numpy();basis=phi.numpy();ds=[];targets=[]
    for i,(f,a) in enumerate(path):
        for b in range(len(f)):
            if a==b:continue
            direction=basis[i,a]-basis[i,b]
            if direction@direction>1e-12:ds.append(direction);targets.append(spec['trajectory_margin']-(score[i,a]-score[i,b]))
    if not ds:return dict(constraints=0,objective=0.,max_violation=0.)
    d=np.asarray(ds,dtype=float);y=np.asarray(targets,dtype=float)
    with threadpool_limits(limits=1):
        inv=cho_solve(geometry.chol,d.T,check_finite=False);gram=d@inv
        def dual(v):
            g=gram@v;return .5*v@g-v@y,g-y
        sol=minimize(dual,np.zeros(len(y)),jac=True,method='L-BFGS-B',bounds=[(0,500.)]*len(y),
                     options=dict(maxiter=450,ftol=1e-13,gtol=1e-7,maxls=40))
        delta=inv@sol.x
    if not np.isfinite(delta).all():raise FloatingPointError('Invalid return-witness projection')
    model.projection.weight.add_(torch.from_numpy(delta.astype(np.float32))[None,:])
    return dict(constraints=len(y),objective=float(sol.x@gram@sol.x),max_violation=float(np.maximum(y-d@delta,0).max()))


def improve(model,opt,batch,witnesses,peer,spec,rng,temperature,epsilon):
    frames,actions,old,advantages,targets=batch;history=[]
    for _ in range(spec['ppo_passes']):
        ix=rng.permutation(len(frames))
        for begin in range(0,len(ix),spec['minibatch']):
            ids=ix[begin:begin+spec['minibatch']];x,m=pack_tree([frames[i] for i in ids]);logits,v=model(x,m)
            prob,lp=behavior(logits,m,temperature,epsilon);rows=torch.arange(len(ids));now=lp[rows,actions[ids]];ratio=(now-old[ids]).exp()
            actor=-torch.minimum(ratio*advantages[ids],ratio.clamp(.82,1.18)*advantages[ids]).mean()
            critic=F.smooth_l1_loss(v,targets[ids]);entropy=-(prob*lp).sum(1).mean()
            samples=[witnesses[j] for j in rng.choice(len(witnesses),min(36,len(witnesses)),replace=False)]
            z,zm=pack_tree([f for f,_ in samples]);scores,_=model(z,zm)
            imitation=F.cross_entropy(scores,torch.tensor([a for _,a in samples]))
            causal=logits.new_zeros(())
            if peer and peer[3]:
                f,a,b,d=peer;s,_=model(*pack_tree([f]));causal=F.softplus(-float(np.sign(d))*(s[0,b]-s[0,a]))
            loss=actor+.18*critic-.014*entropy+.20*imitation+.20*causal
            opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite policy gradient')
            opt.step();history.append([v.detach().item() for v in (actor,critic,entropy,norm,((ratio-1)-(now-old[ids])).mean(),imitation,causal)])
    return dict(zip(('actor_loss','critic_loss','entropy','gradient_norm','approx_kl','tree_loss','cross_shop_loss'),np.mean(history,axis=0)),optimizer_steps=len(history))
