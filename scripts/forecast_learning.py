"""Independent Monte Carlo return fitting, on-policy PPO, and selection on fresh public training shops."""
from collections import defaultdict

from _bootstrap import ROOT
import numpy as np
import torch
from torch.nn import functional as F

from agent.dispatch_actor_critic import behavior
from agent.forecast_actor import forecast_batch
from forecast_episodes import PublicFrames,greedy
from intervention_learning import training_shop
from environment.public import SchedulingEnv
from result.storage import object_hash


def group_views(views):
    groups=defaultdict(list)
    for view in views:groups[int(view.group)].append(view)
    return dict(groups)


def sample_groups(groups,n,rng):
    keys=list(groups)
    return [groups[int(k)][int(rng.integers(len(groups[int(k)])))] for k in rng.choice(keys,size=n)]


def posterior_update(model,opt,groups,rng,spec,batch):
    if batch>=spec['posterior_batches']:return 0.,0
    steps=spec['posterior_steps']
    for handle in opt.param_groups:
        handle['lr']=.001 if (batch+1)/spec['posterior_batches']<=.68 else .0004
    losses=[]
    for _ in range(steps):
        batch_views=sample_groups(groups,spec['posterior_batchsize'],rng)
        x,m=forecast_batch([v.frame for v in batch_views])
        query=torch.zeros_like(m)
        h=torch.zeros(m.shape);c=torch.zeros_like(h)
        for i,v in enumerate(batch_views):
            ids=np.asarray(v.positions,dtype=int)
            query[i,ids]=True
            h[i,ids]=torch.as_tensor(v.hindsight.mean(axis=1),dtype=torch.float32)
            c[i,ids]=torch.as_tensor(v.causal.mean(axis=1),dtype=torch.float32)
        query &= x[:,:,51]<.5
        if not query.any():continue
        pred_h,pred_gap,pred_c,_=model.attainable(x,m)
        def error(predicted,actual):return F.smooth_l1_loss(predicted[query],actual[query],beta=.25)
        loss=error(pred_h,h)+error(pred_gap,h-c)+.5*error(pred_h-pred_gap,c)+error(pred_c,c)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],1.)
        opt.step();losses.append(float(loss.detach()))
    return float(np.mean(losses)),len(losses)


def ppo_update(model,opt,data,paired,spec,temp,eps,rng,frac):
    frames,actions,old,adv,returns=data;records=[]
    lr=spec['learning_rate']*(1-frac*(1-spec['final_lr_fraction']))
    for group in opt.param_groups:group['lr']=lr
    informative=[r for r in paired if r is not None and r[3]!=0]
    if informative:
        px,pm=forecast_batch([r[0] for r in informative]);ii=torch.arange(len(informative))
        aa=[r[1] for r in informative];bb=[r[2] for r in informative]
        target=torch.sigmoid(1.4*torch.as_tensor([float(r[3]) for r in informative]))
    for _ in range(spec['optimizer_passes']):
        order=rng.permutation(len(frames))
        for start in range(0,len(order),spec['minibatch']):
            ids=order[start:start+spec['minibatch']];x,m=forecast_batch([frames[k] for k in ids])
            logits,val,_,prior=model.components(x,m)
            p,logp=behavior(logits,m,temp,eps)
            observed=logp[torch.arange(len(ids)),actions[ids]];logratio=observed-old[ids]
            ratio=logratio.exp();clipped=ratio.clamp(1-spec['clip'],1+spec['clip'])
            actor=-torch.minimum(ratio*adv[ids],clipped*adv[ids]).mean()
            critic=F.smooth_l1_loss(val,returns[ids]);entropy=-(p*logp).sum(1).mean()
            anchor=-(prior.detach().softmax(1)*logp).sum(1).mean()
            contrast=logits.new_zeros(())
            if informative:
                l,_=model(px,pm)
                contrast=F.binary_cross_entropy_with_logits(l[ii,aa]-l[ii,bb],target)
            loss=(actor+spec['value_weight']*critic-spec['entropy']*entropy+
                  spec['prior_kl']*anchor+spec['paired_weight']*contrast)
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],1.)
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite PPO gradient')
            opt.step();records.append([float(a.detach()) for a in (actor,critic,entropy,norm,((ratio-1)-logratio).mean(),contrast)])
    return dict(zip(('actor_loss','critic_loss','entropy','gradient_norm','approx_kl','paired_loss'),
                    np.mean(records,axis=0)),lr=lr,optimizer_steps=len(records))


def positive_contrasts(pairs):
    return [(f,a,b,float(d)) if d>0 else (f,b,a,float(-d)) for f,a,b,d in pairs if d!=0]


class TrainingPortfolio:
    def __init__(self,seed,spec,cfg):
        self.spec=spec;self.cfg=cfg
        self.cases=[training_shop(np.random.default_rng(np.random.SeedSequence([7833403,seed,i])),i)
                    for i in range(spec['portfolio_worlds'])]
        self.pools=[PublicFrames(spec) for _ in self.cases];self.reference=[]

    def initial_reference(self):
        steps=0
        for inst,pool in zip(self.cases,self.pools,strict=True):
            env=SchedulingEnv(inst,self.cfg)
            while not env.done:
                raw=env.candidate_actions()
                idx=0 if len(raw)==1 else int(pool(env.public_state())[:,28].argmax())
                env.step(raw[idx])
            if env.truncated or np.any(env.order_outcome<0):raise ValueError('Partial training portfolio')
            self.reference.append(env.eta);steps+=env.step_count
        return steps

    def returns(self,model,indices):
        results={};steps=0
        for i in indices:
            row,_,_=greedy(model,self.cases[i],self.cfg,self.pools[i],'training_portfolio',record=False)
            results[i]=row['eta'];steps+=row['steps']
        return results,steps

    def utility(self,values):
        delta=(np.asarray(values)-self.reference).reshape(-1,18).mean(0)
        return float(.85*delta.mean()+.15*delta.reshape(3,6).mean(1).min())

    def compare(self,inc,candidate,current,score,batch,k,rng):
        audit=dict(screen=[],candidate_model=None,candidate_utility=None,fresh=[])
        if current and score<current['anchor']:
            return False,current,0,0,'fixed_decrease',audit
        if batch<self.spec['posterior_batches']-1:
            if current and score==current['anchor']:return False,current,0,0,'warm_tie',audit
            return True,dict(anchor=score,model=None,utility=None),0,0,'warm_candidate',audit
        old=current if current is not None and current['model'] is not None else None
        size=len(self.cases);screen=[(3*batch+k+5*j)%size for j in range(6)]
        scores,steps=self.returns(candidate,screen);episodes=len(screen)
        audit['screen']=[dict(index=i,eta=scores[i]) for i in screen]
        if old and score==old['anchor'] and all(scores[i]<=old['model'][i] for i in screen) and any(scores[i]<old['model'][i] for i in screen):
            return False,current,steps,episodes,'model_screen',audit
        remaining=[i for i in range(size) if i not in scores]
        other,more=self.returns(candidate,remaining);scores.update(other);steps+=more;episodes+=len(remaining)
        values=[scores[i] for i in range(size)];u=self.utility(values);record=dict(anchor=score,model=values,utility=u)
        audit.update(candidate_model=values,candidate_utility=u)
        if old is None:return True,record,steps,episodes,'fixed_representation',audit
        gain=score-old['anchor']
        allowance=self.spec['fixed_gain_allowance']
        if u<=old['utility']-allowance*min(2,gain)+1e-10:
            return False,current,steps,episodes,'model_decrease',audit
        improvements=[]
        for j in range(2):
            inst=training_shop(rng,5013+batch*3+k+7*j);pool=PublicFrames(self.spec)
            left,_,_=greedy(inc,inst,self.cfg,pool,'fresh',record=False)
            right,_,_=greedy(candidate,inst,self.cfg,pool,'fresh',record=False)
            steps+=left['steps']+right['steps'];episodes+=2
            improvements.append(right['eta']-left['eta'])
            audit['fresh'].append(dict(orders=inst.order_count,returned=[left['completed'],right['completed']],
                gain=improvements[-1],catalog=object_hash(inst.proc_times),arrivals=object_hash(inst.arrival_times),
                deadlines=object_hash(inst.due_dates)))
        if np.mean(improvements)<(-allowance if gain else 0)-1e-10:
            return False,current,steps,episodes,'fresh_decrease',audit
        return True,record,steps,episodes,'fixed_gain' if gain else 'training_portfolio_gain',audit
