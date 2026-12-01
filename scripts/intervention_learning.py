"""Matched counterfactual labels and trust-region improvement for a learned dispatch intervention."""
from collections import OrderedDict,defaultdict

from _bootstrap import ROOT
import numpy as np
import torch
from torch.nn import functional as F

from agent.dispatch_actor_critic import action_batch
from data.generator import build_instance,route_minimum
from environment.public import SchedulingEnv
from train_neural_planning import choose
from train_option_iteration import greedy


def training_shop(rng,index):
    group=index%18;lo,hi=((21,35),(44,60),(76,104))[group//6]
    inst=build_instance(rng,instance_id=f'auxiliary-{index}',tier='imagined',product_count=3,stage_count=3,
                        machines_per_stage=(2,2,2),order_count=int(rng.integers(lo,hi+1)),proc_time_range=(4,30),
                        ddt=1,mean_interarrival=1,eligibility_prob=float(rng.uniform(.74,.90)),ddt_spread=(.9,1.1),
                        target_rho=(1.,1.3,1.62)[(group//2)%3]+rng.uniform(-.12,.12),
                        due_factor=(1.53,1.99)[group%2]+rng.uniform(-.12,.12))
    inst.meta['DDT']=float(route_minimum(inst.proc_times,3,3).mean())
    return inst


class PublicFrames:
    """A cache scoped to one immutable training stream; no learned weights enter the physical queries."""
    def __init__(self,spec):
        self.spec=spec;self.cache=OrderedDict();self.states={}

    def for_model(self,model):
        return self

    def __call__(self,state):
        from agent.intervention_frame import intervention_frame
        key=(state.now,state.raw_actions,state.original_ids.tobytes(),state.status.tobytes(),state.stage.tobytes(),
             state.machine_free.tobytes(),state.machine_busy.tobytes(),state.machine_busy_time.tobytes(),state.outcomes.tobytes())
        if key not in self.cache:
            frame=intervention_frame(state,self.spec)
            if not np.isfinite(frame).all() or np.count_nonzero(frame[:,30]>1.5)!=1:
                raise ValueError('Invalid public intervention evidence')
            self.cache[key]=frame
            if len(self.cache)>24000:
                self.cache.popitem(last=False)
        self.states.setdefault(key,(state,self.cache[key]))
        return self.cache[key]


class TrainingPortfolio:
    def __init__(self,seed,spec,cfg):
        self.spec=spec;self.cfg=cfg
        self.cases=[training_shop(np.random.default_rng(np.random.SeedSequence([104357,seed,i])),i)
                    for i in range(spec['portfolio_worlds'])]
        self.pools=[PublicFrames(spec) for _ in self.cases]
        self.reference=[];self.monitors=[]

    def initial_reference(self):
        from agent.intervention_frame import coherent_reference
        cost=0
        for inst,pool in zip(self.cases,self.pools,strict=True):
            env=SchedulingEnv(inst,self.cfg);frames=[]
            while not env.done:
                raw=env.candidate_actions();i=0
                if len(raw)>1:
                    f=pool(env.public_state());i=int(coherent_reference(f).argmax());frames.append(f)
                env.step(raw[i])
            if env.truncated or np.any(env.order_outcome<0):
                raise ValueError('Incomplete public reference path')
            self.reference.append(env.eta);cost+=env.step_count
            if frames:
                self.monitors.extend(frames[j] for j in np.linspace(0,len(frames)-1,min(8,len(frames)),dtype=int))
            pool.states.clear()
        return cost

    def returns(self,model,indices):
        result={};cost=0
        for i in indices:
            row,_=greedy(model,self.cases[i],self.cfg,self.pools[i]);result[i]=row['eta'];cost+=row['steps']
        return result,cost

    @torch.no_grad()
    def frequency(self,model):
        x,m=action_batch(self.monitors)
        logits,_,_,_,_,_,reference=model.decisions(x,m)
        return float((~reference[torch.arange(len(x)),logits.argmax(1)]).float().mean())

    def utility(self,values):
        diff=np.asarray(values)-self.reference
        by_size=diff.reshape(3,6).mean(1)
        return float(.8*diff.mean()+.2*by_size.min())

    def compare(self,inc,candidate,old,anchor,batch,k,rng):
        if old is not None and anchor<old['anchor']:
            return False,old,0,0,'fixed_decrease'
        freq=self.frequency(candidate)
        if old and freq>max(self.spec['portfolio_max_intervention_rate'],old['frequency'])+1e-9:
            return False,old,0,0,'excess_interventions'
        size=len(self.cases);screen=[(3*batch+k+7*j)%size for j in range(3)]
        scores,cost=self.returns(candidate,screen);episodes=len(screen)
        if old and anchor==old['anchor'] and all(scores[i]<=old['model'][i] for i in screen) and any(scores[i]<old['model'][i] for i in screen):
            return False,old,cost,episodes,'model_screen'
        remaining=[i for i in range(size) if i not in scores]
        rest,steps=self.returns(candidate,remaining);scores.update(rest);cost+=steps;episodes+=len(remaining)
        vals=[scores[i] for i in range(size)];u=self.utility(vals)
        next_policy=dict(anchor=anchor,model=vals,utility=u,frequency=freq)
        if old is None:
            return True,next_policy,cost,episodes,'initial'
        gain=anchor-old['anchor']
        if u<=old['utility']-(.012*min(2,gain) if gain else 0)+1e-10:
            return False,old,cost,episodes,'model_decrease'
        improvements=[]
        for j in range(2):
            world=training_shop(rng,1000+batch*3+k+6*j);pool=PublicFrames(self.spec)
            left,_=greedy(inc,world,self.cfg,pool);right,_=greedy(candidate,world,self.cfg,pool)
            improvements.append(right['eta']-left['eta']);cost+=left['steps']+right['steps'];episodes+=2
        if np.mean(improvements)<(-.009 if gain else 0)-1e-10:
            return False,old,cost,episodes,'fresh_model_decrease'
        return True,next_policy,cost,episodes,'fixed_gain' if gain else 'paired_model_gain'


def by_shop(records):
    groups=defaultdict(list)
    for frame,alternative,anchor,mean,active,group in records:
        groups[int(group)].append((frame,int(alternative),int(anchor),float(mean),float(active)))
    return groups


def sample_corpus(groups,rng,count):
    keys=list(groups)
    result=[]
    for group in rng.choice(keys,size=count):
        choices=groups[int(group)];result.append(choices[int(rng.integers(len(choices)))])
    return result


def on_policy_pairs(real_states,model_states,spec,rng):
    from agent.closed_return import closed_futures,fast_paired_counts
    states=choose(real_states,1,rng)+choose(model_states,spec['query_states']-1,rng)
    result=[];counts=dict(logical=0,outer=0,inner=0,branches=0)
    for state,f in states:
        anchor=int(np.flatnonzero(f[:,30]>1.5)[0])
        ids=np.flatnonzero((f[:,30]>.5)&(np.arange(len(f))!=anchor)).tolist()
        if not ids:
            continue
        order=[anchor,*ids];draws=closed_futures(state,int(rng.integers(1,2**30)))
        out=fast_paired_counts(state,order,draws,width=spec['closed_width'],depth=spec['closed_depth'])
        for j,alt in enumerate(ids,1):
            values=out.margins[:,j]
            result.append((f,alt,anchor,float(np.mean(values)),float(np.mean(values!=0))))
        counts['logical']+=out.work['logical_steps'];counts['outer']+=out.work['simulator_steps']
        counts['inner']+=out.work['beam_model_steps'];counts['branches']+=out.work['root_branches']
    return result,counts


def independent_update(model,opt,records,spec):
    if not records:
        return 0.,0
    x,m=action_batch([r[0] for r in records]);ids=torch.arange(len(records))
    a=[r[1] for r in records];b=[r[2] for r in records]
    y=torch.tensor([r[3] for r in records],dtype=torch.float32)
    active=torch.tensor([r[4] for r in records],dtype=torch.float32)
    signs=1+(y>1e-8).long()-(y< -1e-8).long()
    metrics=[]
    for _ in range(spec['posterior_updates']):
        _,_,_,estimate,classes,noise,_=model.decisions(x,m)
        diff=estimate[ids,a]-estimate[ids,b]
        err=F.smooth_l1_loss(diff,y,beta=.2,reduction='none')
        scale=noise[ids,a]
        observed=F.binary_cross_entropy(1-classes[ids,a].softmax(1)[:,1],active)
        loss=(err/(.7+scale)+.06*scale.log()).mean()+.23*F.cross_entropy(classes[ids,a],signs)+.12*observed
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        metrics.append(float(loss.detach()))
    return float(np.mean(metrics)),len(metrics)


def propose(candidate,learner,inc,batch,k,elite,anchors,spec,rng):
    if k==0:
        candidate.load_state_dict(inc.state_dict() if batch==0 else learner.state_dict())
        return ('initial_greedy' if batch==0 else 'gradient_proposal'),0
    candidate.load_state_dict(inc.state_dict())
    with torch.no_grad():
        if k==1:
            frac=float(rng.choice((.12,.32,.65)))
            for name in ('posterior','confidence','readout','distribution'):
                for p,q in zip(getattr(candidate,name).parameters(),getattr(learner,name).parameters(),strict=True):
                    p.lerp_(q,frac)
            candidate.price.lerp_(learner.price,.3)
        candidate.calibration.add_(torch.from_numpy(rng.normal(0,spec['proposal_std'],6).astype(np.float32))).clamp_(-2,2)
        candidate.price.add_(float(rng.normal(0,.14))).clamp_(spec['minimum_price'],spec['maximum_price'])
    if k==1:
        return 'posterior_proposal',0
    # Reinforce the best self-generated legal trajectory while retaining the
    # incumbent's action distribution on independent, previously seen model shops.
    features,m=action_batch(elite['frames']);actions=torch.tensor(elite['actions'])
    v,vm=action_batch(anchors)
    with torch.no_grad():
        old=(inc(v,vm)[0]/.8).softmax(1)
    modules=(candidate.readout,candidate.fuse,candidate.confidence,candidate.posterior)
    params=[p for module in modules for p in module.parameters()]+[candidate.calibration]
    opt=torch.optim.Adam(params,lr=spec['proposal_learning_rate'])
    for _ in range(spec['proposal_updates']):
        l=candidate(features,m)[0];stable=candidate(v,vm)[0]/.8
        loss=F.cross_entropy(l,actions)+spec['proposal_retention']*F.kl_div(
            stable.log_softmax(1),old,reduction='batchmean')
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
    return 'return_constrained_proposal',spec['proposal_updates']
