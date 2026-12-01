"""Paired action returns and stratified model shops used only during policy improvement."""
from _bootstrap import ROOT
import numpy as np
import torch
from torch.nn import functional as F

from agent.dispatch_actor_critic import action_batch
from agent.paired_policy import PairedSearchPolicy
from agent.recourse_features import public_catalog
from agent.search_value import search_features
from data.generator import build_instance,route_minimum
from environment.public import SchedulingEnv
from train_option_iteration import FramePool,TrainingPortfolio as OriginalPortfolio,greedy
from train_neural_planning import choose


def model_shop(rng,spec,index):
    # Cycle through load, deadline and size strata. Every catalog and order stream is freshly sampled.
    group=index%12
    orders=(int(rng.integers(22,35)) if group<6 else int(rng.integers(44,77)))
    load=(.98,1.30,1.63)[(group//2)%3]+rng.uniform(-.12,.12)
    due=(1.54,1.98)[group%2]+rng.uniform(-.13,.13)
    inst=build_instance(rng,instance_id=f'training-model-{index}',tier='imagined',product_count=3,
                        stage_count=3,machines_per_stage=(2,2,2),order_count=orders,proc_time_range=(4,30),
                        ddt=1,mean_interarrival=1,eligibility_prob=float(rng.uniform(.73,.89)),
                        ddt_spread=(.9,1.1),target_rho=load,due_factor=due)
    inst.meta['DDT']=float(route_minimum(inst.proc_times,3,3).mean())
    return inst


class TrainingPortfolio(OriginalPortfolio):
    def __init__(self,seed,spec,cfg):
        self.spec,self.cfg=spec,cfg
        self.cases=[model_shop(np.random.default_rng(np.random.SeedSequence([193681,seed,i])),spec,i)
                    for i in range(spec['portfolio_worlds'])]
        self.pools=[FramePool() for _ in self.cases]
        self.reference=[]

    def initial_reference(self):
        steps=0
        for inst in self.cases:
            env=SchedulingEnv(inst,self.cfg);policy=PairedSearchPolicy(self.spec)
            while not env.done:
                env.step(policy.act_public(env.public_state()))
            if env.truncated or np.any(env.order_outcome<0):
                raise ValueError('Unresolved synthetic reference episode')
            self.reference.append(env.eta);steps+=env.step_count
        return steps

    def utility(self,scores):
        gain=np.asarray(scores)-self.reference
        # Relative to the same scenario's untrained controller. Penalize the weakest load class mildly.
        load_means=[gain[np.arange(len(gain))//2%3==k].mean() for k in range(3)]
        return float(.85*gain.mean()+.15*min(load_means))

    def compare(self,inc,candidate,old,anchor,batch,k,rng):
        if old is not None and anchor<old['anchor']:
            return False,old,0,0,'fixed_decrease'
        size=len(self.cases)
        start=(3*batch+k)%size
        screen=[(start+5*j)%size for j in range(self.spec['screen_worlds'])]
        scores,cost=self.returns(candidate,screen)
        episodes=len(screen)
        if old and anchor==old['anchor'] and all(scores[i]<=old['model'][i] for i in screen) and any(scores[i]<old['model'][i] for i in screen):
            return False,old,cost,episodes,'model_screen'
        remaining=[i for i in range(size) if i not in scores]
        more,spent=self.returns(candidate,remaining);scores.update(more)
        cost+=spent;episodes+=len(remaining)
        values=[scores[i] for i in range(size)]
        utility=self.utility(values);new=dict(anchor=anchor,model=values,utility=utility)
        if old is None:
            return True,new,cost,episodes,'initial'
        gain=anchor-old['anchor']
        if utility<=old['utility']-(.012*min(2,gain) if gain else 0)+1e-10:
            return False,old,cost,episodes,'model_decrease'
        differences=[]
        for j in range(2):
            world=model_shop(rng,self.spec,1001+3*batch+k+6*j)
            cache=FramePool()
            a,_=greedy(inc,world,self.cfg,cache)
            b,_=greedy(candidate,world,self.cfg,cache)
            cost+=a['steps']+b['steps'];episodes+=2
            differences.append(b['eta']-a['eta'])
        if np.mean(differences)<(-.008 if gain else 0)-1e-10:
            return False,old,cost,episodes,'fresh_model_decrease'
        return True,new,cost,episodes,'fixed_gain' if gain else 'paired_model_gain'


def sample_future(state,rng,spec):
    public=state.instance;catalog=public_catalog(state)
    ages=state.now-public.arrival_times.min()
    mean_gap=(ages+5*catalog.takt)/(len(public.order_product)+4)
    gaps=rng.exponential(mean_gap,spec['label_future_limit']).cumsum()
    times=gaps[gaps<=max(2*mean_gap,1.8*state.t_ref)]
    observed=public.order_product
    counts=np.bincount(observed,minlength=public.product_count)+4
    products=rng.choice(public.product_count,size=len(times),p=counts/counts.sum())
    ratios=(public.due_dates-public.arrival_times)/catalog.remaining[observed,0]
    slack=rng.choice(ratios,size=len(times))*catalog.remaining[products,0]
    return products,state.now+times,state.now+times+slack


def paired_returns(state,first,other,spec,rng):
    # Each suffix decision sees only events revealed in that branch. The primary
    # controller never receives a sampled suffix or the outcomes of this training query.
    diff=[];cost=0
    for _ in range(spec['label_draws']):
        future=sample_future(state,rng,spec);out=[]
        for action in (first,other):
            env=state.fork(*future);env.step(state.raw_actions[action])
            while not env.done:
                moves=env.candidate_actions()
                idx=0 if len(moves)==1 else int(search_features(env.public_state(),spec)[:,28].argmax())
                env.step(moves[idx])
            if env.truncated or np.any(env.order_outcome<0):
                raise ValueError('An auxiliary action return did not reach the shop terminal state')
            out.append(env.n_completed);cost+=env.step_count
        diff.append(out[0]-out[1])
    return float(np.mean(diff)),float(np.mean(np.asarray(diff)!=0)),cost


@torch.no_grad()
def query_returns(model,real_states,model_states,spec,rng):
    from agent.paired_option_value import reference_score
    selected=choose(real_states,1,rng)+choose(model_states,spec['query_states']-1,rng)
    pairs=[];cost=0
    for state,frame in selected:
        x,mask=action_batch([frame]);learned=model(x,mask)[0][0].numpy()
        anchor=int(frame[:,28].argmax())
        rank=learned if rng.random()<.5 else np.asarray(reference_score(frame))
        alternatives=np.argsort(-rank,kind='stable')
        alternatives=alternatives[alternatives!=anchor][:2]
        if not len(alternatives):
            continue
        alt=int(alternatives[0] if len(alternatives)==1 or rng.random()<.8 else alternatives[1])
        delta,informative,steps=paired_returns(state,alt,anchor,spec,rng)
        pairs.append((frame,alt,anchor,delta,informative));cost+=steps
    return pairs,cost


def fit_paired_advantage(model,optimizer,pairs,spec,rng):
    if not pairs:
        return 0.,0
    x,mask=action_batch([r[0] for r in pairs])
    ids=torch.arange(len(pairs))
    first=[r[1] for r in pairs];other=[r[2] for r in pairs]
    target=torch.tensor([r[3] for r in pairs],dtype=torch.float32)
    losses=[]
    for _ in range(spec['paired_fit_passes']):
        _,_,_,heads=model.decision_values(x,mask)
        diff=heads[ids,first]-heads[ids,other]
        # Independent bootstrap rows keep empirical head disagreement observable in deployment.
        bootstrap=torch.tensor(rng.integers(len(pairs),size=(len(pairs),diff.shape[1])))
        predicted=diff[bootstrap,torch.arange(diff.shape[1])[None,:]]
        loss=F.smooth_l1_loss(predicted,target[bootstrap],beta=.35)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step();losses.append(float(loss.detach()))
    return float(np.mean(losses)),len(losses)
