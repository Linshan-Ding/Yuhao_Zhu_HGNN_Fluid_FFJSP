"""Policy iteration with real greedy proposals and paired acceptance on independent model shops."""
import argparse
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
import time

from _bootstrap import ROOT
import numpy as np
import torch

from agent.dispatch_actor_critic import action_batch
from agent.option_iteration import OptionIterationActor,StaticOptionSearch
from configs.experiment import config,environment_config
from data.generator import load_instance_csv
from environment.public import SchedulingEnv
from fit_recourse_epochs import paired_targets,update
from fit_search_epochs import seal
from result.provenance import source_hash
from result.storage import atomic_json,atomic_torch_save,digest,object_hash,run_lock,state_hash
from train_drl_epochs import ANCHOR,CASE,PROTOCOL,learning_batch,light,read,rollout,round_path
from train_neural_planning import PlanningFrames,choose,compact_episodes,imagined_shop,merge_experience,real_episodes,train_option


def freeze(n):
    root=round_path(n);cfg=ROOT/f'configs/drl_rounds/r{n:02}.json';spec=read(cfg)
    if spec['round']!=n or spec['epochs']!=config()['instance_study']['epochs']:raise ValueError('Wrong real episode budget')
    files={cfg,PROTOCOL,Path(__file__),ROOT/'scripts/train_neural_planning.py'}
    for p in ('recourse*','event_frontier*','belief_beam*','neural_continuation*','option_search*','option_iteration.py',
              'neural_planning.py','predictive_demand.py','search_value.py','frontier_actor.py','dispatch_*.py'):
        files.update(f for f in (ROOT/'agent').glob(p) if f.suffix in ('.py','.cpp','.h'))
    files.update((ROOT/'scripts').glob('fit_*epochs.py'));files.add(ROOT/'scripts/train_drl_epochs.py')
    if ROOT/'agent/option_search.py' not in files:raise ValueError('Missing executable option search')
    ident=dict(spec=spec,files={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)},
               seeds=[1,2,3],environment=source_hash(),training_case=digest(ANCHOR))
    with run_lock(root):
        marker=root/'freeze.json'
        if marker.exists() and read(marker)!=ident:raise ValueError('Frozen training inputs changed')
        for p in files:
            f=root/'source'/p.relative_to(ROOT)
            if f.exists() and digest(f)!=digest(p):raise ValueError(f'Archived source changed: {f}')
            if not f.exists():f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(p.read_bytes())
        atomic_json(marker,ident)
    return ident


def assign(model,weights):
    model.load_state_dict(weights);model._packed=None


class FramePool:
    """A public frame depends on the shop and executable continuation, not on the root actor."""
    def __init__(self):
        self.generations=OrderedDict();self.base=OrderedDict()

    def for_model(self,model):
        key=state_hash(model.target.state_dict())
        if key not in self.generations:
            f=PlanningFrames(model);f.base=self.base;self.generations[key]=f
            if len(self.generations)>3:self.generations.popitem(last=False)
        self.generations.move_to_end(key);frames=self.generations[key];frames.model=model
        return frames


@torch.no_grad()
def greedy(model,inst,cfg,pool,retain=False):
    env=SchedulingEnv(inst,cfg);frames=pool.for_model(model);raws=[];examples=[]
    while not env.done:
        raw=env.candidate_actions();i=0
        if len(raw)>1:
            s=env.public_state();f=frames(s);x,m=action_batch([f]);i=int(model(x,m)[0][0].argmax())
            if retain:examples.append((s,i))
        if retain:raws.append(raw[i])
        env.step(raw[i])
    frames.states.clear()
    if env.truncated or np.any(env.order_outcome<0) or env.n_completed!=sum(env.order_outcome):
        raise ValueError('Incomplete greedy policy proposal')
    return dict(completed=env.n_completed,orders=inst.order_count,eta=env.eta,steps=env.step_count,
                waits=env.stats.noop_used,actions=raws,decisions=len(examples),sampled_decisions=0,replayed_steps=0),examples


class TrainingPortfolio:
    def __init__(self,seed,spec,cfg):
        self.spec,self.cfg=spec,cfg
        self.cases=[imagined_shop(np.random.default_rng(np.random.SeedSequence([61729,seed,i])),spec,i)
                    for i in range(spec['portfolio_worlds'])]
        self.pools=[FramePool() for _ in self.cases]
        self.reference=[]

    def initial_reference(self):
        steps=0
        for inst in self.cases:
            env=SchedulingEnv(inst,self.cfg);policy=StaticOptionSearch(self.spec)
            while not env.done:env.step(policy.act_public(env.public_state()))
            if env.truncated or np.any(env.order_outcome<0):raise ValueError('Incomplete reference episode')
            self.reference.append(env.eta);steps+=env.step_count
        return steps

    def returns(self,model,indices):
        vals={};steps=0
        for i in indices:
            row,_=greedy(model,self.cases[i],self.cfg,self.pools[i]);vals[i]=row['eta'];steps+=row['steps']
        return vals,steps

    def utility(self,values):
        diff=np.asarray(values)-self.reference
        return float(diff.mean()+.15*np.sort(diff)[:2].mean())

    def compare(self,inc,candidate,old,anchor,batch,k,rng):
        size=len(self.cases);cost=episodes=0
        if old is not None and anchor<old['anchor']:
            return False,old,cost,episodes,'fixed_decrease'
        screen=[(batch+k+j)%size for j in range(self.spec['screen_worlds'])]
        scores,spent=self.returns(candidate,screen);cost+=spent;episodes+=len(screen)
        if old is not None and anchor==old['anchor'] and all(scores[i]<old['model'][i]-1e-9 for i in screen):
            return False,old,cost,episodes,'model_screen'
        remaining=[i for i in range(size) if i not in scores]
        others,spent=self.returns(candidate,remaining);scores.update(others);cost+=spent;episodes+=len(remaining)
        values=[scores[i] for i in range(size)];u=self.utility(values)
        proposal=dict(anchor=anchor,model=values,utility=u)
        if old is None:return True,proposal,cost,episodes,'initial'
        fixed_gain=anchor>old['anchor']
        if u<old['utility']-(.014 if fixed_gain else 0)-1e-10:
            return False,old,cost,episodes,'model_decrease'
        if not fixed_gain and u<=old['utility']+1e-10:
            return False,old,cost,episodes,'no_improvement'
        fresh=imagined_shop(rng,self.spec,1000+3*batch+k);cache=FramePool()
        previous,_=greedy(inc,fresh,self.cfg,cache);new,_=greedy(candidate,fresh,self.cfg,cache)
        cost+=previous['steps']+new['steps'];episodes+=2
        if new['completed']<previous['completed']-(1 if fixed_gain else 0):
            return False,old,cost,episodes,'fresh_model_decrease'
        return True,proposal,cost,episodes,'fixed_gain' if fixed_gain else 'paired_model_gain'


def add_elite(bank,row,examples,epoch,rng,limit):
    if not examples or (bank and row['completed']<bank[0]['completed']):return
    if bank and row['completed']>bank[0]['completed']:bank.clear()
    key=object_hash(row['actions'])
    if any(e['key']==key for e in bank):return
    obj=dict(key=key,completed=row['completed'],found_epoch=epoch,raw=row['actions'],
             states=[s for s,a in examples],actions=[a for s,a in examples])
    if len(bank)<limit:bank.append(obj)
    elif rng.random()<.22:bank[int(rng.integers(len(bank)))]=obj


@torch.no_grad()
def make_proposal(model,learner,inc,batch,k,spec,rng):
    if k==0:
        assign(model,inc.state_dict() if batch==0 else learner.state_dict())
        return 'initial_greedy' if batch==0 else 'gradient_proposal'
    assign(model,inc.state_dict())
    if k==2:
        model.target.load_state_dict(learner.continuation.state_dict());model.continuation.load_state_dict(learner.continuation.state_dict())
        model._packed=None
        if batch%3==0:
            for name in ('embed','fuse','readout','critic','query','key','value','distribution'):
                getattr(model,name).load_state_dict(getattr(learner,name).state_dict())
    scale=spec['proposal_std']*(.55 if batch%3==0 else 1.5 if batch%3==1 else 1.)
    model.calibration.add_(torch.as_tensor(rng.normal(0,scale,size=8),dtype=torch.float32)).clamp_(-2.5,2.5)
    model.readout.weight.add_(torch.as_tensor(rng.normal(0,.025*scale,size=tuple(model.readout.weight.shape)),dtype=torch.float32))
    return 'return_proposal' if k==1 else 'continuation_proposal'


def train(n,seed):
    root=round_path(n);ident=read(root/'freeze.json');spec=ident['spec'];run=root/f'seed{seed}'
    if (any(digest(ROOT/p)!=h for p,h in ident['files'].items()) or source_hash()!=ident['environment']
            or digest(ANCHOR)!=ident['training_case'] or seed not in ident['seeds']):raise ValueError('Invalid training identity')
    with run_lock(run):
        if (run/'complete.json').exists():
            s=read(run/'complete.json')
            if s['identity']!=object_hash(ident) or any(digest(run/k)!=v for k,v in s['files'].items()):raise ValueError('Corrupt evidence')
            return
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
        rng=np.random.default_rng(np.random.SeedSequence([seed,20261127]));brng=np.random.default_rng(np.random.SeedSequence([seed,20261127,n]))
        learner=OptionIterationActor(spec);inc=deepcopy(learner);candidate=deepcopy(learner)
        main=[p for name,p in learner.named_parameters() if not name.startswith(('continuation.','target.'))]
        opt=torch.optim.Adam(main,lr=spec['learning_rate']);fast=torch.optim.Adam(learner.continuation.parameters(),lr=spec['continuation_lr'])
        cfg=environment_config(config());fixed=load_instance_csv(ANCHOR,tier='train',instance_id=CASE)
        portfolio=TrainingPortfolio(seed,spec,cfg);fixed_pool=FramePool()
        epoch=batch=steps=imagined=0;elapsed=0.;bank=[];memory=[];current=None;accepted=0;last=run/'checkpoint_last.pt'
        first_cost=0;first_eps=0
        if last.exists():
            cp=torch.load(last,weights_only=False,map_location='cpu')
            if cp['identity']!=object_hash(ident) or cp['seed']!=seed:raise ValueError('Incompatible checkpoint')
            assign(inc,cp['model']);assign(learner,cp['learner']);opt.load_state_dict(cp['optimizer']);fast.load_state_dict(cp['option_optimizer'])
            rng.bit_generator.state=cp['rng'];brng.bit_generator.state=cp['branch_rng'];torch.set_rng_state(cp['torch_rng'])
            epoch,batch,steps,imagined,elapsed,bank,memory,current,accepted,portfolio.reference=(cp[k] for k in
                           ('epoch','batch_no','steps','imagined','seconds','elites','memory','incumbent','accepted','reference'))
        else:
            atomic_torch_save(light(inc,seed,0,ident),run/'checkpoint_initial.pt')
            first_cost=portfolio.initial_reference();first_eps=len(portfolio.reference)
            atomic_json(run/'model_portfolio.json',dict(worlds=[dict(orders=w.order_count,catalog=object_hash(w.proc_times),
                        arrivals=object_hash(w.arrival_times),deadlines=object_hash(w.due_dates)) for w in portfolio.cases],
                        search_returns=portfolio.reference))
        start=time.monotonic()
        while epoch<spec['epochs']:
            nreal=spec['episodes_per_batch'];frac=epoch/(spec['epochs']-nreal)
            temp=(1-frac)*spec['temperature_start']+frac*spec['temperature_end'];eps=(1-frac)*spec['epsilon_start']+frac*spec['epsilon_end']
            if batch and batch%spec['target_period']==0:
                learner.sync()
                with torch.no_grad():learner.calibration.lerp_(inc.calibration,.3)
            frames=fixed_pool.for_model(learner);frames.states.clear()
            tr,rows,examples=real_episodes(learner,frames,fixed,cfg,nreal-3,temp,eps,rng,bank,spec)
            for i,(row,ex) in enumerate(zip(rows,examples)):
                row.update(epoch=epoch+i+1,role='exploratory_ppo')
                add_elite(bank,row,ex,row['epoch'],rng,spec['elite_bank'])
            elite=bank[int(rng.integers(len(bank)))];elite={**elite,'frames':[frames(s) for s in elite['states']]}
            world=imagined_shop(brng,spec,batch);model_frames=PlanningFrames(learner)
            sim,srows=rollout(learner,model_frames,world,cfg,spec['model_episodes'],temp,eps,brng)
            local,returns,scost=compact_episodes(learner,world,cfg,spec,brng)
            real_states=list(frames.states.values());model_states=list(model_frames.states.values())
            teachers=choose(real_states,spec['model_teacher_states']//2,brng)+choose(model_states,spec['model_teacher_states'],brng)
            teach_loss,option_pg=train_option(learner,fast,local,returns,teachers,spec,brng)
            frames.states.clear();frames.states.update(enumerate(choose(real_states,3,brng)+choose(model_states,3,brng)))
            pairs,paired_cost=paired_targets(learner,frames,brng,spec)
            replay=choose(memory,spec['query_replay'],brng);memory=(memory+pairs)[-200:]
            actual=learning_batch(tr,[r['completed'] for r in rows],spec)
            simulated=learning_batch(sim,[r['completed'] for r in srows],spec)
            data=merge_experience(actual,simulated,spec['synthetic_weight'],brng)
            diag=update(learner,opt,data,elite,pairs+replay,spec,rng,temp,eps,frac)
            pcost=first_cost;peps=first_eps;first_cost=first_eps=0;decisions=[]
            for k in range(3):
                role=make_proposal(candidate,learner,inc,batch,k,spec,rng)
                outcome,ex=greedy(candidate,fixed,cfg,fixed_pool,True)
                outcome.update(epoch=epoch+len(rows)+1,role=role);rows.append(outcome)
                add_elite(bank,outcome,ex,outcome['epoch'],rng,spec['elite_bank'])
                ok,choice,cost,num,reason=portfolio.compare(inc,candidate,current,outcome['completed'],batch,k,brng)
                pcost+=cost;peps+=num
                if ok:
                    assign(inc,candidate.state_dict());current=choice;accepted+=1
                decisions.append(dict(role=role,anchor=outcome['completed'],accepted=ok,reason=reason,
                                      incumbent=current,network_sha=state_hash(inc.state_dict())))
            batch+=1;epoch+=nreal;steps+=sum(r['steps'] for r in rows)
            simulated_steps=sum(r['steps'] for r in srows)
            cost=simulated_steps+scost+paired_cost+pcost;imagined+=cost
            diag['optimizer_steps']+=spec['continuation_passes']
            diag.update(epoch=epoch,batch=batch,steps=steps,imagined_steps=imagined,branch_steps=cost,
                        model_policy_steps=simulated_steps,model_option_steps=scost,paired_steps=paired_cost,
                        model_portfolio_steps=pcost,model_episodes=len(srows)+len(local)+peps,portfolio_episodes=peps,
                        option_teacher_loss=teach_loss,option_policy_loss=option_pg,
                        queries=len(pairs),nonzero_pairs=sum(abs(p[3])>1e-6 for p in pairs),temperature=temp,epsilon=eps,
                        replayed_real_steps=sum(r['replayed_steps'] for r in rows),elite_completed=bank[0]['completed'],
                        incumbent_orders=current['anchor'],incumbent_model_eta=np.mean(current['model']),
                        accepted_policies=accepted,episode_eta=np.mean([r['eta'] for r in rows]),seconds=elapsed+time.monotonic()-start)
            atomic_json(run/'batches'/f'{batch:04}.json',dict(rows=rows,update=diag,proposals=decisions,
                        model_world=dict(orders=world.order_count,catalog=object_hash(world.proc_times),
                                         root_returns=[r['completed'] for r in srows],continuation_returns=returns)))
            cp=light(inc,seed,epoch,ident)
            cp.update(learner=learner.state_dict(),optimizer=opt.state_dict(),option_optimizer=fast.state_dict(),
                      rng=rng.bit_generator.state,branch_rng=brng.bit_generator.state,torch_rng=torch.get_rng_state(),
                      batch_no=batch,steps=steps,imagined=imagined,seconds=diag['seconds'],elites=bank,memory=memory,
                      incumbent=current,accepted=accepted,reference=portfolio.reference)
            atomic_torch_save(cp,last);atomic_json(run/'progress.json',dict(epoch=epoch,batch=batch,steps=steps,
                        imagined=imagined,elite=bank[0]['completed'],incumbent=current,accepted=accepted,seconds=diag['seconds']))
            if batch%10==0 or epoch==spec['epochs']:
                print(f'round={n} seed={seed} epoch={epoch} greedy={current["anchor"]} accepted={accepted}',flush=True)
        seal(run,ident,inc,seed,epoch,steps,imagined,batch)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('train','freeze'))
    p.add_argument('--round',type=int,required=True);p.add_argument('--seed',type=int,choices=(1,2,3))
    a=p.parse_args()
    if a.action=='freeze':print('Round identity:',object_hash(freeze(a.round)))
    elif a.seed is None:p.error('training requires a seed')
    else:train(a.round,a.seed)
