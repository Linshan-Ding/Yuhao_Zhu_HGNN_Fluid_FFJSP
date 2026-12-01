"""Actor–critic policy iteration with an executable neural option and separate world-model episodes."""
import argparse
from collections import OrderedDict
from pathlib import Path
import time

from _bootstrap import ROOT
import numpy as np
import torch
from torch.nn import functional as F

from agent.dispatch_actor_critic import action_batch,behavior
from agent.neural_planning import NeuralPlanningActor
from agent.search_value import search_features
from configs.experiment import config,environment_config
from data.generator import build_instance,load_instance_csv,route_minimum
from environment.public import SchedulingEnv
from fit_recourse_epochs import paired_targets,update
from fit_search_epochs import seal
from result.provenance import source_hash
from result.storage import atomic_json,atomic_torch_save,digest,object_hash,run_lock
from train_drl_epochs import ANCHOR,CASE,PROTOCOL,advance,learning_batch,light,read,rollout,round_path


def freeze(n):
    root=round_path(n);cfg=ROOT/f'configs/drl_rounds/r{n:02}.json';spec=read(cfg)
    if spec['round']!=n or spec['epochs']!=config()['instance_study']['epochs']:
        raise ValueError('Invalid formal epoch budget')
    sources={cfg,PROTOCOL,Path(__file__)}
    for pattern in ('agent/recourse*','agent/event_frontier*','agent/belief_beam*','agent/neural_continuation*',
                    'agent/neural_planning.py','agent/predictive_demand.py','agent/search_value.py',
                    'agent/frontier_actor.py','agent/dispatch_*.py','scripts/fit_*epochs.py','scripts/train_drl_epochs.py'):
        sources.update(p for p in ROOT.glob(pattern) if p.suffix in ('.py','.cpp','.h'))
    if ROOT/'agent/neural_continuation.py' not in sources:
        raise ValueError('The executable neural continuation is missing')
    identity=dict(spec=spec,files={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(sources)},
                  environment=source_hash(),training_case=digest(ANCHOR),seeds=[1,2,3])
    with run_lock(root):
        marker=root/'freeze.json'
        if marker.exists() and read(marker)!=identity:
            raise ValueError('Training input differs from frozen round')
        for p in sources:
            f=root/'source'/p.relative_to(ROOT)
            if f.exists() and digest(f)!=digest(p):
                raise ValueError(f'Frozen source changed: {f}')
            if not f.exists():
                f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(p.read_bytes())
        atomic_json(marker,identity)
    return identity


class PlanningFrames:
    """Each cache is scoped to one physical stream and one generation of the target network."""
    def __init__(self,model):
        self.model=model;self.base=OrderedDict();self.dynamic={};self.states={}

    def __call__(self,s):
        key=(s.now,s.raw_actions,s.original_ids.tobytes(),s.status.tobytes(),s.stage.tobytes(),
             s.machine_free.tobytes(),s.machine_busy.tobytes(),s.machine_busy_time.tobytes(),s.outcomes.tobytes())
        if key not in self.dynamic:
            if key not in self.base:
                self.base[key]=search_features(s,self.model.spec)
                if len(self.base)>18000:
                    self.base.popitem(last=False)
            features=self.model.frame(s,self.base[key])
            if not np.isfinite(features).all():raise ValueError('Invalid public action features')
            self.dynamic[key]=features
        self.states.setdefault(key,(s,self.dynamic[key]))
        return self.dynamic[key]


@torch.no_grad()
def real_episodes(model,frames,inst,cfg,count,temp,eps,rng,bank,spec):
    """Replay a prefix of a previously discovered trajectory in some training episodes.

    Only the subsequently sampled actions enter the PPO likelihood ratio. All actions,
    including the prefix and forced decisions, are executed by the real simulator.
    """
    envs=[SchedulingEnv(inst,cfg) for _ in range(count)]
    traces=[[] for _ in envs]; played=[[] for _ in envs]; examples=[[] for _ in envs]
    guides=[[] for _ in envs]
    if bank:
        for i in range(min(spec['restart_episodes'],count)):
            guide=bank[int(rng.integers(len(bank)))]['raw']
            cut=int(rng.integers(max(1,len(guide)//8),max(2,int(.90*len(guide)))))
            guides[i]=guide[:cut]
    while True:
        live=[]; group=[]
        for i,env in enumerate(envs):
            while not env.done:
                raw=env.candidate_actions(); t=env.step_count
                if t<len(guides[i]):
                    first=tuple(guides[i][t])
                    if first not in raw:raise ValueError('Stored exploration prefix is no longer legal')
                    if len(raw)>1:
                        state=env.public_state();frames(state);examples[i].append((state,raw.index(first)))
                    advance(env,first,[],played[i])
                elif len(raw)==1:
                    advance(env,raw[0],traces[i],played[i])
                else:
                    state=env.public_state();group.append(frames(state));live.append((i,state));break
        if not live:break
        x,m=action_batch(group);logits,v=model(x,m);pr,lp=behavior(logits,m,temp,eps)
        aa=(rng.random((len(live),1))>pr.numpy().cumsum(1)).sum(1)
        for j,(i,state) in enumerate(live):
            a=min(int(aa[j]),len(group[j])-1); examples[i].append((state,a))
            traces[i].append([group[j],a,float(lp[j,a]),float(v[j]),0.])
            advance(envs[i],envs[i].candidate_actions()[a],traces[i],played[i])
    rows=[]
    for i,env in enumerate(envs):
        if env.truncated or np.any(env.order_outcome<0) or env.n_completed!=sum(env.order_outcome) or env.step_count!=len(played[i]):
            raise ValueError('Incomplete physical episode')
        rows.append(dict(completed=env.n_completed,orders=inst.order_count,eta=env.eta,steps=env.step_count,
                         waits=env.stats.noop_used,actions=played[i],decisions=len(examples[i]),
                         sampled_decisions=len(traces[i]),replayed_steps=len(guides[i])))
    return traces,rows,examples


def imagined_shop(rng,spec,index):
    count=int(rng.integers(spec['model_orders'][0],spec['model_orders'][1]+1))
    inst=build_instance(rng,instance_id=f'model-{index}',tier='imagined',product_count=3,stage_count=3,
                        machines_per_stage=(2,2,2),order_count=count,proc_time_range=(4,30),ddt=1,
                        mean_interarrival=1,eligibility_prob=float(rng.uniform(.68,.94)),ddt_spread=(.88,1.12),
                        target_rho=float(rng.uniform(.85,1.8)),due_factor=float(rng.uniform(1.35,2.25)))
    inst.meta['DDT']=float(route_minimum(inst.proc_times,3,3).mean())
    return inst


def local_batch(values):
    lengths=[len(x) for x in values];pad=np.zeros((len(values),max(lengths),values[0].shape[1]),np.float32)
    for i,x in enumerate(values):pad[i,:len(x)]=x
    return torch.from_numpy(pad),torch.arange(pad.shape[1])[None,:]<torch.tensor(lengths)[:,None]


@torch.no_grad()
def compact_episodes(model,inst,cfg,spec,rng):
    from agent.neural_continuation import local_features
    envs=[SchedulingEnv(inst,cfg) for _ in range(spec['fast_model_episodes'])]
    training=[[] for _ in envs]
    while True:
        live=[]; group=[]
        for i,env in enumerate(envs):
            while not env.done:
                moves=env.candidate_actions()
                if len(moves)>1:
                    live.append(i);group.append(np.asarray(local_features(env.public_state()),dtype=np.float32));break
                env.step(moves[0])
        if not live:break
        x,m=local_batch(group);logits=model.continuation(x).masked_fill(~m,-1e9)
        p,lp=behavior(logits,m,.85,.04)
        aa=(rng.random((len(live),1))>p.numpy().cumsum(1)).sum(1)
        for j,i in enumerate(live):
            a=min(int(aa[j]),len(group[j])-1)
            training[i].append((group[j],a,float(lp[j,a])))
            envs[i].step(envs[i].candidate_actions()[a])
    if any(e.truncated or np.any(e.order_outcome<0) for e in envs):
        raise ValueError('Unresolved imagined continuation episode')
    return training,[e.n_completed for e in envs],sum(e.step_count for e in envs)


def train_option(model,opt,compact,outcomes,teacher,spec,rng):
    from agent.neural_continuation import local_features
    scores=np.asarray(outcomes);adv=(scores-scores.mean())/max(.5,scores.std())
    records=[(x,a,lp,adv[i]) for i,tr in enumerate(compact) for x,a,lp in tr]
    teach=[(np.asarray(local_features(s),dtype=np.float32),f[:,28]) for s,f in teacher]
    tx,tm=local_batch([x for x,_ in teach])
    targets=torch.zeros(tm.shape)
    for i,(_,prior) in enumerate(teach):targets[i,:len(prior)]=torch.from_numpy(prior.copy())
    probs=(5*targets).masked_fill(~tm,-1e9).softmax(1)
    metrics=[]
    for _ in range(spec['continuation_passes']):
        chosen=[records[int(i)] for i in rng.choice(len(records),min(128,len(records)),replace=False)] if records else []
        teacher_loss=-(probs*model.continuation(tx).masked_fill(~tm,-1e9).log_softmax(1)).sum(1).mean()
        pg=teacher_loss.new_zeros(())
        if chosen:
            x,m=local_batch([r[0] for r in chosen]);ids=torch.arange(len(chosen))
            p,logp=behavior(model.continuation(x).masked_fill(~m,-1e9),m,.85,.04)
            chosen_lp=logp[ids,[r[1] for r in chosen]]
            ratio=(chosen_lp-torch.tensor([r[2] for r in chosen])).exp()
            a=torch.tensor([r[3] for r in chosen],dtype=torch.float32)
            pg=-torch.minimum(ratio*a,ratio.clamp(.84,1.16)*a).mean()+.01*(p*logp).sum(1).mean()
        loss=teacher_loss+.5*pg
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.continuation.parameters(),1.);opt.step()
        metrics.append((float(teacher_loss.detach()),float(pg.detach())))
    return np.mean(metrics,axis=0)


def merge_experience(actual,imagined,weight,rng):
    a,ia=actual[0],imagined[0]
    count=int(len(a)*weight)
    indices=rng.choice(len(ia),count,replace=count>len(ia)) if len(ia) else np.array([],dtype=int)
    return ([*a,*(ia[int(i)] for i in indices)],*(torch.cat((x,y[indices])) for x,y in zip(actual[1:],imagined[1:])))


def choose(items,n,rng):
    return [items[int(i)] for i in rng.choice(len(items),min(n,len(items)),replace=False)]


def train(n,seed):
    root=round_path(n);ident=read(root/'freeze.json');spec=ident['spec'];run=root/f'seed{seed}'
    if (any(digest(ROOT/p)!=h for p,h in ident['files'].items()) or source_hash()!=ident['environment']
            or digest(ANCHOR)!=ident['training_case'] or seed not in ident['seeds']):
        raise ValueError('Training identity changed')
    with run_lock(run):
        if (run/'complete.json').exists():
            item=read(run/'complete.json')
            if item['identity']!=object_hash(ident) or any(digest(run/p)!=h for p,h in item['files'].items()):
                raise ValueError('Training result changed')
            return
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
        rng=np.random.default_rng(np.random.SeedSequence([seed,20261127]))
        brng=np.random.default_rng(np.random.SeedSequence([seed,20261127,n]))
        model=NeuralPlanningActor(spec);frames=PlanningFrames(model)
        main=[p for name,p in model.named_parameters() if not name.startswith(('continuation.','target.'))]
        opt=torch.optim.Adam(main,lr=spec['learning_rate'])
        fast=torch.optim.Adam(model.continuation.parameters(),lr=spec['continuation_lr'])
        fixed=load_instance_csv(ANCHOR,tier='train',instance_id=CASE);cfg=environment_config(config())
        epoch=batch=steps=imagined=0;elapsed=0.;bank=[];memory=[];last=run/'checkpoint_last.pt'
        if last.exists():
            cp=torch.load(last,weights_only=False,map_location='cpu')
            if cp['identity']!=object_hash(ident) or cp['seed']!=seed:raise ValueError('Incompatible recovery checkpoint')
            model.load_state_dict(cp['model']);opt.load_state_dict(cp['optimizer']);fast.load_state_dict(cp['option_optimizer'])
            rng.bit_generator.state=cp['rng'];brng.bit_generator.state=cp['branch_rng'];torch.set_rng_state(cp['torch_rng'])
            epoch,batch,steps,imagined,elapsed,bank,memory=(cp[k] for k in ('epoch','batch_no','steps','imagined','seconds','elites','memory'))
        else:atomic_torch_save(light(model,seed,0,ident),run/'checkpoint_initial.pt')
        start=time.monotonic()
        while epoch<spec['epochs']:
            count=min(spec['episodes_per_batch'],spec['epochs']-epoch);frac=epoch/(spec['epochs']-count)
            temp=(1-frac)*spec['temperature_start']+frac*spec['temperature_end']
            eps=(1-frac)*spec['epsilon_start']+frac*spec['epsilon_end']
            if batch and batch%spec['target_period']==0:
                model.sync();frames.dynamic.clear()
            tr,rows,examples=real_episodes(model,frames,fixed,cfg,count,temp,eps,rng,bank,spec)
            for i,(r,demos) in enumerate(zip(rows,examples)):
                r['epoch']=epoch+i+1
                if not demos or (bank and r['completed']<bank[0]['completed']):continue
                if bank and r['completed']>bank[0]['completed']:bank=[]
                key=object_hash(r['actions'])
                if any(e['key']==key for e in bank):continue
                obj=dict(completed=r['completed'],states=[state for state,_ in demos],actions=[a for _,a in demos],
                         raw=r['actions'],found_epoch=r['epoch'],key=key)
                if len(bank)<spec['elite_bank']:bank.append(obj)
                elif rng.random()<.20:bank[int(rng.integers(len(bank)))]=obj
            elite=bank[int(rng.integers(len(bank)))]
            elite={**elite,'frames':[frames(s) for s in elite['states']]}
            fictional=imagined_shop(brng,spec,batch); fict_frames=PlanningFrames(model)
            sim,srows=rollout(model,fict_frames,fictional,cfg,spec['model_episodes'],temp,eps,brng)
            small,returns,compact_steps=compact_episodes(model,fictional,cfg,spec,brng)
            visible=list(frames.states.values());hyp=list(fict_frames.states.values())
            teach=choose(visible,spec['model_teacher_states']//2,brng)+choose(hyp,spec['model_teacher_states'],brng)
            teacher_loss,option_pg=train_option(model,fast,small,returns,teach,spec,brng)
            frames.states.clear()
            frames.states.update(enumerate(choose(visible,3,brng)+choose(hyp,3,brng)))
            pairs,branch_steps=paired_targets(model,frames,brng,spec)
            replay=choose(memory,spec['query_replay'],brng);memory=(memory+pairs)[-200:]
            real_data=learning_batch(tr,[r['completed'] for r in rows],spec)
            model_data=learning_batch(sim,[r['completed'] for r in srows],spec)
            data=merge_experience(real_data,model_data,spec['synthetic_weight'],brng)
            diag=update(model,opt,data,elite,pairs+replay,spec,rng,temp,eps,frac)
            # Keep the extra neural correction calibrated on distinct model catalogs.
            if hyp:
                reg=choose(hyp,32,brng);x,m=action_batch([f for _,f in reg]);logits=model(x,m)[0]
                teacher=(spec['prior_init']*x[:,:,28]).masked_fill(~m,-1e9).softmax(1)
                loss=-(teacher*logits.log_softmax(1)).sum(1).mean()*spec['transfer_weight']
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(main,1.);opt.step()
            simulated=sum(r['steps'] for r in srows)
            cost=compact_steps+simulated+branch_steps
            batch+=1;epoch+=count;steps+=sum(r['steps'] for r in rows);imagined+=cost
            diag['optimizer_steps']+=spec['continuation_passes']+int(bool(hyp))
            diag.update(epoch=epoch,batch=batch,steps=steps,imagined_steps=imagined,branch_steps=cost,paired_steps=branch_steps,
                        model_policy_steps=simulated,model_option_steps=compact_steps,model_orders=fictional.order_count,
                        model_episodes=len(srows)+len(small),model_eta=np.mean([r['eta'] for r in srows]),
                        model_option_eta=np.mean(returns)/fictional.order_count,option_teacher_loss=teacher_loss,
                        option_policy_loss=option_pg,queries=len(pairs),nonzero_pairs=sum(abs(p[3])>1e-6 for p in pairs),
                        replayed_real_steps=sum(r['replayed_steps'] for r in rows),temperature=temp,epsilon=eps,
                        elite_completed=elite['completed'],elite_found=elite['found_epoch'],
                        episode_eta=np.mean([r['eta'] for r in rows]),seconds=elapsed+time.monotonic()-start)
            # The online controller and released checkpoint use this same target generation.
            atomic_json(run/'batches'/f'{batch:04}.json',dict(rows=rows,update=diag,
                model_world=dict(catalog=object_hash(fictional.proc_times),orders=fictional.order_count,
                                 master_returns=[r['completed'] for r in srows],continuation_returns=returns)))
            cp=light(model,seed,epoch,ident)
            cp.update(optimizer=opt.state_dict(),option_optimizer=fast.state_dict(),rng=rng.bit_generator.state,
                      branch_rng=brng.bit_generator.state,torch_rng=torch.get_rng_state(),batch_no=batch,steps=steps,
                      imagined=imagined,seconds=diag['seconds'],elites=bank,memory=memory)
            atomic_torch_save(cp,last);atomic_json(run/'progress.json',dict(epoch=epoch,batch=batch,steps=steps,
                imagined=imagined,elite=elite['completed'],episode_eta=diag['episode_eta'],seconds=diag['seconds']))
            if batch%10==0 or epoch==spec['epochs']:
                print(f'round={n} seed={seed} epoch={epoch} eta={diag["episode_eta"]:.3f} best={elite["completed"]}',flush=True)
        seal(run,ident,model,seed,epoch,steps,imagined,batch)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('train','freeze'))
    p.add_argument('--round',type=int,required=True);p.add_argument('--seed',type=int,choices=(1,2,3))
    a=p.parse_args()
    if a.action=='freeze':print('Round identity:',object_hash(freeze(a.round)))
    elif a.seed is None:p.error('training requires a seed')
    else:train(a.round,a.seed)
