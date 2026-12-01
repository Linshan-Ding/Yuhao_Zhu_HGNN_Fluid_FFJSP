"""Train the paired-return scheduling policy for the full fixed-shop epoch budget."""
import argparse
from copy import deepcopy
from pathlib import Path
import time

from _bootstrap import ROOT
import numpy as np
import torch

from agent.paired_policy import PairedImprovementActor
from configs.experiment import config,environment_config
from data.generator import load_instance_csv
from fit_recourse_epochs import update
from fit_search_epochs import seal
from paired_rollout_learning import TrainingPortfolio,fit_paired_advantage,model_shop,query_returns
from result.provenance import source_hash
from result.storage import atomic_json,atomic_torch_save,digest,object_hash,run_lock,state_hash
from train_drl_epochs import ANCHOR,CASE,PROTOCOL,learning_batch,light,read,rollout,round_path
from train_neural_planning import PlanningFrames,choose,compact_episodes,merge_experience,real_episodes,train_option
from train_option_iteration import FramePool,add_elite,assign,greedy


def freeze(n):
    spec=read(ROOT/f'configs/drl_rounds/r{n:02}.json');root=round_path(n)
    if (spec['round']!=n or spec['epochs']!=config()['instance_study']['epochs'] or spec['portfolio_worlds']!=12
            or spec['episodes_per_batch']!=12 or spec['architecture']!='paired_policy'):
        raise ValueError('Invalid paired-policy specification')
    # Reuse the exact physical encoders and the standard PPO and checkpoint code of round seven.
    previous=read(round_path(7)/'freeze.json')
    files={name:h for name,h in previous['files'].items() if name!='configs/drl_rounds/r07.json'}
    for name in (f'configs/drl_rounds/r{n:02}.json','agent/paired_option_value.py','agent/paired_policy.py',
                 'scripts/paired_rollout_learning.py','scripts/train_paired_policy.py'):
        files[name]=digest(ROOT/name)
    identity=dict(spec=spec,files=files,environment=source_hash(),training_case=digest(ANCHOR),seeds=[1,2,3])
    with run_lock(root):
        marker=root/'freeze.json'
        if marker.exists() and read(marker)!=identity:
            raise ValueError('Different training inputs already frozen')
        for name,h in files.items():
            if digest(ROOT/name)!=h:
                raise ValueError(f'Changed underlying implementation: {name}')
            archived=root/'source'/name
            if archived.exists() and digest(archived)!=h:
                raise ValueError(f'Frozen copy differs: {name}')
            if not archived.exists():
                archived.parent.mkdir(parents=True,exist_ok=True);archived.write_bytes((ROOT/name).read_bytes())
        atomic_json(marker,identity)
    return identity


@torch.no_grad()
def propose(candidate,learner,inc,batch,k,spec,rng):
    if k==0:
        assign(candidate,inc.state_dict() if batch==0 else learner.state_dict())
        return 'initial_greedy' if batch==0 else 'gradient_proposal'
    assign(candidate,inc.state_dict())
    if k==1:
        # Improve the downstream-return estimate on the incumbent's network as well
        # as on the unconstrained PPO network. Interpolate parameters along their update.
        fraction=float(rng.choice((.15,.35,.65)))
        for module in ('gains','readout','reliability'):
            for dest,source in zip(getattr(candidate,module).parameters(),getattr(learner,module).parameters(),strict=True):
                dest.lerp_(source,fraction)
    else:
        candidate.target.load_state_dict(learner.continuation.state_dict())
        candidate.continuation.load_state_dict(learner.continuation.state_dict());candidate._packed=None
        if batch%3==0:
            for name in ('embed','fuse','query','key','value','critic','distribution','gains','readout','reliability'):
                getattr(candidate,name).load_state_dict(getattr(learner,name).state_dict())
    scale=spec['proposal_std']*(.6,1.25,1.)[batch%3]
    candidate.calibration.add_(torch.from_numpy(rng.normal(0,scale,8).astype(np.float32))).clamp_(-2.5,2.5)
    return 'paired_value_proposal' if k==1 else 'continuation_proposal'


def train(n,seed):
    root=round_path(n);ident=read(root/'freeze.json');spec=ident['spec'];run=root/f'seed{seed}'
    if (seed not in ident['seeds'] or source_hash()!=ident['environment'] or digest(ANCHOR)!=ident['training_case']
            or any(digest(ROOT/f)!=h for f,h in ident['files'].items())):
        raise ValueError('Frozen training inputs changed')
    with run_lock(run):
        if (run/'complete.json').exists():
            record=read(run/'complete.json')
            if record['identity']!=object_hash(ident) or any(digest(run/f)!=h for f,h in record['files'].items()):
                raise ValueError('Completed training evidence changed')
            return
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
        rng=np.random.default_rng(np.random.SeedSequence([seed,20261127]))
        brng=np.random.default_rng(np.random.SeedSequence([seed,20261127,n]))
        learner=PairedImprovementActor(spec);inc=deepcopy(learner);candidate=deepcopy(learner)
        main=[p for name,p in learner.named_parameters() if not name.startswith(('continuation.','target.'))]
        opt=torch.optim.Adam(main,lr=spec['learning_rate'])
        fast=torch.optim.Adam(learner.continuation.parameters(),lr=spec['continuation_lr'])
        cfg=environment_config(config());fixed=load_instance_csv(ANCHOR,tier='train',instance_id=CASE)
        portfolio=TrainingPortfolio(seed,spec,cfg);fixed_pool=FramePool()
        epoch=batch=steps=imagined=accepted=0;elapsed=0.;bank=[];memory=[];current=None;last=run/'checkpoint_last.pt'
        setup_steps=setup_episodes=0
        if last.exists():
            cp=torch.load(last,weights_only=False,map_location='cpu')
            if cp['identity']!=object_hash(ident) or cp['seed']!=seed:
                raise ValueError('Incompatible training checkpoint')
            assign(inc,cp['model']);assign(learner,cp['learner']);opt.load_state_dict(cp['optimizer'])
            fast.load_state_dict(cp['option_optimizer']);rng.bit_generator.state=cp['rng']
            brng.bit_generator.state=cp['branch_rng'];torch.set_rng_state(cp['torch_rng'])
            epoch,batch,steps,imagined,elapsed,bank,memory,current,accepted,portfolio.reference=(cp[k] for k in
                ('epoch','batch_no','steps','imagined','seconds','elites','memory','incumbent','accepted','reference'))
        else:
            atomic_torch_save(light(inc,seed,0,ident),run/'checkpoint_initial.pt')
            setup_steps=portfolio.initial_reference();setup_episodes=len(portfolio.reference)
            atomic_json(run/'model_portfolio.json',dict(worlds=[dict(orders=w.order_count,catalog=object_hash(w.proc_times),
                    arrivals=object_hash(w.arrival_times),deadlines=object_hash(w.due_dates)) for w in portfolio.cases],
                    search_returns=portfolio.reference))
        started=time.monotonic()
        while epoch<spec['epochs']:
            nreal=spec['episodes_per_batch'];frac=epoch/(spec['epochs']-nreal)
            temp=(1-frac)*spec['temperature_start']+frac*spec['temperature_end']
            eps=(1-frac)*spec['epsilon_start']+frac*spec['epsilon_end']
            if batch and batch%spec['target_period']==0:
                learner.sync()
            frames=fixed_pool.for_model(learner);frames.states.clear()
            tr,rows,examples=real_episodes(learner,frames,fixed,cfg,nreal-3,temp,eps,rng,bank,spec)
            for i,(row,ex) in enumerate(zip(rows,examples,strict=True)):
                row.update(epoch=epoch+i+1,role='exploratory_ppo')
                add_elite(bank,row,ex,row['epoch'],rng,spec['elite_bank'])
            elite=bank[int(rng.integers(len(bank)))];elite={**elite,'frames':[frames(s) for s in elite['states']]}
            world=model_shop(brng,spec,batch);model_frames=PlanningFrames(learner)
            sim,srows=rollout(learner,model_frames,world,cfg,spec['model_episodes'],temp,eps,brng)
            local,returns,scost=compact_episodes(learner,world,cfg,spec,brng)
            real_states=list(frames.states.values());model_states=list(model_frames.states.values())
            teachers=choose(real_states,8,brng)+choose(model_states,spec['model_teacher_states'],brng)
            teach_loss,option_pg=train_option(learner,fast,local,returns,teachers,spec,brng)
            pairs,paired_cost=query_returns(learner,real_states,model_states,spec,brng)
            replay=choose(memory,spec['query_replay'],brng);memory=(memory+pairs)[-480:]
            actual=learning_batch(tr,[r['completed'] for r in rows],spec)
            simulated=learning_batch(sim,[r['completed'] for r in srows],spec)
            data=merge_experience(actual,simulated,spec['synthetic_weight'],brng)
            diag=update(learner,opt,data,elite,pairs+replay,spec,rng,temp,eps,frac)
            paired_loss,paired_updates=fit_paired_advantage(learner,opt,pairs+replay,spec,brng)
            pcost,peps=setup_steps,setup_episodes;setup_steps=setup_episodes=0;decisions=[]
            for k in range(3):
                role=propose(candidate,learner,inc,batch,k,spec,rng)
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
            diag['optimizer_steps']+=spec['continuation_passes']+paired_updates
            diag.update(epoch=epoch,batch=batch,steps=steps,imagined_steps=imagined,branch_steps=cost,
                        model_policy_steps=simulated_steps,model_option_steps=scost,paired_steps=paired_cost,
                        model_portfolio_steps=pcost,model_episodes=len(srows)+len(local)+peps,portfolio_episodes=peps,
                        matched_terminal_branches=2*spec['label_draws']*len(pairs),matched_value_loss=paired_loss,
                        option_teacher_loss=teach_loss,option_policy_loss=option_pg,queries=len(pairs),
                        nonzero_pairs=sum(abs(p[3])>1e-6 for p in pairs),temperature=temp,epsilon=eps,
                        replayed_real_steps=sum(r['replayed_steps'] for r in rows),elite_completed=bank[0]['completed'],
                        incumbent_orders=current['anchor'],incumbent_model_eta=np.mean(current['model']),
                        accepted_policies=accepted,episode_eta=np.mean([r['eta'] for r in rows]),
                        seconds=elapsed+time.monotonic()-started)
            atomic_json(run/'batches'/f'{batch:04}.json',dict(rows=rows,update=diag,proposals=decisions,
                        paired_return_contrasts=[dict(orders=p[3],nonzero_share=p[4]) for p in pairs],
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
