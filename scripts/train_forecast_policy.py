"""Train a deep finite-horizon dispatch policy with independent return targets and complete paired intervention episodes."""
import argparse
from copy import deepcopy
import os
import time

for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[variable]='1'
from _bootstrap import ROOT
import numpy as np
import torch

from agent.forecast_actor import ForecastActorCritic
from configs.experiment import config,environment_config
from data.generator import load_instance_csv
from fit_search_epochs import seal
from forecast_episodes import PublicFrames,exploratory,greedy,keep_elite,paired
from forecast_learning import (TrainingPortfolio,group_views,positive_contrasts,posterior_update,
                               ppo_update,sample_groups,training_shop)
from forecast_projection import fit_constraints
from result.provenance import source_hash
from result.storage import atomic_json,atomic_torch_save,digest,object_hash,run_lock,state_hash
from train_drl_epochs import ANCHOR,CASE,learning_batch,light,read,round_path
from train_neural_planning import choose,merge_experience


def freeze(n):
    cfg=f'configs/drl_rounds/r{n:02}.json';spec=read(ROOT/cfg);root=round_path(n)
    if (spec['round']!=n or spec['epochs']!=config()['instance_study']['epochs']
            or spec['episodes_per_batch']!=12 or spec['portfolio_worlds']%18):
        raise ValueError('Invalid complete-episode design')
    files=read(round_path(n-1)/'freeze.json')['files'].copy()
    extra=[cfg,'agent/forecast_actor.py','agent/forecast_value.py','agent/forecast_value_kernel.cpp',
           'scripts/forecast_episodes.py','scripts/forecast_learning.py','scripts/forecast_projection.py',
           'scripts/train_forecast_policy.py','scripts/build_forecast_corpus.py',
           'configs/drl_rounds/assets/r10_forecast_train.npz','configs/drl_rounds/assets/r10_forecast_train.json',
           'docs/drl-epoch-pilot/attainable-return-check.md']
    for name in extra:files[name]=digest(ROOT/name)
    identity=dict(spec=spec,files=files,seeds=[1,2,3],environment=source_hash(),training_case=digest(ANCHOR))
    with run_lock(root):
        marker=root/'freeze.json'
        if marker.exists() and read(marker)!=identity:raise ValueError('This study round already has a different identity')
        for name,h in files.items():
            if digest(ROOT/name)!=h:raise ValueError(f'Frozen training dependency changed: {name}')
            out=root/'source'/name
            if out.exists() and digest(out)!=h:raise ValueError(f'Archived file changed: {name}')
            if not out.exists():out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes((ROOT/name).read_bytes())
        atomic_json(marker,identity)
    return identity


def model_experience(model,batch,cfg,spec,temp,eps,rng):
    packs=[];rows=[];worlds=[];probes=[];points=[]
    for j in range(2):
        index=2*batch+j
        inst=training_shop(rng,index);pool=PublicFrames(spec)
        traces,sampled,examples=exploratory(model,inst,cfg,pool,2,temp,eps,rng)
        packs.append(learning_batch(traces,[r['completed'] for r in sampled],spec))
        points.extend(f for ep in examples for f,_ in ep)
        pair,_,record=paired(model,inst,cfg,pool,rng)
        if record is not None:probes.append(record)
        rows.extend(sampled+pair)
        worlds.append(dict(orders=inst.order_count,catalog=object_hash(inst.proc_times),
                           arrivals=object_hash(inst.arrival_times),completed=[r['completed'] for r in sampled+pair],
                           steps=[r['steps'] for r in sampled+pair],
                           intervention=None if record is None else int(record[3]),
                           common_prefix_steps=pair[0].get('paired_step'),trace_sha=[object_hash(r['actions']) for r in sampled+pair]))
    data=([f for pack in packs for f in pack[0]],*(torch.cat([v[i] for v in packs]) for i in range(1,5)))
    return data,rows,probes,points,worlds


def proposal(candidate,k,batch,learner,inc,elite,corpus,model_pairs,fixed_pairs,background,spec,rng):
    warm=batch<spec['posterior_batches']
    source=learner if warm or k==0 or (k==2 and batch%2==0) else inc
    if batch==0 and k==0:source=inc
    candidate.load_state_dict(source.state_dict())
    provenance=dict(start_policy='retained' if source is inc else 'ppo_learner',start_sha=state_hash(source.state_dict()))
    if k==0:
        return ('initial_greedy' if batch==0 else 'gradient_proposal'),provenance
    extra=positive_contrasts(choose(model_pairs,5,rng))
    for view in sample_groups(corpus,8,rng):
        ids=np.asarray(view.positions);anchor=int(np.flatnonzero(view.frame[:,51]>.5)[0])
        for a,y in zip(ids,view.causal,strict=True):
            mean=float(np.mean(y));sign=np.sign(mean)
            if a!=anchor and abs(mean)>=.5 and np.count_nonzero(sign*y<0)<=1:
                extra.append((view.frame,int(a) if mean>0 else anchor,anchor if mean>0 else int(a),abs(mean)))
                break
    if k==1:
        recent=positive_contrasts(choose(fixed_pairs,5,rng))
        guards=elite['example'] if batch%3==0 else []
        evidence=fit_constraints(candidate,guards,recent+extra,background,spec)
        return 'paired_natural_update',{**provenance,**evidence}
    if batch%3==2:
        extra=[]
    evidence=fit_constraints(candidate,elite['example'],extra,background,spec)
    return 'trajectory_natural_update',{**provenance,**evidence}


def train(n,seed):
    from agent.forecast_value import forecast_views
    ident=read(round_path(n)/'freeze.json');spec=ident['spec'];run=round_path(n)/f'seed{seed}'
    if (seed not in ident['seeds'] or source_hash()!=ident['environment'] or digest(ANCHOR)!=ident['training_case']
            or any(digest(ROOT/f)!=h for f,h in ident['files'].items())):
        raise ValueError('Frozen learner, data or simulator identity changed')
    with run_lock(run):
        complete=run/'complete.json'
        if complete.exists():
            marker=read(complete)
            if marker['identity']!=object_hash(ident) or any(digest(run/f)!=h for f,h in marker['files'].items()):
                raise ValueError('Completed training evidence changed')
            return
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
        rng=np.random.default_rng(np.random.SeedSequence([753189,seed,n]))
        model_rng=np.random.default_rng(np.random.SeedSequence([153971,seed,n]))
        posterior_rng=np.random.default_rng(np.random.SeedSequence([753427,seed,n]))
        learner=ForecastActorCritic(spec);inc=deepcopy(learner);candidate=deepcopy(learner)
        posterior_parameters=[p for obj in (learner.embed,learner.attention,learner.posterior) for p in obj.parameters()]
        opt_post=torch.optim.AdamW(posterior_parameters,lr=.001,weight_decay=.002)
        actor_parameters=[p for obj in (learner.policy_embed,learner.ppo,learner.critic) for p in obj.parameters()]
        opt=torch.optim.Adam(actor_parameters,lr=spec['learning_rate'])
        corpus=group_views(forecast_views(reverse=True))
        if len(corpus)!=288:raise ValueError('The attainable-return fitter needs precisely the assigned 288 training shops')
        cfg=environment_config(config());inst=load_instance_csv(ANCHOR,tier='train',instance_id=CASE)
        pool=PublicFrames(spec);portfolio=TrainingPortfolio(seed,spec,cfg);last=run/'checkpoint_last.pt'
        epoch=batch=steps=imagined=accepted=0;elapsed=0.;bank=[];model_memory=[];fixed_memory=[];trust=[]
        current=None;setup=setup_eps=0
        if last.exists():
            cp=torch.load(last,weights_only=False,map_location='cpu')
            if cp['seed']!=seed or cp['identity']!=object_hash(ident):raise ValueError('Incompatible optimizer checkpoint')
            learner.load_state_dict(cp['learner']);inc.load_state_dict(cp['model'])
            opt.load_state_dict(cp['optimizer']);opt_post.load_state_dict(cp['posterior_optimizer'])
            rng.bit_generator.state=cp['rng'];model_rng.bit_generator.state=cp['model_rng']
            posterior_rng.bit_generator.state=cp['posterior_rng'];torch.set_rng_state(cp['torch_rng'])
            epoch,batch,steps,imagined,accepted,elapsed,bank,model_memory,fixed_memory,trust,current,portfolio.reference=(
                cp[k] for k in ('epoch','batch_no','steps','imagined','accepted','seconds','elites','model_memory',
                                'fixed_memory','trust','incumbent','reference'))
        else:
            atomic_torch_save(light(inc,seed,0,ident),run/'checkpoint_initial.pt')
            setup=portfolio.initial_reference();setup_eps=len(portfolio.reference)
            atomic_json(run/'model_portfolio.json',dict(search_returns=portfolio.reference,training_shops=len(corpus),
                worlds=[dict(orders=w.order_count,catalog=object_hash(w.proc_times),arrivals=object_hash(w.arrival_times),
                              deadlines=object_hash(w.due_dates)) for w in portfolio.cases]))
        start=time.monotonic()
        while epoch<spec['epochs']:
            warm=batch<spec['posterior_batches']
            # Once the transferable representation is fixed, every PPO batch starts
            # on the last deployed policy, including the accepted projected readout.
            # A previous proposal's Adam moments do not apply to a rejected step.
            if not warm:
                learner.load_state_dict(inc.state_dict())
                opt.state.clear()
            behavior_identity=state_hash(learner.state_dict())
            frac=epoch/(spec['epochs']-12);temp=(1-frac)*spec['temperature_start']+frac*spec['temperature_end']
            eps=(1-frac)*spec['epsilon_start']+frac*spec['epsilon_end']
            prefixes=[]
            if bank:
                for _ in range(2):
                    source=bank[int(rng.integers(len(bank)))]['raw'];cap=max(2,int(.85*len(source)))
                    prefixes.append(source[:int(rng.integers(1,cap))])
            traces,rows,examples=exploratory(learner,inst,cfg,pool,7,temp,eps,rng,prefixes)
            real=learning_batch(traces,[r['completed'] for r in rows],spec)
            paired_rows,paired_examples,real_pair=paired(inc,inst,cfg,pool,rng)
            rows.extend(paired_rows);examples.extend(paired_examples)
            for k,(row,ex) in enumerate(zip(rows,examples,strict=True)):
                row['epoch']=epoch+k+1;keep_elite(bank,row,ex,rng,spec['real_elites'])
            if real_pair is not None and real_pair[3]:
                fixed_memory=(fixed_memory+[real_pair])[-120:]
            synthetic,synth_rows,model_pairs,model_frames,worlds=model_experience(learner,batch,cfg,spec,temp,eps,model_rng)
            model_memory=(model_memory+[r for r in model_pairs if r[3]])[-500:]
            trust=(trust+choose(model_frames,24,model_rng))[-850:]
            background=[v.frame for v in sample_groups(corpus,spec['projection_background']//2,model_rng)]
            background+=choose(trust,spec['projection_background']-len(background),model_rng)
            merged=merge_experience(real,synthetic,spec['synthetic_weight'],rng)
            contrasts=([real_pair] if real_pair else [])+model_pairs+choose(model_memory,14,model_rng)+choose(fixed_memory,6,rng)
            diag=ppo_update(learner,opt,merged,contrasts,spec,temp,eps,rng,frac)
            postloss,poststeps=posterior_update(learner,opt_post,corpus,posterior_rng,spec,batch)
            decisions=[]
            if warm:current=None
            pcost=setup;peps=setup_eps;setup=setup_eps=0
            for k in range(3):
                elite=bank[int(rng.integers(len(bank)))]
                role,projection=proposal(candidate,k,batch,learner,inc,elite,corpus,model_memory,fixed_memory,background,spec,rng)
                row,ex,_=greedy(candidate,inst,cfg,pool,role);row['epoch']=epoch+len(rows)+1;rows.append(row)
                if k==2 or (k==1 and batch%3==0):
                    projection.update(witness_epoch=elite['epoch'],witness_orders=elite['completed'],
                                      witness_actions_sha=object_hash(elite['raw']),witness_replayed=row['actions']==elite['raw'])
                keep_elite(bank,row,ex,rng,spec['real_elites'])
                ok,choice,cost,extra,reason,comparison=portfolio.compare(inc,candidate,current,row['completed'],batch,k,model_rng)
                pcost+=cost;peps+=extra
                if ok:inc.load_state_dict(candidate.state_dict());current=choice;accepted+=1
                decisions.append(dict(role=role,anchor=row['completed'],accepted=ok,reason=reason,incumbent=current,
                    warm=warm,projection=projection,comparison=comparison,candidate_sha=state_hash(candidate.state_dict()),
                    network_sha=state_hash(inc.state_dict())))
            epoch+=12;batch+=1;steps+=sum(r['steps'] for r in rows)
            synth_steps=sum(r['steps'] for r in synth_rows);spent=synth_steps+pcost;imagined+=spent
            diag['optimizer_steps']+=poststeps
            diag.update(epoch=epoch,batch=batch,steps=steps,imagined_steps=imagined,branch_steps=spent,
                model_policy_steps=synth_steps,model_portfolio_steps=pcost,model_episodes=len(synth_rows)+peps,
                portfolio_episodes=peps,posterior_loss=postloss,posterior_updates=poststeps,
                offline_queries=poststeps*spec['posterior_batchsize'],real_paired_probes=int(real_pair is not None),
                real_paired_gain=None if real_pair is None else real_pair[3],model_paired_probes=len(model_pairs),
                nonzero_model_probes=sum(r[3]!=0 for r in model_pairs),temperature=temp,epsilon=eps,
                replayed_real_steps=sum(r['replayed_steps'] for r in rows),elite_completed=bank[0]['completed'],
                incumbent_orders=current['anchor'],phase='learn_attainable_returns' if warm else 'fixed_representation',
                behavior_policy_sha=behavior_identity,ppo_moments_reset=not warm,
                incumbent_model_eta=None if current['model'] is None else float(np.mean(current['model'])),
                accepted_policies=accepted,episode_eta=float(np.mean([r['eta'] for r in rows])),
                seconds=elapsed+time.monotonic()-start)
            atomic_json(run/'batches'/f'{batch:04}.json',dict(rows=rows,update=diag,proposals=decisions,model_worlds=worlds))
            cp=light(inc,seed,epoch,ident);cp.update(learner=learner.state_dict(),optimizer=opt.state_dict(),
                posterior_optimizer=opt_post.state_dict(),rng=rng.bit_generator.state,model_rng=model_rng.bit_generator.state,
                posterior_rng=posterior_rng.bit_generator.state,torch_rng=torch.get_rng_state(),batch_no=batch,steps=steps,
                imagined=imagined,accepted=accepted,seconds=diag['seconds'],elites=bank,model_memory=model_memory,
                fixed_memory=fixed_memory,trust=trust,incumbent=current,reference=portfolio.reference)
            atomic_torch_save(cp,last);atomic_json(run/'progress.json',dict(epoch=epoch,batch=batch,steps=steps,
                imagined=imagined,elite=bank[0]['completed'],incumbent=current,accepted=accepted,seconds=diag['seconds']))
            if batch%10==0 or epoch==spec['epochs']:
                print(f'round={n} seed={seed} epoch={epoch} greedy={current["anchor"]} elapsed={diag["seconds"]:.1f}',flush=True)
        seal(run,ident,inc,seed,epoch,steps,imagined,batch)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('freeze','train'))
    p.add_argument('--round',type=int,required=True);p.add_argument('--seed',type=int,choices=(1,2,3));a=p.parse_args()
    if a.action=='freeze':print('Frozen identity:',object_hash(freeze(a.round)))
    elif a.seed is None:p.error('Training requires --seed')
    else:train(a.round,a.seed)
