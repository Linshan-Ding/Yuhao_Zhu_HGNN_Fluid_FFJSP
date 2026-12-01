"""Train constrained dispatch interventions with independent, closed-loop return targets."""
import argparse
from copy import deepcopy
import time

from _bootstrap import ROOT
import numpy as np
import torch

from agent.intervention_actor import InterventionActor
from configs.experiment import config,environment_config
from data.generator import load_instance_csv
from fit_recourse_epochs import update
from fit_search_epochs import seal
from intervention_learning import (PublicFrames,TrainingPortfolio,by_shop,independent_update,
                                   on_policy_pairs,propose,sample_corpus,training_shop)
from result.provenance import source_hash
from result.storage import atomic_json,atomic_torch_save,digest,object_hash,run_lock,state_hash
from train_drl_epochs import ANCHOR,CASE,PROTOCOL,learning_batch,light,read,rollout,round_path
from train_neural_planning import choose,merge_experience,real_episodes
from train_option_iteration import add_elite,greedy


def freeze(n):
    spec=read(ROOT/f'configs/drl_rounds/r{n:02}.json');base=round_path(n)
    if spec['epochs']!=config()['instance_study']['epochs'] or spec['round']!=n or spec['portfolio_worlds']!=18:
        raise ValueError('Invalid intervention study design')
    previous=read(round_path(8)/'freeze.json')
    files={f:h for f,h in previous['files'].items() if f!='configs/drl_rounds/r08.json'}
    extra=[f'configs/drl_rounds/r{n:02}.json','configs/drl_rounds/r07.json','configs/drl_rounds/r08.json',
           'agent/closed_return.py','agent/closed_return_kernel.cpp',
           'agent/intervention_frame.py','agent/intervention_actor.py','scripts/intervention_learning.py',
           'scripts/build_closed_corpus.py','scripts/train_intervention_policy.py','docs/drl-epoch-pilot/closed-return-check.md']
    extra.extend(p.relative_to(ROOT).as_posix() for p in (ROOT/'configs/drl_rounds/assets').glob('*') if p.is_file())
    if not any(f.endswith('.npz') for f in extra):
        raise ValueError('The independent synthetic training asset is missing')
    files.update({f:digest(ROOT/f) for f in extra})
    ident=dict(spec=spec,files=files,seeds=[1,2,3],environment=source_hash(),training_case=digest(ANCHOR))
    with run_lock(base):
        marker=base/'freeze.json'
        if marker.exists() and read(marker)!=ident:
            raise ValueError('Different intervention learner already occupies this round')
        for name,h in files.items():
            if digest(ROOT/name)!=h:
                raise ValueError(f'Frozen dependency changed: {name}')
            copy=base/'source'/name
            if copy.exists() and digest(copy)!=h:
                raise ValueError(f'Archived source differs: {name}')
            if not copy.exists():
                copy.parent.mkdir(parents=True,exist_ok=True);copy.write_bytes((ROOT/name).read_bytes())
        atomic_json(marker,ident)
    return ident


def model_experience(model,spec,cfg,batch,temp,epsilon,rng):
    packs=[];states=[];rows=[];metadata=[]
    for k in range(spec['model_shops_per_batch']):
        index=batch*spec['model_shops_per_batch']+k
        shop=training_shop(rng,index);frames=PublicFrames(spec)
        traces,part=rollout(model,frames,shop,cfg,spec['model_episodes'],temp,epsilon,rng)
        scores=[r['completed'] for r in part];packs.append(learning_batch(traces,scores,spec))
        states.extend(frames.states.values());rows.extend(part)
        metadata.append(dict(orders=shop.order_count,catalog=object_hash(shop.proc_times),completed=scores))
    return ([f for pack in packs for f in pack[0]],
            *(torch.cat([pack[i] for pack in packs]) for i in range(1,5))),states,rows,metadata


def train(n,seed):
    from agent.intervention_frame import corpus_frames
    root=round_path(n);ident=read(root/'freeze.json');spec=ident['spec'];run=root/f'seed{seed}'
    if (seed not in ident['seeds'] or source_hash()!=ident['environment'] or digest(ANCHOR)!=ident['training_case']
            or any(digest(ROOT/f)!=h for f,h in ident['files'].items())):
        raise ValueError('Frozen sources, training evidence or configuration changed')
    with run_lock(run):
        if (run/'complete.json').is_file():
            complete=read(run/'complete.json')
            if complete['identity']!=object_hash(ident) or any(digest(run/f)!=v for f,v in complete['files'].items()):
                raise ValueError('Completed intervention history changed')
            return
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
        rng=np.random.default_rng(np.random.SeedSequence([seed,20261127]))
        brng=np.random.default_rng(np.random.SeedSequence([seed,20261127,n]))
        corpus=by_shop(corpus_frames(split='train',swap=True))
        learner=InterventionActor(spec);inc=deepcopy(learner);proposal=deepcopy(learner)
        opt=torch.optim.Adam(learner.parameters(),lr=spec['learning_rate'])
        cfg=environment_config(config());fixed=load_instance_csv(ANCHOR,tier='train',instance_id=CASE)
        portfolio=TrainingPortfolio(seed,spec,cfg);fixed_frames=PublicFrames(spec)
        last=run/'checkpoint_last.pt';epoch=batch=steps=imagined=accepted=0;elapsed=0.
        bank=[];memory=[];trust=[];current=None;setup_steps=setup_episodes=0
        if last.is_file():
            cp=torch.load(last,weights_only=False,map_location='cpu')
            if cp['identity']!=object_hash(ident) or cp['seed']!=seed:
                raise ValueError('Incompatible recovery checkpoint')
            inc.load_state_dict(cp['model']);learner.load_state_dict(cp['learner']);opt.load_state_dict(cp['optimizer'])
            rng.bit_generator.state=cp['rng'];brng.bit_generator.state=cp['branch_rng'];torch.set_rng_state(cp['torch_rng'])
            epoch,batch,steps,imagined,elapsed,bank,memory,trust,current,accepted,portfolio.reference,portfolio.monitors=(
                cp[k] for k in ('epoch','batch_no','steps','imagined','seconds','elites','memory','trust','incumbent',
                                 'accepted','reference','monitors'))
        else:
            atomic_torch_save(light(inc,seed,0,ident),run/'checkpoint_initial.pt')
            setup_steps=portfolio.initial_reference();setup_episodes=len(portfolio.reference)
            atomic_json(run/'model_portfolio.json',dict(worlds=[dict(orders=w.order_count,catalog=object_hash(w.proc_times),
                arrivals=object_hash(w.arrival_times),deadlines=object_hash(w.due_dates)) for w in portfolio.cases],
                search_returns=portfolio.reference,training_corpus_groups=len(corpus)))
        started=time.monotonic()
        while epoch<spec['epochs']:
            count=spec['episodes_per_batch'];frac=epoch/(spec['epochs']-count)
            temp=(1-frac)*spec['temperature_start']+frac*spec['temperature_end']
            eps=(1-frac)*spec['epsilon_start']+frac*spec['epsilon_end']
            fixed_frames.states.clear()
            trajectories,rows,examples=real_episodes(learner,fixed_frames,fixed,cfg,count-3,temp,eps,rng,bank,spec)
            for i,(row,ex) in enumerate(zip(rows,examples,strict=True)):
                row.update(epoch=epoch+i+1,role='exploratory_ppo');add_elite(bank,row,ex,row['epoch'],rng,spec['elite_bank'])
            elite=bank[int(rng.integers(len(bank)))];elite={**elite,'frames':[fixed_frames(s) for s in elite['states']]}
            synth,states,generated,worlds=model_experience(learner,spec,cfg,batch,temp,eps,brng)
            pairs,costs=on_policy_pairs(list(fixed_frames.states.values()),states,spec,brng)
            offline=sample_corpus(corpus,brng,spec['corpus_pairs'])
            replay=choose(memory,spec['query_replay'],brng);memory=(memory+pairs)[-400:]
            trust=(trust+[f for _,f in choose(states,16,brng)])[-1400:]
            anchors=choose(trust,80,brng)
            real=learning_batch(trajectories,[r['completed'] for r in rows],spec)
            data=merge_experience(real,synth,spec['synthetic_weight'],brng)
            diag=update(learner,opt,data,elite,pairs+replay+offline[:16],spec,rng,temp,eps,frac)
            post_loss,post_steps=independent_update(learner,opt,pairs+replay+offline,spec)
            modification_rate=learner.adjust_price(anchors)
            decisions=[];pcost,peps=setup_steps,setup_episodes;setup_steps=setup_episodes=0
            proposal_updates=0
            for k in range(3):
                role,num_steps=propose(proposal,learner,inc,batch,k,elite,anchors,spec,rng);proposal_updates+=num_steps
                outcome,ex=greedy(proposal,fixed,cfg,fixed_frames,True)
                outcome.update(epoch=epoch+len(rows)+1,role=role);rows.append(outcome)
                add_elite(bank,outcome,ex,outcome['epoch'],rng,spec['elite_bank'])
                ok,choice,steps_used,ep,reason=portfolio.compare(inc,proposal,current,outcome['completed'],batch,k,brng)
                pcost+=steps_used;peps+=ep
                if ok:
                    inc.load_state_dict(proposal.state_dict());current=choice;accepted+=1
                decisions.append(dict(role=role,anchor=outcome['completed'],accepted=ok,reason=reason,
                                      incumbent=current,network_sha=state_hash(inc.state_dict())))
            batch+=1;epoch+=count;steps+=sum(r['steps'] for r in rows)
            synthetic_steps=sum(r['steps'] for r in generated);spent=synthetic_steps+pcost+costs['outer'];imagined+=spent
            diag['optimizer_steps']+=post_steps+proposal_updates
            diag.update(epoch=epoch,batch=batch,steps=steps,imagined_steps=imagined,branch_steps=spent,
                        model_policy_steps=synthetic_steps,model_episodes=len(generated)+peps,model_portfolio_steps=pcost,
                        portfolio_episodes=peps,paired_steps=costs['outer'],paired_logical_steps=costs['logical'],
                        teacher_planning_steps=costs['inner'],matched_terminal_branches=costs['branches'],
                        matched_value_loss=post_loss,queries=len(pairs),nonzero_pairs=sum(abs(p[3])>1e-8 for p in pairs),
                        offline_queries=len(offline),learner_intervention_rate=modification_rate,learner_price=float(learner.price),
                        incumbent_intervention_rate=current['frequency'],temperature=temp,epsilon=eps,
                        proposal_optimizer_steps=proposal_updates,replayed_real_steps=sum(r['replayed_steps'] for r in rows),
                        elite_completed=bank[0]['completed'],incumbent_orders=current['anchor'],
                        incumbent_model_eta=np.mean(current['model']),accepted_policies=accepted,
                        episode_eta=np.mean([r['eta'] for r in rows]),seconds=elapsed+time.monotonic()-started)
            atomic_json(run/'batches'/f'{batch:04}.json',dict(rows=rows,update=diag,proposals=decisions,
                        online_independent_contrasts=[dict(orders=p[3],active=p[4]) for p in pairs],model_worlds=worlds))
            cp=light(inc,seed,epoch,ident)
            cp.update(learner=learner.state_dict(),optimizer=opt.state_dict(),rng=rng.bit_generator.state,
                      branch_rng=brng.bit_generator.state,torch_rng=torch.get_rng_state(),batch_no=batch,steps=steps,
                      imagined=imagined,seconds=diag['seconds'],elites=bank,memory=memory,trust=trust,incumbent=current,
                      accepted=accepted,reference=portfolio.reference,monitors=portfolio.monitors)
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
    elif a.seed is None:p.error('Training requires a seed')
    else:train(a.round,a.seed)
