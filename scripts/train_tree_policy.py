"""Train a population-tested tree policy with actual, complete scheduling episodes."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import time

from _bootstrap import ROOT
import numpy as np
import psutil
import torch

from agent.tree_dispatch import TreeActorCritic,pack_tree
from configs.experiment import config,environment_config
from data.generator import load_instance_csv
from dispatch_experience_tree import ExperienceTree,tree_episode
from query_learning import CounterfactualCorpus,Protection
from result.provenance import source_hash
from result.storage import atomic_json,atomic_torch_save,digest,object_hash,run_lock,state_hash,write_csv
from train_drl_epochs import ANCHOR,CASE,learning_batch,light,read,round_path
from tree_policy_learning import BackupData,PublicMenus,WholeShopPortfolio,closest_witness,improve,portfolio_utility,project


def freeze(number):
    spec=read(ROOT/f'configs/drl_rounds/r{number:02}.json');root=round_path(number)
    if spec['round']!=number or spec['epochs']!=1500 or spec['epochs']!=config()['instance_study']['epochs']:
        raise ValueError('Expected the formal fixed-instance epoch budget')
    files=read(round_path(11)/'freeze.json')['files'].copy()
    for f in [*spec['additional_sources'],f'configs/drl_rounds/r{number:02}.json']:files[f]=digest(ROOT/f)
    tag=dict(spec=spec,files=files,seeds=[1,2,3],environment=source_hash(),training_case=digest(ANCHOR))
    with run_lock(root):
        if (root/'freeze.json').is_file() and read(root/'freeze.json')!=tag:raise ValueError('The candidate already has different inputs')
        for name,h in files.items():
            target=root/'source'/name
            if digest(ROOT/name)!=h or (target.exists() and digest(target)!=h):raise ValueError(f'Changed frozen input {name}')
            if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/name).read_bytes())
        atomic_json(root/'freeze.json',tag)
    return tag


def retain_witness(bank,row,path,limit):
    trace=object_hash(row['actions'])
    if trace not in bank:bank[trace]=dict(reward=row['completed'],cost=row['deviations'],trace=trace,path=path,actions=row['actions'])
    best=sorted(bank.values(),key=lambda r:(-r['reward'],r['cost'],len(r['actions']),r['trace']))[:limit]
    bank.clear();bank.update((r['trace'],r) for r in best)


def seal_tree(run,ident,model,seed,steps,auxiliary):
    epochs=[];updates=[];files=['training_population.json','checkpoint_last.pt','checkpoint_initial.pt']
    for f in sorted((run/'batches').glob('*.json')):
        block=read(f);epochs.extend({k:v for k,v in row.items() if k!='actions'} for row in block['rows'])
        updates.append(block['update']);files.append(f.relative_to(run).as_posix())
    if [r['epoch'] for r in epochs]!=list(range(1,1501)) or sum(r['steps'] for r in epochs)!=steps:
        raise ValueError('Cannot release an incomplete training history')
    write_csv(run/'epochs.csv',epochs);write_csv(run/'updates.csv',updates)
    atomic_torch_save(light(model,seed,1500,ident),run/'checkpoint_final.pt')
    process=psutil.Process();mem=process.memory_info();cpu=process.cpu_times()
    atomic_json(run/'resource_final.json',dict(seed=seed,pid=process.pid,process_started=process.create_time(),
        sealed_at=time.time(),cpu_seconds=cpu.user+cpu.system,torch_threads=torch.get_num_threads(),
        peak_working_set_bytes=getattr(mem,'peak_wset',mem.rss),working_set_bytes=mem.rss,
        resume_checkpoint_bytes=(run/'checkpoint_last.pt').stat().st_size,final_checkpoint_bytes=(run/'checkpoint_final.pt').stat().st_size,
        scope='The process which sealed this seed, including its own initialization, generated training shops and real epochs.'))
    files+=['epochs.csv','updates.csv','checkpoint_final.pt','resource_final.json']
    atomic_json(run/'complete.json',dict(identity=object_hash(ident),seed=seed,epoch=1500,steps=steps,
                imagined_steps=auxiliary,optimizer_steps=sum(r['optimizer_steps'] for r in updates),
                seconds=updates[-1]['seconds'],files={f:digest(run/f) for f in files}))


def train(number,seed,qa_root=None,stop_at=None):
    root=Path(qa_root) if qa_root is not None else round_path(number)
    ident=read(root/'freeze.json');spec=ident['spec'];run=root/f'seed{seed}'
    if (seed not in ident['seeds'] or digest(ANCHOR)!=ident['training_case'] or source_hash()!=ident['environment']
            or (qa_root is None and any(digest(ROOT/n)!=h for n,h in ident['files'].items()))):
        raise ValueError('Training input identities differ')
    with run_lock(run):
        if (run/'complete.json').exists():
            proof=read(run/'complete.json')
            if proof['identity']!=object_hash(ident) or any(digest(run/k)!=v for k,v in proof['files'].items()):
                raise ValueError('Damaged previously completed training job')
            return
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
        rng=np.random.default_rng(np.random.SeedSequence([16723817,seed]));cfg=environment_config(config())
        fixed=load_instance_csv(ANCHOR,tier='training',instance_id=CASE);pool=PublicMenus(spec);tree=ExperienceTree()
        incumbent=TreeActorCritic(spec).eval();last=run/'checkpoint_last.pt';started=time.monotonic()
        if not last.exists():atomic_torch_save(light(incumbent,seed,0,ident),run/'checkpoint_initial.pt')
        original=CounterfactualCorpus();qfit=original.pretrain(incumbent,spec);backfit=BackupData().fit(incumbent,seed,spec)
        geometry=Protection(incumbent,original,spec);learner=deepcopy(incumbent)
        optimizer=torch.optim.Adam([p for p in learner.parameters() if p.requires_grad],lr=spec['learning_rate'])
        portfolio=WholeShopPortfolio(spec,seed,cfg);steps=elapsed=batch=epoch=accepted=aux=work=0
        current=None;bank={};retained_utility=0.
        if last.is_file():
            cp=torch.load(last,map_location='cpu',weights_only=False)
            if cp['identity']!=object_hash(ident) or cp['seed']!=seed:raise ValueError('Incompatible recovery checkpoint')
            incumbent.load_state_dict(cp['model']);learner.load_state_dict(cp['learner']);optimizer.load_state_dict(cp['optimizer'])
            epoch,batch,steps,aux,work,elapsed,accepted,tree,bank,current,retained_utility=[cp[k] for k in
                ('epoch','batch','steps','aux','work','seconds','accepted','tree','bank','current','utility')]
            portfolio.retain(incumbent,portfolio.evaluate(incumbent))
            if portfolio.summarize(portfolio.retained)!=cp['portfolio']:raise ValueError('Recovered portfolio failed exact whole-shop replay')
            atomic_json(run/f'recovery_at_{epoch:04}.json',dict(epoch=epoch,portfolio_replay_steps=portfolio.actual_steps,
                training_checkpoint=digest(last),replayed_portfolio=object_hash(cp['portfolio'])))
            start_eta=np.asarray(cp['start_eta']);portfolio.actual_steps=0;portfolio.reused=cp['reused']
            for store in portfolio.menus:store.native_work=0
            rng.bit_generator.state=cp['rng'];torch.set_rng_state(cp['torch_rng'])
        else:
            portfolio.retain(incumbent,portfolio.evaluate(incumbent));start_eta=np.asarray([x['eta'] for x in portfolio.retained])
            atomic_json(run/'training_population.json',dict(first_adviser=qfit,second_adviser=backfit,
                shops=[dict(orders=s.order_count,catalog=object_hash(s.proc_times),stream=object_hash([s.order_product,s.arrival_times,s.due_dates])) for s in portfolio.shops],
                initial=portfolio.summarize(portfolio.retained)))
        while epoch<spec['epochs'] and (stop_at is None or batch<stop_at):
            tick=time.monotonic();rows=[];traces=[];proposals=[];seen={};learner_seen={};before=state_hash(incumbent.state_dict())
            temp=1.22-.48*epoch/spec['epochs'];eps=.095-.065*epoch/spec['epochs']
            def execute(policy,cache,mode,role,elite=(),trace=None):
                row,path=tree_episode(policy,fixed,cfg,pool,tree,rng,cache,mode,elite,packer=pack_tree,ppo_trace=trace,
                                      temperature=temp,epsilon=eps,role=role)
                rows.append(row);retain_witness(bank,row,path,spec['witnesses']);return row
            for _ in range(3):
                trace=[];execute(learner,learner_seen,'ppo','on_policy_ppo',trace=trace);traces.append(trace)
            for mode in ('explore','prefix','explore','prefix','best'):
                top=next(iter(bank.values()))['reward'];elite=[v for v in bank.values() if v['reward']>=top-1]
                own=elite[int(rng.integers(len(elite)))]['actions']
                execute(incumbent,seen,mode,'tree_'+mode,own)
            reference=execute(incumbent,seen,'greedy','greedy_reference')
            if current is not None and current!=reference['completed']:raise ValueError('Retained fixed-case action policy changed')
            current=reference['completed'];witness,witness_changes,witness_margin=closest_witness(incumbent,bank)
            peer,challenge=portfolio.challenge(incumbent,(batch*7+seed-1)%len(portfolio.shops),rng)
            metrics=improve(learner,optimizer,learning_batch(traces,[r['completed'] for r in rows[:3]],spec),
                            witness['path'],peer,spec,rng,temp,eps)
            for j,role in enumerate(('persistent_ppo','tree_projection','ppo_tree_projection')):
                candidate=deepcopy(incumbent if j==1 else learner)
                projection=project(candidate,witness['path'],geometry,spec) if j else None
                row=execute(candidate,{},'greedy',role);old=current;hit=False;tested=None;utility=None;reason='fixed return fell'
                if row['completed']>=current:
                    tested=portfolio.evaluate(candidate);utility=portfolio_utility(tested,start_eta)
                    hit=((row['completed']>current and utility>=-spec['fixed_gain_allowance'])
                         or (row['completed']==current and utility>retained_utility+1e-10))
                    reason='whole-shop returns' if hit else 'insufficient population gain'
                if hit:
                    incumbent.load_state_dict(candidate.state_dict());current=row['completed'];retained_utility=utility
                    portfolio.retain(incumbent,tested);accepted+=1
                proposals.append(dict(role=role,observed=row['completed'],previous=old,accepted=hit,reason=reason,retained=current,
                    utility=utility,retained_utility=retained_utility,portfolio=portfolio.summarize(tested) if tested is not None else None,
                    candidate_sha=state_hash(candidate.state_dict()),retained_sha=state_hash(incumbent.state_dict()),
                    witness=witness['trace'] if j else None,witness_orders=witness['reward'] if j else None,projection=projection))
            for row in rows:epoch+=1;row['epoch']=epoch;steps+=row['steps']
            elapsed+=time.monotonic()-tick;batch+=1
            if batch==1:
                elapsed+=tick-started;metrics['optimizer_steps']+=qfit['optimizer_steps']+backfit['optimizer_steps']
            auxiliary=aux+portfolio.actual_steps;native=work+pool.native_work+sum(m.native_work for m in portfolio.menus)
            update=dict(**metrics,epoch=epoch,batch=batch,steps=steps,imagined_steps=auxiliary,seconds=elapsed,starting_sha=before,
                        incumbent_orders=current,accepted_policies=accepted,tree_nodes=len(tree.nodes),tree_joins=tree.joins,
                        observed_tree_episodes=tree.rollouts,witness_orders=witness['reward'],witness_current_changes=witness_changes,
                        witness_logit_gap=witness_margin,portfolio_utility=retained_utility,
                        extra_whole_shop_steps=auxiliary,unchanged_population_paths=portfolio.reused,native_steps=native)
            atomic_json(run/'batches'/f'{batch:04}.json',dict(rows=rows,update=update,challenge=challenge,proposals=proposals))
            atomic_torch_save(dict(identity=object_hash(ident),seed=seed,model=incumbent.state_dict(),learner=learner.state_dict(),
                optimizer=optimizer.state_dict(),epoch=epoch,batch=batch,steps=steps,aux=auxiliary,work=native,seconds=elapsed,
                accepted=accepted,tree=tree,bank=bank,current=current,utility=retained_utility,start_eta=start_eta,
                portfolio=portfolio.summarize(portfolio.retained),reused=portfolio.reused,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state()),last)
            atomic_json(run/'progress.json',dict(epoch=epoch,batch=batch,steps=steps,incumbent=current,observed_best=witness['reward'],
                portfolio_gain=retained_utility,accepted=accepted,tree_nodes=len(tree.nodes),seconds=elapsed,pid=os.getpid()))
            if batch%10==0:print(f'Round {number}, seed {seed}, epoch {epoch}, retained {current}, tree {witness["reward"]}, training population {retained_utility:+.5f}',flush=True)
        if epoch==spec['epochs']:seal_tree(run,ident,incumbent,seed,steps,aux+portfolio.actual_steps)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('freeze','train'))
    p.add_argument('--round',type=int,default=12);p.add_argument('--seed',type=int,choices=(1,2,3),default=1);a=p.parse_args()
    freeze(a.round) if a.mode=='freeze' else train(a.round,a.seed)
