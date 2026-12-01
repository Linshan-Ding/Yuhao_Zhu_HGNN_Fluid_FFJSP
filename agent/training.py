"""Resumable training with conservative crash accounting and immutable source archives.

Naming: `teacher` is the dispatching rule resolved before the study (configs.experiment.resolve_teacher) that supplies
demonstrations and the rule challenger of scenario queries; `frozen` is the periodically refreshed frozen copy of the
graph policy that continues both scenario branches; `target` is the DQN/DDQN target network.
"""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import json
import time
import numpy as np
import torch
from configs.experiment import identity, environment_config, uses_demo, uses_scenario
from data.online import sample
from data.benchmark import fixtures, instance_by_id
from environment.public import SchedulingEnv
from agent.observation import observe
from agent.rules import RulePolicy
from agent.model import Policy
from agent.preference import ScenarioEvaluator,PreferenceReplay
from agent.learning import on_policy,preference_update,q_update
from result.storage import atomic_torch_save,atomic_json
from result.provenance import source_hash, snapshot
from result.recording import Recorder

@dataclass
class DemonstrationDataset:
    observations: list
    actions: list
    steps: int=0

def evaluate(policy, instances, c, recorder=None, kind='evaluation'):
    from result.evaluation import evaluate_instances
    return evaluate_instances(policy, instances, c, recorder=recorder, kind=kind)


class TrainingInterrupted(RuntimeError):
    """Another job failed; this job stopped at a durable checkpoint boundary."""


def _train(c,run,seed,budget,data,holders,stop_requested=None):
    episode_limit=c['training'].get('episode_limit')
    if episode_limit is not None:
        if not c.get('instance') or budget is not None or isinstance(episode_limit,bool) or not isinstance(episode_limit,int) or episode_limit<1:
            raise ValueError('Episode stopping requires a fixed instance, positive integer episode_limit and no interaction budget')
    elif budget is None:
        raise ValueError('Interaction stopping requires a budget')
    ceiling=float('inf') if episode_limit is not None else budget
    run=Path(run);run.mkdir(parents=True,exist_ok=True);torch.set_num_threads(c['runtime']['threads'])
    if c['teacher']=='auto':raise ValueError('teacher must be resolved on the validation split before training (configs.experiment.resolve_teacher)')
    torch.manual_seed(seed);torch.use_deterministic_algorithms(True);sc=c['scenario']
    policy=Policy(c);optimizer=torch.optim.Adam(policy.parameters(),lr=c['training']['learning_rate'])
    demo_opt=torch.optim.Adam(policy.parameters(),lr=c['demonstration']['learning_rate'])
    target=deepcopy(policy).eval();frozen=deepcopy(policy).eval()
    irng=np.random.default_rng(np.random.SeedSequence([seed,11]));arng=np.random.default_rng(np.random.SeedSequence([seed,22]));ur=np.random.default_rng(np.random.SeedSequence([seed,33]))
    scenario=ScenarioEvaluator(c,np.random.SeedSequence([seed,44]));pref=PreferenceReplay(sc['replay_size'],sc['versions'])
    replay=deque(maxlen=c['classic']['replay_size']);demo=DemonstrationDataset([],[])
    demo_env=None;envs=[None]*c['training']['environments'];next_obs=[None]*len(envs)
    real=branch=lost=epoch=demo_epoch=q_steps=eval_steps=0;elapsed_offset=0.;next_eval=0;best=-1.
    labels=failed=usable=0;next_scenario=0;frozen_version=0;next_frozen=sc['frozen_interval'];demo_finished=not uses_demo(c['method'])
    cp=run/'checkpoint_last.pt';code=source_hash();fp=identity(c);ledger=run/'budget.json';log=run/'log.jsonl'
    # Single-instance study: every training episode and every monitor evaluation uses the same fixed instance.
    fixed=instance_by_id(c,data,c['instance']) if c.get('instance') else None
    history=[];monitor=[fixed] if fixed is not None else fixtures(c,data,'monitor');began=time.perf_counter();scenario_seconds=0.;best_checkpoint=None
    episodes=0;best_episode=-1.;finished=[];episode_history=[]
    recorder_state=None
    if cp.exists():
        s=torch.load(cp,weights_only=False,map_location='cpu')
        if (s['source_hash'],s['identity'],s['seed'])!=(code,fp,seed):raise ValueError('incompatible training resume')
        policy.load_state_dict(s['model']);optimizer.load_state_dict(s['optimizer']);demo_opt.load_state_dict(s['demo_optimizer'])
        target.load_state_dict(s['target']);frozen.load_state_dict(s['frozen_model'])
        real,branch,lost,epoch,demo_epoch,q_steps,eval_steps=[s[k] for k in ('real_steps','scenario_steps','lost_upper_bound','epoch','demo_epoch','q_steps','evaluation_steps')]
        epoch=s.get('update',epoch);episode_history=s.get('episode_history',[])
        irng.bit_generator.state=s['instance_rng'];arng.bit_generator.state=s['action_rng'];ur.bit_generator.state=s['update_rng'];torch.set_rng_state(s['torch_rng'])
        demo=s['demonstrations'];demo_finished=s['demo_finished'];demo_env=SchedulingEnv.from_state_dict(s['demo_environment']) if s['demo_environment'] else None
        envs=[SchedulingEnv.from_state_dict(e) if e else None for e in s['environments']];next_obs=s['next_observations']
        scenario.load_state_dict(s['scenario_state']);pref=s['preferences'];replay=s['replay'];elapsed_offset=s['elapsed_seconds']
        best=s['best'];next_eval=s['next_eval'];labels=s['labels'];failed=s['failed_labels'];usable=s['usable_labels'];next_scenario=s['next_scenario']
        best_checkpoint=s['best_checkpoint'];episodes=s['episodes'];best_episode=s['best_episode']
        frozen_version=s['frozen_version'];next_frozen=s['next_frozen'];history=s['history'];scenario_seconds=s['scenario_seconds']
        recorder_state=s['recorder']
        reserved=json.loads(ledger.read_text())['charged_upper_bound'] if ledger.exists() else s['steps']
        lost+=max(0,reserved-s['steps'])
        # Lightweight files can be published just before a crash, ahead of the durable state.
        for p in run.glob('checkpoint_*.pt'):
            point=p.stem.removeprefix('checkpoint_')
            if point.isdigit() and int(point)>s['steps']:
                p.rename(run/f'uncommitted_{time.time_ns()}_{p.name}')
        best_path=run/'checkpoint_best.pt'
        if best_path.exists():best_path.rename(run/f'uncommitted_{time.time_ns()}_{best_path.name}')
        if best_checkpoint is not None:atomic_torch_save(best_checkpoint,best_path)
        if log.exists():
            lines=log.read_text(encoding='utf-8').splitlines();keep=[x for x in lines if json.loads(x).get('update',json.loads(x)['epoch'])<=epoch]
            if len(keep)!=len(lines):
                (run/f'log_recovery_{time.time_ns()}.jsonl').write_text('\n'.join(lines)+'\n',encoding='utf-8');log.write_text('\n'.join(keep)+'\n',encoding='utf-8')
    else:
        import yaml
        (run/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False),encoding='utf-8')
        archive=snapshot(run,c)
        atomic_json(run/'manifest.json',dict(format='run-1',source_hash=code,identity=fp,seed=seed,config=c,
            archive_sha256=archive,torch=torch.__version__,numpy=np.__version__))
    recorder=Recorder(run/'raw',c,recorder_state);holders.append(recorder)
    scenario.recorder=recorder
    if demo_env is not None: demo_env.attach_recorder(recorder,demo_env._record_id,'demonstration')
    for e in envs:
        if e is not None: e.attach_recorder(recorder,e._record_id,'real')
    def make_env(kind):
        inst=deepcopy(fixed) if fixed is not None else sample(c,irng)
        return SchedulingEnv(inst,environment_config(c)).attach_recorder(recorder,kind=kind)

    def total():return real+branch+demo.steps+lost
    def pending():return episodes<episode_limit if episode_limit is not None else total()<budget
    def reserve(limit):atomic_json(ledger,dict(charged_upper_bound=limit,committed=total(),limit=budget,
        stop_unit='completed_epochs' if episode_limit is not None else 'interactions',target_epochs=episode_limit,completed_epochs=episodes))
    def state():
        return dict(schema_version='schedule-data-1',cfg=c,model=policy.state_dict(),source_hash=code,identity=fp,seed=seed,steps=total(),
            optimizer=optimizer.state_dict(),demo_optimizer=demo_opt.state_dict(),target=target.state_dict(),frozen_model=frozen.state_dict(),
            real_steps=real,scenario_steps=branch,lost_upper_bound=lost,epoch=episodes if episode_limit is not None else epoch,update=epoch,demo_epoch=demo_epoch,q_steps=q_steps,evaluation_steps=eval_steps,
            instance_rng=irng.bit_generator.state,action_rng=arng.bit_generator.state,update_rng=ur.bit_generator.state,torch_rng=torch.get_rng_state(),
            demonstrations=demo,demo_finished=demo_finished,demo_environment=demo_env.state_dict() if demo_env else None,
            environments=[e.state_dict() if e else None for e in envs],next_observations=next_obs,scenario_state=scenario.state_dict(),
            preferences=pref,replay=replay,elapsed_seconds=elapsed_offset+time.perf_counter()-began,best=best,best_checkpoint=best_checkpoint,next_eval=next_eval,labels=labels,
            failed_labels=failed,usable_labels=usable,next_scenario=next_scenario,frozen_version=frozen_version,next_frozen=next_frozen,history=history,scenario_seconds=scenario_seconds,
            episodes=episodes,episode_history=episode_history,best_episode=best_episode,recorder=recorder.snapshot())
    keep=int(c['recording']['keep_recovery_copies'])
    if keep<1:raise ValueError('recording.keep_recovery_copies must be at least 1')
    copies=[cp]+[run/('checkpoint_previous.pt' if k==2 else f'checkpoint_previous_{k}.pt') for k in range(2,keep+1)]
    def save():
        import shutil
        current=state()
        # Rotate the durable recovery copies (checkpoint_last -> checkpoint_previous -> ...), keeping `keep` of them.
        for older,newer in zip(reversed(copies[:-1]),reversed(copies[1:])):
            if older.exists(): shutil.copy2(older,newer)
        atomic_torch_save(current,cp);recorder.commit(current['recorder']);reserve(total())
        if episode_limit is not None:
            atomic_json(run/'epochs.json',dict(target=episode_limit,rows=episode_history))
        if stop_requested is not None and stop_requested():
            raise TrainingInterrupted('Batch stopped; recovery checkpoint committed')
    def lightweight(path,**extra):
        value=dict(schema_version='schedule-data-1',cfg=c,model=policy.state_dict(),seed=seed,steps=total(),epoch=episodes if episode_limit is not None else epoch,update=epoch,source_hash=code,identity=fp,**extra)
        atomic_torch_save(value,path)
        return value
    if not pending() and demo_finished:
        if episode_limit is not None:
            lightweight(run/'checkpoint_final.pt');save()
            return dict(status='complete',epochs=episodes,steps=total(),real=real,scenario=branch,demonstration=demo.steps,lost=lost)
        if total()>budget:raise ValueError('Recovered charge exceeds job budget')
        if not (run/f'checkpoint_{budget}.pt').exists():lightweight(run/f'checkpoint_{budget}.pt')
        save()
        return dict(status='complete',steps=total(),real=real,scenario=branch,demonstration=demo.steps,lost=lost)
    if demo_finished and total() in c['training']['milestones'] and not (run/f'checkpoint_{total()}.pt').exists():
        # A recovered reservation charged as lost can land exactly on a milestone; the milestone checkpoint is still owed.
        lightweight(run/f'checkpoint_{total()}.pt')
    if not cp.exists():save()
    if not demo_finished:
        desired=c['demonstration']['steps'];policy.residual_enabled=False
        while demo.steps<desired and total()<ceiling:
            end=min(desired,demo.steps+256);reserve(min(ceiling,total()+end-demo.steps))
            while demo.steps<end and total()<ceiling:
                while demo_env is None or demo_env.done:demo_env=make_env('demonstration')
                o=observe(demo_env);a=RulePolicy(c['teacher']).act(o)[0]
                demo.observations.append(o);demo.actions.append(a);demo_env.step(o.actions.actions[a]);demo.steps+=1
            save()
        if demo.steps<desired:return dict(status='partial',steps=total())
        while demo_epoch<c['demonstration']['epochs']:
            losses=[]
            for ids in np.array_split(ur.permutation(len(demo.actions)),max(1,int(np.ceil(len(demo.actions)/c['demonstration']['minibatch'])))):
                b=policy.batch([demo.observations[int(i)] for i in ids]);out=policy(b)
                idx=b.offsets[:-1]+torch.tensor([demo.actions[int(i)] for i in ids]);loss=-out.logp[idx].mean()
                demo_opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),c['demonstration']['max_grad_norm']);demo_opt.step();losses.append(float(loss.detach()))
            demo_epoch+=1;save();print(f'demo epoch={demo_epoch} loss={np.mean(losses):.4f}',flush=True)
        policy.residual_enabled=True;demo_finished=True;frozen.load_state_dict(policy.state_dict());target.load_state_dict(policy.state_dict())
        if episode_limit is None:
            values=evaluate(policy,monitor,c,recorder,'initialization');eval_steps+=sum(v['steps'] for v in values)
            atomic_json(run/'initialization_evaluation.json',dict(steps=demo.steps,rows=values))
        lightweight(run/'checkpoint_initialization.pt')
        # Demonstrations remain a separately archived artifact, not continually replayed by PPO.
        atomic_torch_save(demo,run/'demonstrations.pt');demo.observations=[];demo.actions=[];demo_env=None;save()
        if total() in c['training']['milestones'] and not (run/f'checkpoint_{total()}.pt').exists():lightweight(run/f'checkpoint_{total()}.pt')
    policy.residual_enabled=True
    while pending():
        milestone=min([x for x in c['training']['milestones'] if x>total()]+[ceiling]);limit=min(ceiling,milestone)
        rollout=c['classic']['a2c_rollout'] if c['method']=='a2c' else c['training']['rollout_steps']
        end=min(limit,total()+rollout+(max(sc['reservation_floor'],sc['reservation_multiplier']*scenario.last_cost) if uses_scenario(c['method']) else 0))
        reserve(end);records=[];metrics={};is_q=c['method'] in ('dqn','ddqn')
        # Reservation covers every simulator call, including unfinished scenario branches.
        while len(records)<rollout and total()<end and pending():
            count=min(len(envs),end-total(),rollout-len(records));obs=[]
            streams=[]
            for i in range(len(envs)):
                if len(streams)>=count:break
                if episode_limit is not None and (envs[i] is None or envs[i].done):
                    active=sum(e is not None and not e.done for e in envs)
                    if episodes+active>=episode_limit:continue
                while envs[i] is None or envs[i].done:
                    if envs[i] is not None and episode_limit is None:
                        episodes+=1
                        if not envs[i].truncated:finished.append(envs[i].eta);best_episode=max(best_episode,envs[i].eta)
                    envs[i]=make_env('real');next_obs[i]=None
                    if episode_limit is not None and envs[i].done:raise ValueError('Fixed case has no trainable decisions')
                obs.append(next_obs[i] if next_obs[i] is not None else observe(envs[i]));next_obs[i]=None
                streams.append(i)
            epsilon=max(c['classic']['epsilon_final'],1-(1-c['classic']['epsilon_final'])*real/c['classic']['epsilon_steps'])
            choices,probabilities=policy.act_many(obs,arng,epsilon,return_probabilities=True)
            for batch_index,(i,o,(a,lp,val)) in enumerate(zip(streams,obs,choices)):
                if total()>=end:break
                env=envs[i]
                if uses_scenario(c['method']) and real>=next_frozen:
                    frozen.load_state_dict(policy.state_dict());frozen_version+=1;next_frozen=real+sc['frozen_interval'];pref.expire(frozen_version)
                fraction=sc['budget_fraction'];allowance=int((real+demo.steps)*fraction/(1-fraction))-branch
                minimum=max(sc['minimum_query_cost'],int(scenario.last_cost))
                if uses_scenario(c['method']) and real>=sc['warmup_real_steps'] and real>=next_scenario and allowance>=minimum and end-total()>minimum:
                    # Queries are issued only at contested states; an uncontested state leaves the next step eligible.
                    label=scenario.evaluate(env.public_state(),o,frozen,min(allowance,end-total()-1),c['teacher'],frozen_version,
                                            probabilities=probabilities[batch_index],candidate_policy=policy)
                    if label is not None:
                        next_scenario=real+sc['interval']
                        branch+=label.steps;scenario_seconds+=label.seconds;pref.add(o,label);labels+=int(label.complete);failed+=int(not label.complete)
                        usable+=int(label.complete and label.winner=='challenger' and label.reliability>=sc['reliability_threshold'])
                        with (run/'scenario_labels.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(epoch=epoch+1,real_steps=real,**label.record()))+'\n')
                recorder.annotate(env,action_index=a,log_probability=lp,value=val,candidates=len(o.candidate),
                    orders_visible=len(o.order),operations_visible=len(o.operation),machines=len(o.machine))
                reward,done,info=env.step(o.actions.actions[a]);real+=1
                if episode_limit is not None and done:
                    if env.truncated or not info['terminated']:
                        raise RuntimeError('Fixed-case epoch truncated; all orders must resolve before it can count')
                    episodes+=1;finished.append(env.eta);best_episode=max(best_episode,env.eta)
                    episode_history.append(dict(epoch=episodes,episode_id=env._record_id,eta=env.eta,
                        real_steps=real,total_steps=total(),update=epoch+1))
                rec=dict(obs=o,action=a,logp=lp,value=val,reward=reward,stream=i,terminated=info['terminated'],truncated=info['truncated'],boundary=done,scenario=None)
                if env.truncated:
                    query=SchedulingEnv.from_state_dict(env.state_dict());query.done=False;query.truncated=False
                    no=observe(query);rec['bootstrap']=policy.act(no)[2]
                else:no=observe(env) if is_q and not done else None
                records.append(rec)
                if is_q:
                    replay.append((o,a,reward,no));next_obs[i]=no
                    if real>=c['classic']['start'] and len(replay)>=c['classic']['batch'] and real%c['classic']['train_every']==0:
                        update_start=time.perf_counter();metrics=q_update(policy,target,optimizer,replay,c,ur);q_steps+=1
                        recorder.emit('updates',dict(kind='q',real_steps=real,number=q_steps,seconds=time.perf_counter()-update_start,**metrics))
                        if q_steps%c['classic']['target_every']==0:target.load_state_dict(policy.state_dict())
        if not records:raise RuntimeError('training made no progress')
        if not is_q:
            boot={i:0. for i in range(len(envs))};active=[i for i,e in enumerate(envs) if e and not e.done]
            if active:
                for i,x in zip(active,policy.act_many([observe(envs[i]) for i in active])):boot[i]=x[2]
            update_start=time.perf_counter();metrics=on_policy(policy,optimizer,records,boot,c,ur)
            metrics['on_policy_seconds']=time.perf_counter()-update_start
            if 'wait_probability' in metrics: metrics['wait_probability_before_preference']=metrics.pop('wait_probability')
            if uses_scenario(c['method']):
                update_start=time.perf_counter();metrics.update(preference_update(policy,optimizer,pref,c,ur,frozen_version));metrics['preference_seconds']=time.perf_counter()-update_start
            recorder.emit('updates',dict(kind='on_policy',real_steps=real,epoch=epoch+1,**metrics))
        epoch+=1;eta=None
        if episode_limit is None and (total()>=next_eval or total() in c['training']['milestones'] or total()>=budget):
            values=evaluate(policy,monitor,c,recorder,'monitor');eval_steps+=sum(v['steps'] for v in values);eta=float(np.mean([v['eta'] for v in values]));next_eval=total()+c['training']['evaluate_every']
            atomic_json(run/f'monitor_{total()}.json',dict(rows=values))
            if eta>best:
                best=eta;best_checkpoint=deepcopy(lightweight(run/'checkpoint_best.pt',eta_validation=eta))
        row=dict(epoch=episodes if episode_limit is not None else epoch,update=epoch,total_steps=total(),real_steps=real,scenario_steps=branch,demonstration_steps=demo.steps,lost_upper_bound=lost,
            eta_validation=eta,labels=labels,failed_labels=failed,usable_labels=usable,contested_checks=scenario.checks if uses_scenario(c['method']) else 0,
            frozen_version=frozen_version,evaluation_steps=eval_steps,episodes=episodes,best_episode_eta=best_episode if best_episode>=0 else None,
            epoch_episode_eta=float(np.mean(finished)) if finished else None,
            elapsed_seconds=elapsed_offset+time.perf_counter()-began,scenario_seconds=scenario_seconds,recording_seconds=recorder.io_seconds,**metrics)
        history.append(row);finished=[]
        with log.open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        if episode_limit is None and (total() in c['training']['milestones'] or total()>=budget):lightweight(run/f'checkpoint_{total()}.pt')
        if not is_q or epoch%8==0 or eta is not None or not pending():save()
        if episode_limit is not None:print(f"[{c['method']} s{seed}] epoch={episodes}/{episode_limit} updates={epoch} real={real} branch={branch}",flush=True)
        if eta is not None:print(f"[{c['method']} s{seed}] {total()}/{budget} eta={eta:.4f} labels={labels} real={real} branch={branch}",flush=True)
    for e in envs:
        if e is not None and not e.done: recorder.outcomes(e,'training_budget_end')
    if episode_limit is not None:
        if episodes!=episode_limit or any(e is not None and not e.done for e in envs):raise ValueError('Incomplete epoch termination')
        lightweight(run/'checkpoint_final.pt')
    elif not (run/f'checkpoint_{budget}.pt').exists():lightweight(run/f'checkpoint_{budget}.pt')
    save()
    return dict(status='complete',epochs=episodes,steps=total(),real=real,scenario=branch,demonstration=demo.steps,lost=lost)


def train(c,run,seed,budget,data,stop_requested=None):
    holders=[]
    try:
        return _train(c,run,seed,budget,data,holders,stop_requested)
    except BaseException:
        for recorder in holders:
            try:atomic_json(Path(run)/f'failed_raw_{time.time_ns()}.json',recorder.snapshot())
            except OSError:print('Raw flush failed; durable checkpoint and charged reservation remain authoritative.',flush=True)
        raise
