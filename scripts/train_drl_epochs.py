"""Train an action-set deep RL policy for complete, fully observed scheduling episodes."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path
import time

from _bootstrap import ROOT
import numpy as np
import torch
from torch.nn import functional as F

from agent.dispatch_actor_critic import DispatchActorCritic, action_batch, behavior
from agent.recourse_features import PRIOR_INDEX, encode_public
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from environment.public import SchedulingEnv
from result.provenance import source_hash
from result.storage import atomic_json, atomic_torch_save, digest, object_hash, run_lock, state_hash, write_csv
from train_drl_epoch_controls import CASE, DATA, STUDY

PROTOCOL = ROOT/'docs/drl-epoch-pilot/protocol.md'
ANCHOR = DATA/'cases'/f'{CASE}.csv'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def round_path(number):
    return STUDY/'rounds'/f'r{number:02}'


def freeze(number):
    root = round_path(number)
    spec_path = ROOT/'configs/drl_rounds'/f'r{number:02}.json'
    spec = read(spec_path)
    if spec['epochs']!=config()['instance_study']['epochs'] or spec['round'] != number:
        raise ValueError('Round configuration disagrees with the fixed-instance protocol')
    sources = [Path(__file__),ROOT/'agent/dispatch_actor_critic.py',ROOT/'agent/recourse_features.py',spec_path,PROTOCOL]
    if spec['feature_level']>=2:
        sources += sorted(p for p in (ROOT/'agent').glob('recourse*') if p.is_file()
                          and p.suffix in ('.py','.cpp','.c','.h') and p not in sources)
        if not (ROOT/'agent/recourse_scenarios.py').exists():
            raise ValueError('Missing counterfactual encoder')
    identity = dict(spec=spec, files={p.relative_to(ROOT).as_posix():digest(p) for p in sources},
                    environment=source_hash(), training_case=digest(ANCHOR), seeds=[1,2,3])
    with run_lock(root):
        marker = root/'freeze.json'
        if marker.exists() and read(marker)!=identity:
            raise ValueError('Frozen training inputs differ; use a new round')
        for p in sources:
            dest=root/'source'/p.relative_to(ROOT)
            if dest.exists() and digest(dest)!=digest(p):
                raise ValueError(f'Corrupt source snapshot: {dest}')
            if not dest.exists():
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(p.read_bytes())
        if not marker.exists():
            atomic_json(marker,identity)
    return identity


class TrainingFeatures:
    """Cache only public physical configurations on this one fixed training stream."""
    def __init__(self, level):
        self.level,self.cache = level, OrderedDict()

    def __call__(self, s):
        key=(s.now,s.raw_actions,s.original_ids.tobytes(),s.status.tobytes(),s.stage.tobytes(),
             s.machine_free.tobytes(),s.machine_busy.tobytes(),s.machine_busy_time.tobytes(),s.outcomes.tobytes())
        f=self.cache.get(key)
        if f is None:
            f=encode_public(s,self.level)
            if not np.isfinite(f).all():
                raise ValueError('Nonfinite public features')
            self.cache[key]=f
            if len(self.cache)>18000:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(key)
        return f


def advance(env, raw, trajectory, actions):
    _,_,info=env.step(raw)
    actions.append(raw)
    if trajectory:
        trajectory[-1][4]+=float(info['d_completed'])*.25
    if env.truncated:
        raise RuntimeError('Truncated training episode')


@torch.no_grad()
def rollout(model, features, inst, env_cfg, count, temperature, epsilon, rng):
    envs=[SchedulingEnv(inst,env_cfg) for _ in range(count)]
    trajectories=[[] for _ in envs]
    actions=[[] for _ in envs]
    while True:
        live,frames=[],[]
        for i,env in enumerate(envs):
            while not env.done:
                raw=env.candidate_actions()
                if len(raw)!=1:
                    state=env.public_state()
                    frames.append(features(state)); live.append(i)
                    break
                advance(env,raw[0],trajectories[i],actions[i])
        if not live:
            break
        x,mask=action_batch(frames)
        logits,values=model(x,mask)
        prob,logp=behavior(logits,mask,temperature,epsilon)
        sampled=(rng.random((len(live),1))>np.cumsum(prob.numpy(),axis=1)).sum(axis=1)
        for j,i in enumerate(live):
            a=min(int(sampled[j]),len(frames[j])-1)
            trajectories[i].append([frames[j],a,float(logp[j,a]),float(values[j]),0.])
            advance(envs[i],envs[i].candidate_actions()[a],trajectories[i],actions[i])
    rows=[]
    for env,trace in zip(envs,actions):
        if np.any(env.order_outcome<0) or env.n_completed!=int(env.order_outcome.sum()) or len(trace)!=env.step_count:
            raise ValueError('Incomplete environment outcomes')
        rows.append(dict(completed=int(env.n_completed),orders=inst.order_count,eta=float(env.eta),steps=env.step_count,
                         waits=env.stats.noop_used,actions=trace))
    return trajectories,rows


def learning_batch(trajectories, scores, spec):
    frames, actions, old_log, gae, groups, targets = [], [], [], [], [], []
    scores=np.asarray(scores,dtype=float)
    group=(scores-scores.mean())/max(scores.std(),.5)
    for episode,traj in enumerate(trajectories):
        next_value=acc=ret=0.
        values=[]
        for f,a,lp,value,reward in reversed(traj):
            ret+=reward
            acc=reward+next_value-value+spec['gae_lambda']*acc
            values.append((acc,ret))
            next_value=value
        for (f,a,lp,_,_),(adv,target) in zip(traj,reversed(values)):
            frames.append(f); actions.append(a); old_log.append(lp)
            gae.append(adv); groups.append(group[episode]); targets.append(target)
    adv=np.asarray(gae)
    adv=(adv-adv.mean())/max(adv.std(),1e-6)
    w=spec['group_weight']
    return (frames, torch.tensor(actions), torch.tensor(old_log,dtype=torch.float32),
            torch.tensor((1-w)*adv+w*np.array(groups),dtype=torch.float32),
            torch.tensor(targets,dtype=torch.float32))


def optimize(model, opt, batch, elite, spec, rng, t, epsilon, fraction):
    frames,actions,old,adv,targets=batch
    metrics=[]
    lr=spec['learning_rate']*(1-fraction*(1-spec['final_lr_fraction']))
    for group in opt.param_groups:
        group['lr']=lr
    for _ in range(spec['optimizer_passes']):
        permutation=rng.permutation(len(frames))
        for start in range(0,len(frames),spec['minibatch']):
            ids=permutation[start:start+spec['minibatch']]
            x,mask=action_batch([frames[i] for i in ids])
            logits,values=model(x,mask)
            prob,logprob=behavior(logits,mask,t,epsilon)
            selected=logprob[torch.arange(len(ids)),actions[ids]]
            ratio=(selected-old[ids]).exp()
            clipped=ratio.clamp(1-spec['clip'],1+spec['clip'])
            actor=-torch.minimum(ratio*adv[ids],clipped*adv[ids]).mean()
            critic=F.smooth_l1_loss(values,targets[ids])
            entropy=-(prob*logprob).sum(1).mean()
            loss=actor+spec['value_weight']*critic-spec['entropy']*entropy
            if spec['prior_kl']:
                prior=(spec['prior_init']*x[:,:,PRIOR_INDEX]).masked_fill(~mask,-1e9).softmax(1)
                loss-=spec['prior_kl']*(prior*logprob).sum(1).mean()
            imitation=logits.new_zeros(())
            if elite and spec['elite_weight']:
                ex,em=action_batch(elite['frames'])
                el,_=model(ex,em)
                imitation=F.cross_entropy(el,torch.tensor(elite['actions']))
                loss+=spec['elite_weight']*(.35+.65*fraction)*imitation
            opt.zero_grad(set_to_none=True); loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite gradient')
            opt.step()
            metrics.append([float(v.detach()) for v in (actor,critic,entropy,norm,imitation,
                           ((ratio-1)-(selected-old[ids])).mean())])
    names=('actor_loss','critic_loss','entropy','gradient_norm','elite_loss','approx_kl')
    return dict(zip(names,np.mean(metrics,axis=0)),optimizer_steps=len(metrics),lr=lr)


def light(model,seed,epoch,identity):
    return dict(round=identity['spec']['round'],spec=identity['spec'],seed=seed,epoch=epoch,
                identity=object_hash(identity),model=model.state_dict(),model_sha=state_hash(model.state_dict()))


def train(number,seed):
    root=round_path(number)
    identity=read(root/'freeze.json'); spec=identity['spec']
    for name,value in identity['files'].items():
        if digest(ROOT/name)!=value:
            raise ValueError(f'Frozen code changed: {name}')
    if digest(ANCHOR)!=identity['training_case'] or source_hash()!=identity['environment'] or seed not in identity['seeds']:
        raise ValueError('Input identity changed')
    run=root/f'seed{seed}'
    with run_lock(run):
        if (run/'complete.json').exists():
            c=read(run/'complete.json')
            if c['identity']!=object_hash(identity) or any(digest(run/p)!=h for p,h in c['files'].items()):
                raise ValueError(f'Invalid completed training: {run}')
            print('Reused',run,flush=True);return
        inst=load_instance_csv(ANCHOR,tier='train',instance_id=CASE)
        cfg=environment_config(config())
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
        rng=np.random.default_rng(np.random.SeedSequence([seed,20261127]))
        model=DispatchActorCritic(spec)
        optimizer=torch.optim.Adam(model.parameters(),lr=spec['learning_rate'])
        cache=TrainingFeatures(spec['feature_level'])
        epoch=batch_no=total=0;elite=None;elapsed=0.
        last=run/'checkpoint_last.pt'
        if last.exists():
            saved=torch.load(last,weights_only=False,map_location='cpu')
            if saved['identity']!=object_hash(identity) or saved['seed']!=seed:
                raise ValueError('Incompatible recovery checkpoint')
            model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
            epoch,batch_no,total,elite,elapsed=(saved[k] for k in ('epoch','batch_no','steps','elite','seconds'))
            rng.bit_generator.state=saved['rng'];torch.set_rng_state(saved['torch_rng'])
        else:
            atomic_torch_save(light(model,seed,0,identity),run/'checkpoint_initial.pt')
        begin=time.monotonic()
        while epoch<spec['epochs']:
            n=min(spec['episodes_per_batch'],spec['epochs']-epoch)
            frac=epoch/max(spec['epochs']-n,1)
            temp=spec['temperature_start']+(spec['temperature_end']-spec['temperature_start'])*frac
            eps=spec['epsilon_start']+(spec['epsilon_end']-spec['epsilon_start'])*frac
            trajectories,rows=rollout(model,cache,inst,cfg,n,temp,eps,rng)
            for j,(tr,row) in enumerate(zip(trajectories,rows)):
                row['epoch']=epoch+j+1
                row['decisions']=len(tr)
                if tr and (elite is None or row['completed']>elite['completed']):
                    elite=dict(completed=row['completed'],frames=[r[0] for r in tr],actions=[r[1] for r in tr],
                               found_epoch=row['epoch'])
            batch=learning_batch(trajectories,[r['completed'] for r in rows],spec)
            diag=optimize(model,optimizer,batch,elite,spec,rng,temp,eps,frac)
            epoch+=n;batch_no+=1;total+=sum(r['steps'] for r in rows)
            diag.update(epoch=epoch,batch=batch_no,steps=total,temperature=temp,epsilon=eps,
                        elite_completed=elite['completed'],elite_found=elite['found_epoch'],
                        episode_eta=np.mean([r['eta'] for r in rows]),seconds=elapsed+time.monotonic()-begin)
            atomic_json(run/'batches'/f'{batch_no:04}.json',dict(rows=rows,update=diag))
            cp=light(model,seed,epoch,identity)
            cp.update(optimizer=optimizer.state_dict(),rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                      batch_no=batch_no,steps=total,elite=elite,seconds=diag['seconds'])
            atomic_torch_save(cp,last)
            atomic_json(run/'progress.json',dict(epoch=epoch,batch=batch_no,steps=total,elite=elite['completed'],
                                                 seconds=diag['seconds'],episode_eta=diag['episode_eta']))
            if batch_no%10==0 or epoch==spec['epochs']:
                print(f'round={number} seed={seed} epoch={epoch} eta={diag["episode_eta"]:.3f} best={elite["completed"]}',flush=True)
        all_rows,updates=[],[]
        files=[]
        for i in range(1,batch_no+1):
            name=f'batches/{i:04}.json';part=read(run/name);files.append(name)
            all_rows.extend({k:v for k,v in r.items() if k!='actions'} for r in part['rows'])
            updates.append(part['update'])
        if [r['epoch'] for r in all_rows]!=list(range(1,spec['epochs']+1)):
            raise ValueError('Incomplete epoch history')
        write_csv(run/'epochs.csv',all_rows);write_csv(run/'updates.csv',updates)
        atomic_torch_save(light(model,seed,epoch,identity),run/'checkpoint_final.pt')
        files.extend(('checkpoint_initial.pt','checkpoint_final.pt','epochs.csv','updates.csv'))
        atomic_json(run/'complete.json',dict(identity=object_hash(identity),seed=seed,epoch=epoch,steps=total,
                    seconds=updates[-1]['seconds'],optimizer_steps=sum(r['optimizer_steps'] for r in updates),
                    files={p:digest(run/p) for p in files}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    for act in ('freeze','train'):
        cmd=sub.add_parser(act);cmd.add_argument('--round',type=int,required=True)
        if act=='train':
            cmd.add_argument('--seed',type=int,choices=(1,2,3),required=True)
    args=parser.parse_args()
    if args.action=='freeze':
        print('Round identity:',object_hash(freeze(args.round)))
    else:
        train(args.round,args.seed)


if __name__=='__main__':
    main()
