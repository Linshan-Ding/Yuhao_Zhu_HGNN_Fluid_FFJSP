"""Train the distributional recourse actor–critic with paired model-based policy improvement."""
import argparse
from collections import OrderedDict
from pathlib import Path
import time

from _bootstrap import ROOT
import numpy as np
import torch
from torch.nn import functional as F

from agent.dispatch_actor_critic import action_batch,behavior
from agent.recourse_actor_critic import RecourseActorCritic,decision_features
from agent.recourse_features import PRIOR_INDEX,encode_public,public_catalog
from agent.recourse_scenarios import paired_futures
from configs.experiment import config,environment_config
from data.generator import load_instance_csv
from result.provenance import source_hash
from result.storage import atomic_json,atomic_torch_save,digest,object_hash,run_lock,write_csv
from train_drl_epochs import ANCHOR,CASE,PROTOCOL,learning_batch,light,read,rollout,round_path


def freeze(n):
    root=round_path(n); path=ROOT/'configs/drl_rounds'/f'r{n:02}.json'; spec=read(path)
    if spec['round']!=n or spec['epochs']!=config()['instance_study']['epochs']:
        raise ValueError('Invalid formal episode budget')
    files={path,PROTOCOL,Path(__file__),ROOT/'agent/dispatch_actor_critic.py',ROOT/'scripts/train_drl_epochs.py'}
    files.update(p for p in (ROOT/'agent').glob('recourse*') if p.is_file() and p.suffix in ('.py','.cpp','.h'))
    if spec['encoder']=='conditional_tree' and not (ROOT/'agent/recourse_tree.py').is_file():
        raise ValueError('Missing conditional tree encoder')
    identity=dict(spec=spec,files={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)},
                  environment=source_hash(),training_case=digest(ANCHOR),seeds=[1,2,3])
    with run_lock(root):
        if (root/'freeze.json').is_file() and read(root/'freeze.json')!=identity:
            raise ValueError('Round inputs differ from the freeze')
        for p in files:
            copy=root/'source'/p.relative_to(ROOT)
            copy.parent.mkdir(parents=True,exist_ok=True)
            if copy.is_file() and digest(copy)!=digest(p):
                raise ValueError(f'Archived source changed: {copy}')
            if not copy.exists():copy.write_bytes(p.read_bytes())
        atomic_json(root/'freeze.json',identity)
    return identity


class Frames:
    def __init__(self,spec):
        self.spec=spec;self.cache=OrderedDict();self.states={}

    def __call__(self,s):
        key=(s.now,s.raw_actions,s.original_ids.tobytes(),s.status.tobytes(),s.stage.tobytes(),
             s.machine_free.tobytes(),s.machine_busy.tobytes(),s.machine_busy_time.tobytes(),s.outcomes.tobytes())
        f=self.cache.get(key)
        if f is None:
            f=decision_features(s,self.spec)
            if not np.isfinite(f).all():raise ValueError('Nonfinite decision features')
            self.cache[key]=f
            if len(self.cache)>18000:self.cache.popitem(last=False)
        else:self.cache.move_to_end(key)
        self.states.setdefault(key,(s,f))
        return f


@torch.no_grad()
def paired_targets(model,frames,rng,spec):
    """Match two first actions on the same public hypothetical suffix and learned continuation."""
    bank=list(frames.states.values());frames.states.clear()
    if not bank:return [],0
    count=min(spec['query_states'],len(bank))
    selected=rng.choice(len(bank),count,replace=False)
    roots=[];branches=[];owners=[];cost=0
    for pos in selected:
        s,x=bank[int(pos)]
        inp,mask=action_batch([x]);pi=model(inp,mask)[0][0].numpy()
        a=int(pi.argmax());b=int(model.local_logits(inp,mask)[0].argmax())
        if a==b:
            alt=np.flatnonzero(np.arange(len(x))!=a)
            b=int(alt[np.argmax(pi[alt])]) if rng.random()<.6 else int(rng.choice(alt))
        draws=paired_futures(s,public_catalog(s))
        idx=np.r_[0,rng.choice(np.arange(1,len(draws.count)),spec['query_draws']-1,replace=False)]
        root=len(roots);roots.append((x,a,b,len(idx)))
        for j,d in enumerate(idx):
            n=int(draws.count[d]);products=draws.product[d,:n]
            arrivals=s.now+draws.arrival[d,:n];dues=s.now+draws.due[d,:n]
            for col,first in enumerate((a,b)):
                branch=s.fork(products,arrivals,dues)
                branch.step(s.raw_actions[first]);cost+=1
                branches.append(branch);owners.append((root,j,col))
    while True:
        active=[];features=[]
        for i,branch in enumerate(branches):
            while not branch.done:
                raw=branch.candidate_actions()
                if len(raw)>1:
                    active.append(i);features.append(encode_public(branch.public_state(),1))
                    break
                branch.step(raw[0]);cost+=1
        if not active:break
        x,mask=action_batch(features)
        choices=model.local_logits(x,mask).argmax(1).tolist()
        for i,a in zip(active,choices):
            env=branches[i];env.step(env.candidate_actions()[a]);cost+=1
    outcomes=[np.zeros((n,2),dtype=float) for _,_,_,n in roots]
    for (i,j,k),env in zip(owners,branches):
        if env.truncated or np.any(env.order_outcome<0):raise ValueError('Unresolved imagined episode')
        outcomes[i][j,k]=env.n_completed
    targets=[(x,a,b,float(np.mean(v[:,0]-v[:,1])),float(np.mean(v[:,0]!=v[:,1])))
             for (x,a,b,_),v in zip(roots,outcomes)]
    return targets,cost


def update(model,opt,batch,elite,pairs,spec,rng,temp,eps,frac):
    frames,actions,old,adv,targets=batch
    lr=spec['learning_rate']*(1-frac*(1-spec['final_lr_fraction']))
    for group in opt.param_groups:group['lr']=lr
    records=[]
    if pairs:
        px,pm=action_batch([r[0] for r in pairs]);ii=torch.arange(len(pairs))
        aa=torch.tensor([r[1] for r in pairs]);bb=torch.tensor([r[2] for r in pairs])
        delta=torch.tensor([r[3] for r in pairs],dtype=torch.float32)
    ex,em=action_batch(elite['frames']);ey=torch.tensor(elite['actions'])
    for _ in range(spec['optimizer_passes']):
        perm=rng.permutation(len(frames))
        for start in range(0,len(perm),spec['minibatch']):
            idx=perm[start:start+spec['minibatch']]
            x,m=action_batch([frames[i] for i in idx]);at=torch.arange(len(idx))
            logits,val,quants=model.outputs(x,m)
            p,lp=behavior(logits,m,temp,eps);l=lp[at,actions[idx]]
            ratio=(l-old[idx]).exp();clip=ratio.clamp(1-spec['clip'],1+spec['clip'])
            actor=-torch.minimum(ratio*adv[idx],clip*adv[idx]).mean()
            critic=F.smooth_l1_loss(val,targets[idx]);entropy=-(p*lp).sum(1).mean()
            sampled=quants[at,actions[idx]]
            err=targets[idx,None]-sampled
            huber=F.smooth_l1_loss(sampled,targets[idx,None].expand_as(sampled),reduction='none')
            distribution=(huber*(model.taus-(err.detach()<0).float()).abs()).mean()
            local=model.local_logits(x,m)
            distill=-(p.detach()*local.log_softmax(1)).sum(1).mean()
            prior=(spec['prior_init']*x[:,:,PRIOR_INDEX]).masked_fill(~m,-1e9).softmax(1)
            anchor=-(prior*lp).sum(1).mean()
            imitation=F.cross_entropy(model(ex,em)[0],ey)
            paired=logits.new_zeros(())
            if pairs:
                pl,_,pq=model.outputs(px,pm)
                pair_value=F.smooth_l1_loss(pq[ii,aa,2]-pq[ii,bb,2],.25*delta)
                # Only a matched return difference supplies a directional actor target.
                informative=delta.abs()>1e-6
                paired=pair_value
                if informative.any():
                    diff=(pl[ii,aa]-pl[ii,bb])[informative]
                    paired=paired+F.binary_cross_entropy_with_logits(diff,torch.sigmoid(2*delta[informative]))
            loss=(actor+spec['value_weight']*critic-spec['entropy']*entropy+spec['distribution_weight']*distribution
                  +spec['continuation_weight']*distill+spec['prior_kl']*anchor+spec['paired_weight']*paired
                  +spec['elite_weight']*(.35+.65*frac)*imitation)
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite action-value update')
            opt.step()
            records.append([float(v.detach()) for v in (actor,critic,entropy,norm,imitation,
                            ((ratio-1)-(l-old[idx])).mean(),distribution,distill,paired)])
    labels=('actor_loss','critic_loss','entropy','gradient_norm','elite_loss','approx_kl',
            'quantile_loss','continuation_loss','paired_loss')
    return dict(zip(labels,np.mean(records,axis=0)),lr=lr,optimizer_steps=len(records))


def train(number,seed):
    root=round_path(number);identity=read(root/'freeze.json');spec=identity['spec'];run=root/f'seed{seed}'
    if any(digest(ROOT/name)!=h for name,h in identity['files'].items()) or source_hash()!=identity['environment'] or digest(ANCHOR)!=identity['training_case']:
        raise ValueError('Frozen experiment identity changed')
    with run_lock(run):
        marker=run/'complete.json'
        if marker.is_file():
            prev=read(marker)
            if prev['identity']!=object_hash(identity) or any(digest(run/p)!=h for p,h in prev['files'].items()):
                raise ValueError('Incompatible completed training')
            return
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
        rng=np.random.default_rng(np.random.SeedSequence([seed,20261127]))
        brng=np.random.default_rng(np.random.SeedSequence([seed,20261127,3]))
        inst=load_instance_csv(ANCHOR,tier='train',instance_id=CASE);cfg=environment_config(config())
        model=RecourseActorCritic(spec);opt=torch.optim.Adam(model.parameters(),lr=spec['learning_rate'])
        frames=Frames(spec);epoch=generation=steps=imagined=0;elapsed=0.;elite=None
        last=run/'checkpoint_last.pt'
        if last.is_file():
            saved=torch.load(last,map_location='cpu',weights_only=False)
            if saved['identity']!=object_hash(identity) or saved['seed']!=seed:raise ValueError('Wrong recovery identity')
            model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer'])
            epoch,generation,steps,imagined,elite,elapsed=[saved[k] for k in ('epoch','batch_no','steps','imagined','elite','seconds')]
            rng.bit_generator.state=saved['rng'];brng.bit_generator.state=saved['branch_rng'];torch.set_rng_state(saved['torch_rng'])
        else:atomic_torch_save(light(model,seed,0,identity),run/'checkpoint_initial.pt')
        begin=time.monotonic()
        while epoch<spec['epochs']:
            n=min(spec['episodes_per_batch'],spec['epochs']-epoch);frac=epoch/max(1,spec['epochs']-n)
            temp=(1-frac)*spec['temperature_start']+frac*spec['temperature_end']
            eps=(1-frac)*spec['epsilon_start']+frac*spec['epsilon_end']
            traces,rows=rollout(model,frames,inst,cfg,n,temp,eps,rng)
            for j,(tr,row) in enumerate(zip(traces,rows)):
                row.update(epoch=epoch+j+1,decisions=len(tr))
                if tr and (elite is None or row['completed']>elite['completed']):
                    elite=dict(completed=row['completed'],frames=[r[0] for r in tr],actions=[r[1] for r in tr],
                               found_epoch=row['epoch'])
            pairs,cost=paired_targets(model,frames,brng,spec)
            imagined+=cost
            batch=learning_batch(traces,[r['completed'] for r in rows],spec)
            diag=update(model,opt,batch,elite,pairs,spec,rng,temp,eps,frac)
            generation+=1;epoch+=n;steps+=sum(r['steps'] for r in rows)
            diag.update(epoch=epoch,batch=generation,steps=steps,imagined_steps=imagined,branch_steps=cost,
                        queries=len(pairs),nonzero_pairs=sum(abs(r[3])>1e-6 for r in pairs),
                        temperature=temp,epsilon=eps,elite_completed=elite['completed'],elite_found=elite['found_epoch'],
                        episode_eta=np.mean([r['eta'] for r in rows]),seconds=elapsed+time.monotonic()-begin)
            atomic_json(run/'batches'/f'{generation:04}.json',dict(rows=rows,update=diag))
            cp=light(model,seed,epoch,identity)
            cp.update(optimizer=opt.state_dict(),rng=rng.bit_generator.state,branch_rng=brng.bit_generator.state,
                      torch_rng=torch.get_rng_state(),batch_no=generation,steps=steps,imagined=imagined,elite=elite,seconds=diag['seconds'])
            atomic_torch_save(cp,last)
            atomic_json(run/'progress.json',dict(epoch=epoch,batch=generation,steps=steps,imagined=imagined,
                        elite=elite['completed'],episode_eta=diag['episode_eta'],seconds=diag['seconds']))
            if generation%10==0 or epoch==spec['epochs']:
                print(f'round={number} seed={seed} epoch={epoch} eta={diag["episode_eta"]:.3f} best={elite["completed"]}',flush=True)
        rows=[];updates=[];files=[]
        for i in range(1,generation+1):
            f=f'batches/{i:04}.json';part=read(run/f);files.append(f)
            rows.extend({k:v for k,v in r.items() if k!='actions'} for r in part['rows']);updates.append(part['update'])
        if [r['epoch'] for r in rows]!=list(range(1,spec['epochs']+1)):raise ValueError('Missing completed episodes')
        write_csv(run/'epochs.csv',rows);write_csv(run/'updates.csv',updates)
        atomic_torch_save(light(model,seed,epoch,identity),run/'checkpoint_final.pt')
        files.extend(('checkpoint_initial.pt','checkpoint_final.pt','epochs.csv','updates.csv'))
        atomic_json(marker,dict(identity=object_hash(identity),seed=seed,epoch=epoch,steps=steps,imagined_steps=imagined,
                    optimizer_steps=sum(r['optimizer_steps'] for r in updates),seconds=updates[-1]['seconds'],
                    files={p:digest(run/p) for p in files}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('freeze','train'))
    parser.add_argument('--round',type=int,required=True);parser.add_argument('--seed',type=int,choices=(1,2,3))
    args=parser.parse_args()
    if args.action=='freeze':print('Round identity:',object_hash(freeze(args.round)))
    elif args.seed is None:parser.error('training requires a seed')
    else:train(args.round,args.seed)
