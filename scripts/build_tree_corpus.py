"""Build paired true terminal returns for independent recourse suggestions on generated training shops."""
import argparse
from pathlib import Path

from _bootstrap import ROOT
import numpy as np
import torch

from agent.query_dispatch import ADVISER
from agent.tree_dispatch import ALTERNATIVE,MEAN,backup_inputs,encode_tree,pack_tree
from attribute_drl_dispatch import terminal_count
from build_query_corpus import returned
from configs.experiment import config,environment_config
from data.generator import build_instance,route_minimum
from environment.public import SchedulingEnv
from forecast_episodes import PublicFrames
from intervention_learning import training_shop
from result.storage import atomic_json,digest,object_hash
from train_drl_epochs import STUDY,read


def population_shop(domain,i):
    rng=np.random.default_rng(np.random.SeedSequence([domain,i,719]))
    if (i//18)%2:return training_shop(rng,i)
    g=i%18
    shop=build_instance(rng,instance_id='synthetic',tier='training',product_count=3,stage_count=3,
        machines_per_stage=(2,2,2),order_count=(24,48,96)[g//6],proc_time_range=(4,30),ddt=1.,mean_interarrival=1.,
        eligibility_prob=.8,ddt_spread=(.9,1.1),target_rho=(1.,1.3,1.6)[g//2%3],due_factor=(1.5,2.)[g%2])
    first=shop.arrival_times[0];shop.arrival_times-=first;shop.due_dates-=first
    shop.meta['DDT']=float(route_minimum(shop.proc_times,3,3).mean());return shop


def collect(i,folder,spec):
    f=folder/'raw'/f'{i:04}.npz';marker=f.with_suffix('.json');f.parent.mkdir(parents=True,exist_ok=True)
    if marker.exists():
        if read(marker)['sha256']!=digest(f):raise ValueError('Changed generated action outcomes')
        return
    rng=np.random.default_rng(np.random.SeedSequence([31998331,i]));shop=population_shop(83147293,i)
    env=SchedulingEnv(shop,environment_config(config()));tails={};policy=PublicFrames(spec);rows=[];steps=0;work=0
    while not env.done:
        raw=env.candidate_actions();chosen=raw[0]
        if len(raw)>1:
            frame,n=encode_tree(env.public_state(),spec);work+=n;source=int(frame[:,ADVISER].argmax());alt=int(frame[:,ALTERNATIVE].argmax())
            supported=frame[alt,MEAN]>0
            if source!=alt and (supported or rng.random()<.12):
                state=env.state_dict();left,k=returned(SchedulingEnv.from_state_dict(state),source,policy,tails)
                right,l=returned(SchedulingEnv.from_state_dict(state),alt,policy,tails);steps+=k+l
                inputs=backup_inputs(*pack_tree([frame]));rows.append((*[v[0].numpy() for v in inputs],float(right-left)))
            chosen=raw[alt if supported and i%3!=0 and rng.random()<.4 else source]
        env.step(chosen)
    total=terminal_count(env);dims=(111,111,35,7)
    arrays={name:np.asarray([r[j] for r in rows],dtype=np.float32).reshape(-1,width)
            for j,(name,width) in enumerate(zip(('a','b','context','backup'),dims,strict=True))}
    np.savez_compressed(f,**arrays,y=np.asarray([r[-1] for r in rows],dtype=np.float32))
    atomic_json(marker,dict(shop=i,orders=shop.order_count,rows=len(rows),steps=env.step_count,
        completed=total,additional_observed_steps=steps,native_backup_steps=work,catalog=object_hash(shop.proc_times),
        stream=object_hash([shop.order_product,shop.arrival_times,shop.due_dates]),sha256=digest(f)))


def combine(folder,output):
    parts=[];shops=[]
    for i in range(180):
        f=folder/'raw'/f'{i:04}.npz';s=read(f.with_suffix('.json'))
        if s['shop']!=i or s['sha256']!=digest(f):raise ValueError('Missing or corrupt paired outcome shard')
        with np.load(f,allow_pickle=False) as z:parts.append({k:z[k] for k in z.files})
        shops.append(s)
    data={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    data['shop']=np.concatenate([np.full(s['rows'],s['shop'],dtype=np.int32) for s in shops])
    data['sizes']=np.asarray([s['orders'] for s in shops],dtype=np.int32)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.is_file():
        with np.load(output,allow_pickle=False) as original:
            if set(original.files)!=set(data) or any(not np.array_equal(original[k],v) for k,v in data.items()):
                raise ValueError('Reconstructed backup corpus differs from existing asset')
    else:np.savez_compressed(output,**data)
    rec=dict(version=1,fit_shops=144,tuning_shops=36,rows=len(data['y']),fit_samples=int((data['shop']<144).sum()),
             rows_positive=int((data['y']>0).sum()),rows_negative=int((data['y']<0).sum()),
             real_branch_steps=sum(s['additional_observed_steps'] for s in shops),real_main_steps=sum(s['steps'] for s in shops),
             sha256=digest(output),shops=shops)
    atomic_json(output.with_suffix('.json'),rec);print({k:v for k,v in rec.items() if k!='shops'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('collect','pack'))
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=6)
    p.add_argument('--out',type=Path,default=STUDY/'qa/tree_corpus')
    p.add_argument('--asset',type=Path,default=ROOT/'configs/drl_rounds/assets/r12_tree_returns.npz');args=p.parse_args()
    torch.set_num_threads(1)
    if args.mode=='pack':combine(args.out,args.asset)
    else:
        if not 0<=args.shard<args.shards:p.error('Invalid shard')
        spec=dict(read(ROOT/'configs/drl_rounds/r11.json'),backup_scrambles=[769013,490973])
        for i in range(args.shard,180,args.shards):
            collect(i,args.out,spec)
            if i%36==args.shard:print('Generated paired training shop',i,flush=True)
