"""Regenerate true paired dispatch returns on independent finite training shops using only public policy inputs."""
import argparse
from pathlib import Path

from _bootstrap import ROOT
import numpy as np

from agent.query_dispatch import ADVISER,CHEAP,RELATION,TOKEN,encode_menu
from attribute_drl_dispatch import dynamic_key,terminal_count
from configs.experiment import config,environment_config
from environment.public import SchedulingEnv
from forecast_episodes import PublicFrames
from intervention_learning import training_shop
from result.storage import atomic_json,digest,object_hash
from train_drl_epochs import STUDY,read


def returned(env,action,physical,cache):
    env.step(env.candidate_actions()[action]);trail=[];actual=1
    while not env.done:
        key=dynamic_key(env)
        if key in cache:total=cache[key];break
        trail.append(key);legal=env.candidate_actions();a=legal[0]
        if len(legal)>1:a=legal[int(physical(env.public_state())[:,28].argmax())]
        env.step(a);actual+=1
    else:total=terminal_count(env)
    for k in trail:cache[k]=total
    return total,actual


def collect(k,out,spec):
    file=out/'raw'/f'{k:04}.npz';file.parent.mkdir(parents=True,exist_ok=True);marker=file.with_suffix('.json')
    if marker.is_file():
        if digest(file)!=read(marker)['sha256']:raise ValueError('Corrupt paired training shard')
        return
    rng=np.random.default_rng(np.random.SeedSequence([285094367,k]));shop=training_shop(rng,k)
    env=SchedulingEnv(shop,environment_config(config()));physical=PublicFrames(spec);tail_cache={};menus=[];offsets=[0];gains=[];steps=0
    while not env.done:
        legal=env.candidate_actions();chosen=legal[0]
        if len(legal)>1:
            f,_=encode_menu(env.public_state(),spec);a=int(f[:,CHEAP].argmax());b=int(f[:,ADVISER].argmax());gain=0
            if a!=b:
                state=env.state_dict();left,n1=returned(SchedulingEnv.from_state_dict(state),a,physical,tail_cache)
                right,n2=returned(SchedulingEnv.from_state_dict(state),b,physical,tail_cache);gain=right-left;steps+=n1+n2
            menus.append(f);offsets.append(offsets[-1]+len(f));gains.append(gain)
            chosen=legal[b if (k%3!=1 or rng.random()<.5) else a]
        env.step(chosen)
    n=terminal_count(env);np.savez_compressed(file,menus=np.concatenate(menus),offset=np.asarray(offsets),gain=np.asarray(gains))
    atomic_json(marker,dict(shop=k,orders=shop.order_count,catalog=object_hash(shop.proc_times),arrivals=object_hash(shop.arrival_times),
                          fulfilled=n,trajectory_steps=env.step_count,physical_branch_steps=steps,sha256=digest(file)))


def combine(out):
    rng=np.random.default_rng(41307829);a=[];b=[];g=[];y=[];shops=[];sizes=[];bg=[];disputes=[];offsets=[0];qo=[0];sources=[]
    for k in range(216):
        f=out/'raw'/f'{k:04}.npz';meta=read(f.with_suffix('.json'));sources.append(meta)
        if digest(f)!=meta['sha256']:raise ValueError(f'Changed training source {k}')
        with np.load(f,allow_pickle=False) as z:flat,off,gain=z['menus'],z['offset'],z['gain']
        ids=set(rng.choice(len(gain),min(len(gain),18),replace=False).tolist()) if k<180 else set()
        for i,(lo,hi) in enumerate(zip(off[:-1],off[1:],strict=True)):
            x=flat[lo:hi];base=int(x[:,CHEAP].argmax());adviser=int(x[:,ADVISER].argmax())
            if base!=adviser:
                a.append(x[base,:TOKEN]);b.append(x[adviser,:TOKEN]);g.append(np.r_[x[:,:28].mean(0),np.log1p(len(x)),np.eye(6)[int(x[0,RELATION])]])
                y.append(gain[i]);shops.append(k);sizes.append(meta['orders']);disputes.append(x);qo.append(qo[-1]+len(x))
            if i in ids:bg.append(x);offsets.append(offsets[-1]+len(x))
    path=out/'r11_paired_returns.npz';np.savez_compressed(path,a=np.asarray(a,dtype=np.float32),b=np.asarray(b,dtype=np.float32),
        g=np.asarray(g,dtype=np.float32),y=np.asarray(y,dtype=np.float32),shop=np.asarray(shops),size=np.asarray(sizes),
        background=np.concatenate(bg),offset=np.asarray(offsets),disputes=np.concatenate(disputes),dispute_offset=np.asarray(qo))
    shipped=ROOT/'configs/drl_rounds/assets/r11_paired_returns.npz'
    if shipped.exists():
        with np.load(shipped,allow_pickle=False) as expected,np.load(path,allow_pickle=False) as actual:
            if set(expected.files)!=set(actual.files) or any(not np.array_equal(expected[k],actual[k]) for k in expected.files):
                raise ValueError('Regenerated policy-learning data differ from the published array values')
    atomic_json(path.with_suffix('.json'),dict(sha256=digest(path),shops=sources,complete_arrays_checked=shipped.is_file()))
    print(path,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('collect','pack'));p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1);p.add_argument('--out',type=Path,default=STUDY/'qa/regenerated_query_corpus');args=p.parse_args()
    if args.shards<1 or not 0<=args.shard<args.shards:p.error('Select a valid worker index and positive worker count')
    if args.command=='pack':combine(args.out)
    else:
        spec=read(ROOT/'configs/drl_rounds/r11.json')
        for k in range(args.shard,216,args.shards):collect(k,args.out,spec)
