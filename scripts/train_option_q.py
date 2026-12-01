"""Train a continuation-conditioned deep double-Q network with physically settled full-epoch rewards."""
import argparse
from collections import deque
from copy import deepcopy
import os
from pathlib import Path
import time

from _bootstrap import ROOT
import numpy as np
import psutil
import torch

from agent.option_quantiles import OptionQuantileQ
from build_tree_corpus import population_shop
from configs.experiment import config,environment_config
from data.generator import load_instance_csv
from experience_graph_learning import step
from option_q_learning import OptionCorpus,OptionGraph,double_loss,execute,fixed_comparisons,transitions
from result.provenance import source_hash
from result.storage import atomic_json,atomic_torch_save,digest,object_hash,run_lock,state_hash
from train_drl_epochs import ANCHOR,light,read,round_path
from train_resource_prices import stream_hash
from train_tree_policy import seal_tree


def freeze(number=16):
    root=round_path(number)
    spec=read(ROOT/f"configs/drl_rounds/r{number:02}.json")
    if spec["architecture"]!="option_quantile_q" or config()["instance_study"]["epochs"]!=spec["epochs"] or spec["epochs"]!=1500:
        raise ValueError("Different registered epoch budget")
    shared=read(round_path(15)/"freeze.json")["files"]
    names=set(shared)|set(spec["additional_sources"])|{f"configs/drl_rounds/r{number:02}.json"}
    files={k:digest(ROOT/k) for k in sorted(names)}
    if any(files[k]!=v for k,v in shared.items()):
        raise ValueError("A shared frozen simulator or public planner changed")
    ident=dict(spec=spec,files=files,seeds=[1,2,3],environment=source_hash(),training_case=digest(ANCHOR))
    with run_lock(root):
        if (root/"freeze.json").is_file() and read(root/"freeze.json")!=ident:
            raise ValueError("A different Q learner owns this experiment")
        for k,h in files.items():
            f=root/"source"/k
            if not f.exists():
                f.parent.mkdir(parents=True,exist_ok=True)
                f.write_bytes((ROOT/k).read_bytes())
            if digest(f)!=h:
                raise ValueError(f"Corrupt registered dependency {k}")
        atomic_json(root/"freeze.json",ident)
    return ident


def improve(model,target,optimizer,population,graph,witness,bank,generated,rng,spec):
    values,_=graph.values()
    records=[]
    for _ in range(spec["update_steps"]):
        fixed_td,fixed_mc=double_loss(model,target,bank,rng,64)
        gen_td,gen_mc=double_loss(model,target,generated,rng,64)
        crossed=population.option_loss(model,rng,48)
        partial=population.partial_loss(model,rng,48)
        local=fixed_comparisons(model,graph,values,witness,rng)
        loss=.14*fixed_td+.24*gen_td+.04*fixed_mc+.07*gen_mc+1.20*crossed+.45*partial+.75*local
        norm=step(model,optimizer,loss)
        records.append([*[float(v.detach()) for v in (fixed_td,gen_td,fixed_mc,gen_mc,crossed,partial,local)],norm])
    with torch.no_grad():
        for moving,current in zip(target.parameters(),model.parameters(),strict=True):
            moving.lerp_(current,spec["target_rate"])
    return dict(zip(("fixed_td","generated_td","fixed_return_loss","generated_return_loss","quantile_loss",
                     "partial_action_loss","fixed_graph_loss","gradient_norm"),np.mean(records,axis=0),strict=True))


def train(number,seed,root=None,stop_at=None):
    root=round_path(number) if root is None else Path(root)
    run=root/f"seed{seed}"
    ident=read(root/"freeze.json")
    spec,identity=ident["spec"],object_hash(ident)
    if (seed not in ident["seeds"] or digest(ANCHOR)!=ident["training_case"] or source_hash()!=ident["environment"]
            or any(digest(ROOT/k)!=v for k,v in ident["files"].items())):
        raise ValueError("Changed registered training inputs")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(174187+seed)
    with run_lock(run):
        seal=run/"complete.json"
        if seal.is_file():
            done=read(seal)
            if done["identity"]!=identity or any(digest(run/k)!=v for k,v in done["files"].items()):
                raise ValueError("Changed Q-learning completion")
            return
        fixed=load_instance_csv(ANCHOR)
        cfg=environment_config(config())
        population=OptionCorpus()
        calibration=[population_shop(spec["calibration_domain"],i) for i in range(spec["calibration_shops"])]
        spaces=[OptionGraph() for _ in calibration]
        graph=OptionGraph()
        model=OptionQuantileQ(spec)
        target=deepcopy(model).eval()
        retained=deepcopy(model).eval()
        ref=deepcopy(model).eval()
        ref.view="six_only"
        rng=np.random.default_rng(np.random.SeedSequence([53302933,seed]))
        fixed_bank,gen_bank=deque(maxlen=2048),deque(maxlen=3072)
        optimizer=torch.optim.AdamW(model.parameters(),lr=spec["learning_rate"],weight_decay=.003)
        batch=steps=aux=work=accepted=0
        elapsed=0.
        best=(-1,-1.)
        receipts={}
        last,initial,pop=run/"checkpoint_last.pt",run/"checkpoint_initial.pt",run/"training_population.json"
        if last.exists():
            cp=torch.load(last,weights_only=False,map_location="cpu")
            if (cp["identity"]!=identity or cp["seed"]!=seed or any(digest(run/k)!=v for k,v in cp["batches"].items())
                    or digest(initial)!=cp["initial_sha"] or digest(pop)!=cp["population_sha"]):
                raise ValueError("Corrupt double-Q checkpoint")
            model.load_state_dict(cp["learner"])
            target.load_state_dict(cp["target"])
            retained.load_state_dict(cp["model"])
            optimizer.load_state_dict(cp["optimizer"])
            fixed_bank,gen_bank=cp["fixed_bank"],cp["generated_bank"]
            batch,steps,aux,work,accepted=cp["batch"],cp["steps"],cp["aux"],cp["work"],cp["accepted"]
            elapsed,graph,best,receipts=cp["seconds"],cp["graph"],cp["best"],cp["batches"]
            rng.bit_generator.state=cp["rng"]
            torch.set_rng_state(cp["torch_rng"])
        else:
            started=time.monotonic()
            weights=state_hash(model.state_dict())
            pre=torch.optim.AdamW(model.parameters(),lr=spec["prefit_learning_rate"],weight_decay=.003)
            results=[]
            for _ in range(spec["prefit_steps"]):
                first=population.option_loss(model,rng,48)
                second=population.partial_loss(model,rng,60)
                step(model,pre,1.3*first+.52*second)
                results.append([float(v.detach()) for v in (first,second)])
            retained.load_state_dict(model.state_dict())
            target.load_state_dict(model.state_dict())
            atomic_torch_save(light(model,seed,0,ident),initial)
            atomic_json(pop,dict(crossed=population.meta["sha256"],physical_comparisons=population.partial.meta["sha256"],
                measured_population=population.meta["summary"],random_sha=weights,prefitted_sha=state_hash(model.state_dict()),
                prefit_steps=spec["prefit_steps"],prefit_loss=results,calibration=[stream_hash(s) for s in calibration]))
            elapsed=time.monotonic()-started
        initial_sha,pop_sha=digest(initial),digest(pop)
        while batch<125 and (stop_at is None or batch<stop_at):
            started=time.monotonic()
            epsilon=.40-.34*batch/124.
            shop=population_shop(spec["generated_domain"]+101*seed,batch)
            proxy=OptionGraph()
            cache,other,rows,generated={},{},[],[]
            before=state_hash(model.state_dict())
            for _ in range(8):
                r,path=execute(model,fixed,cfg,graph,cache,rng,epsilon,"epsilon_greedy")
                fixed_bank.extend(transitions(graph,path,r["completed"],rng))
                rows.append(r)
            _,witness,policy=graph.solve()
            r,path=execute(model,fixed,cfg,graph,cache,rng,epsilon,"branch_explore",witness,policy)
            fixed_bank.extend(transitions(graph,path,r["completed"],rng))
            rows.append(r)
            value,witness,_=graph.solve()
            r,path=execute(model,fixed,cfg,graph,cache,rng,0.,"witness_replay",witness)
            if r["completed"]!=value:
                raise ValueError("Invalid physically measured optimal training path")
            fixed_bank.extend(transitions(graph,path,r["completed"],rng))
            rows.append(r)
            r,path=execute(model,fixed,cfg,graph,cache,rng,0.,"greedy_before")
            rows.append(r)
            fixed_bank.extend(transitions(graph,path,r["completed"],rng))
            for _ in range(2):
                r,path=execute(model,shop,cfg,proxy,other,rng,epsilon,"epsilon_greedy")
                gen_bank.extend(transitions(proxy,path,r["completed"],rng))
                generated.append(r)
            r,path=execute(ref,shop,cfg,proxy,{},rng,0.,"paired_reference")
            gen_bank.extend(transitions(proxy,path,r["completed"],rng))
            generated.append(r)
            metrics=improve(model,target,optimizer,population,graph,witness,fixed_bank,gen_bank,rng,spec)
            r,path=execute(model,fixed,cfg,graph,{},rng,0.,"greedy_after")
            fixed_bank.extend(transitions(graph,path,r["completed"],rng))
            rows.append(r)
            batch+=1
            validation=[]
            hit=False
            if r["completed"]>best[0] or (r["completed"]==best[0] and (batch%10==0 or batch==125)):
                for scenario,space in zip(calibration,spaces,strict=True):
                    prior=space.native
                    trial,_=execute(model,scenario,cfg,space,{},rng,0.,"calibration")
                    validation.append(trial)
                    work+=space.native-prior
                proposal=(r["completed"],float(np.mean([t["eta"] for t in validation])))
                if proposal>best:
                    best=proposal
                    retained.load_state_dict(model.state_dict())
                    accepted+=1
                    hit=True
            for i,outcome in enumerate(rows):
                outcome["epoch"]=12*(batch-1)+i+1
            steps+=sum(r["steps"] for r in rows)
            aux+=sum(r["steps"] for r in generated+validation)
            work+=proxy.native
            elapsed+=time.monotonic()-started
            u=dict(**metrics,batch=batch,epoch=12*batch,steps=steps,imagined_steps=aux,epsilon=epsilon,seconds=elapsed,
                optimizer_steps=spec["update_steps"]+(spec["prefit_steps"] if batch==1 else 0),
                behavior_sha=before,updated_sha=state_hash(model.state_dict()),target_sha=state_hash(target.state_dict()),
                retained_sha=state_hash(retained.state_dict()),incumbent_orders=best[0],witness_return=value,
                accepted=hit,accepted_policies=accepted,calibration_eta=best[1],native_expansions=work+graph.native,
                fixed_buffer=len(fixed_bank),generated_buffer=len(gen_bank))
            name=f"batches/{batch:04}.json"
            atomic_json(run/name,dict(rows=rows,generated=generated,generated_shop=stream_hash(shop),calibration=validation,update=u))
            receipts[name]=digest(run/name)
            atomic_torch_save(dict(identity=identity,seed=seed,epoch=12*batch,batch=batch,steps=steps,aux=aux,work=work,
                accepted=accepted,best=best,graph=graph,batches=receipts,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                seconds=elapsed,model=retained.state_dict(),learner=model.state_dict(),target=target.state_dict(),
                optimizer=optimizer.state_dict(),fixed_bank=fixed_bank,generated_bank=gen_bank,initial_sha=initial_sha,population_sha=pop_sha),last)
            atomic_json(run/"progress.json",dict(batch=batch,epoch=12*batch,steps=steps,incumbent=best[0],observed_best=value,
                accepted=accepted,calibration_eta=best[1],seconds=elapsed,pid=os.getpid()))
            if batch%10==0:
                print(number,seed,batch*12,best,value,flush=True)
        if batch==125:
            seal_tree(run,ident,retained,seed,steps,aux)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","train"))
    p.add_argument("--round",type=int,default=16)
    p.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    a=p.parse_args()
    if os.name=="nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    freeze(a.round) if a.mode=="freeze" else train(a.round,a.seed)
