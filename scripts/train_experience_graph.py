"""Train a population trajectory-graph actor–critic on complete, physically executed epochs."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import time

from _bootstrap import ROOT
import numpy as np
import psutil
import torch

from agent.experience_graph import ExperienceGraphActor
from build_tree_corpus import population_shop
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from experience_graph_learning import TrainingReturns, TrajectoryGraph, improve, rollout, step
from result.provenance import source_hash
from result.storage import atomic_json, atomic_torch_save, digest, object_hash, run_lock, state_hash
from train_drl_epochs import ANCHOR, light, read, round_path
from train_tree_policy import seal_tree


def freeze(number=14):
    root = round_path(number)
    spec = read(ROOT/f"configs/drl_rounds/r{number:02}.json")
    if spec["architecture"]!="experience_graph" or spec["epochs"]!=1500 or config()["instance_study"]["epochs"]!=1500:
        raise ValueError("Use the full registered fixed-instance epoch budget")
    # The existing study freezes many shared files. Use the identical physical environment,
    # and pin every additional dependency actually used by this fast policy and its training.
    inherited = read(round_path(12)/"freeze.json")["files"]
    names = sorted(set(inherited) | set(spec["additional_sources"]) | {f"configs/drl_rounds/r{number:02}.json"})
    files = {k:digest(ROOT/k) for k in names}
    for k,h in inherited.items():
        if h!=files[k]:
            raise ValueError(f"The shared physical training dependency changed: {k}")
    identity = dict(spec=spec,files=files,seeds=[1,2,3],environment=source_hash(),training_case=digest(ANCHOR))
    with run_lock(root):
        if (root/"freeze.json").exists() and read(root/"freeze.json")!=identity:
            raise ValueError("A different setup was already registered")
        for k,h in files.items():
            target = root/"source"/k
            if not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes((ROOT/k).read_bytes())
            if digest(target)!=h:
                raise ValueError(f"A registered source is damaged: {k}")
        atomic_json(root/"freeze.json",identity)
    return identity


def train(number,seed,root=None,stop_at=None):
    root = Path(root) if root is not None else round_path(number)
    run = root/f"seed{seed}"
    ident = read(root/"freeze.json")
    spec = ident["spec"]
    if (seed not in ident["seeds"] or digest(ANCHOR)!=ident["training_case"] or source_hash()!=ident["environment"]
            or any(digest(ROOT/k)!=v for k,v in ident["files"].items())):
        raise ValueError("A registered training input changed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed+786971)
    with run_lock(run):
        finish = run/"complete.json"
        if finish.exists():
            seal = read(finish)
            if seal["identity"]!=object_hash(ident) or any(digest(run/k)!=v for k,v in seal["files"].items()):
                raise ValueError("A finished seed has inconsistent evidence")
            return
        t0 = time.monotonic()
        model = ExperienceGraphActor(spec)
        retained = deepcopy(model).eval()
        corpus = TrainingReturns()
        fixed = load_instance_csv(ANCHOR)
        cfg = environment_config(config())
        calibration = [population_shop(spec["calibration_domain"],i) for i in range(spec["calibration_shops"])]
        calibration_graphs = [TrajectoryGraph() for _ in calibration]
        graph = TrajectoryGraph()
        rng = np.random.default_rng(np.random.SeedSequence([28519469,seed]))
        optimizer = torch.optim.AdamW(model.parameters(),lr=spec["learning_rate"],weight_decay=.005)
        best = (-1,-1.)
        accepted = batch = steps = aux = native_aux = 0
        seconds = 0.
        last = run/"checkpoint_last.pt"
        batch_hashes = {}
        if last.exists():
            cp = torch.load(last,map_location="cpu",weights_only=False)
            if cp["identity"]!=object_hash(ident) or any(digest(run/k)!=v for k,v in cp["batches"].items()):
                raise ValueError("A committed training batch changed before recovery")
            if digest(run/"checkpoint_initial.pt")!=cp["initial_sha"] or digest(run/"training_population.json")!=cp["population_sha"]:
                raise ValueError("Recovery detected a different initialization or training population")
            model.load_state_dict(cp["learner"])
            retained.load_state_dict(cp["model"])
            optimizer.load_state_dict(cp["optimizer"])
            rng.bit_generator.state = cp["rng"]
            torch.set_rng_state(cp["torch_rng"])
            batch,graph,best,accepted = cp["batch"],cp["graph"],cp["best"],cp["accepted"]
            steps,aux,native_aux,seconds = cp["steps"],cp["aux"],cp["native_aux"],cp["seconds"]
            batch_hashes = cp["batches"]
        else:
            initial_sha = state_hash(model.state_dict())
            pre = torch.optim.AdamW(model.parameters(),lr=spec["prefit_learning_rate"],weight_decay=.005)
            pre_losses = []
            for _ in range(spec["prefit_steps"]):
                loss = corpus.loss(model,rng,96)
                step(model,pre,loss)
                pre_losses.append(float(loss.detach()))
            retained.load_state_dict(model.state_dict())
            atomic_torch_save(light(model,seed,0,ident),run/"checkpoint_initial.pt")
            atomic_json(run/"training_population.json",dict(corpus=corpus.meta["sha256"],population_shops=108,
                data_steps=sum(r["real_steps"]+r["assembled_steps"] for r in corpus.meta["shops"]),
                initial_random_weights=initial_sha,initial_prefitted_weights=state_hash(model.state_dict()),
                prefit_steps=spec["prefit_steps"],prefit_losses=pre_losses,
                calibration=[object_hash([s.proc_times,s.order_product,s.arrival_times,s.due_dates]) for s in calibration]))
        initial_sha = digest(run/"checkpoint_initial.pt")
        pop_sha = digest(run/"training_population.json")
        while batch<125 and (stop_at is None or batch<stop_at):
            begin = time.monotonic()
            rate = batch/124.
            temperature,epsilon = 1.05-.40*rate,.09-.07*rate
            generated = population_shop(spec["generated_domain"]+seed*101, batch)
            generation_graph = TrajectoryGraph()
            cache,gen_cache,rows,sampled,aux_rows = {},{},[],[],[]
            before = state_hash(model.state_dict())
            for _ in range(8):
                r,trace = rollout(model,fixed,cfg,graph,cache,rng,temperature,epsilon,"on_policy_ppo")
                rows.append(r)
                sampled.extend(trace)
            _,witness,policy = graph.solve()
            r,_ = rollout(model,fixed,cfg,graph,cache,rng,temperature,epsilon,"branch_explore",witness,policy)
            rows.append(r)
            goal,witness,_ = graph.solve()
            r,_ = rollout(model,fixed,cfg,graph,cache,rng,temperature,epsilon,"witness_replay",witness)
            if r["completed"]!=goal:
                raise ValueError("An assembled training path differs from its actual physical return")
            rows.append(r)
            r,_ = rollout(model,fixed,cfg,graph,cache,rng,temperature,epsilon,"greedy_before")
            rows.append(r)
            gen_trace = []
            for _ in range(3):
                r,trace = rollout(model,generated,cfg,generation_graph,gen_cache,rng,temperature,epsilon,"on_policy_ppo")
                aux_rows.append(r)
                gen_trace.extend(trace)
            metrics = improve(model,optimizer,corpus,graph,witness,sampled,gen_trace,rng,spec,temperature,epsilon)
            r,_ = rollout(model,fixed,cfg,graph,{},rng,temperature,epsilon,"greedy_after")
            rows.append(r)
            batch += 1
            validation = []
            hit = False
            if r["completed"]>best[0] or (r["completed"]==best[0] and (batch%5==0 or batch==125)):
                for shop,space in zip(calibration,calibration_graphs,strict=True):
                    previous_cost = space.native
                    measured,_ = rollout(model,shop,cfg,space,{},rng,1.,0.,"calibration")
                    native_aux += space.native-previous_cost
                    validation.append(measured)
                trial = (r["completed"],float(np.mean([v["eta"] for v in validation])))
                if trial>best:
                    best = trial
                    retained.load_state_dict(model.state_dict())
                    accepted += 1
                    hit = True
            for j,row in enumerate(rows):
                row["epoch"] = 12*(batch-1)+j+1
            steps += sum(v["steps"] for v in rows)
            aux += sum(v["steps"] for v in [*aux_rows,*validation])
            native_aux += generation_graph.native
            seconds += time.monotonic()-(t0 if batch==1 and not last.exists() else begin)
            update = dict(**metrics,batch=batch,epoch=12*batch,steps=steps,imagined_steps=aux,
                optimizer_steps=spec["update_steps"]+(spec["prefit_steps"] if batch==1 else 0),seconds=seconds,
                behavior_sha=before,updated_sha=state_hash(model.state_dict()),retained_sha=state_hash(retained.state_dict()),
                incumbent_orders=best[0],accepted_policies=accepted,calibration_eta=best[1],witness_return=goal,
                native_expansions=graph.native+native_aux,accepted=hit)
            name = f"batches/{batch:04}.json"
            atomic_json(run/name,dict(rows=rows,update=update,generated=aux_rows,calibration=validation,
                 generated_shop=object_hash([generated.proc_times,generated.order_product,generated.arrival_times,generated.due_dates])))
            batch_hashes[name]=digest(run/name)
            atomic_torch_save(dict(identity=object_hash(ident),seed=seed,batch=batch,epoch=12*batch,graph=graph,
                best=best,model=retained.state_dict(),learner=model.state_dict(),optimizer=optimizer.state_dict(),
                rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),accepted=accepted,steps=steps,aux=aux,
                native_aux=native_aux,seconds=seconds,batches=batch_hashes,initial_sha=initial_sha,population_sha=pop_sha),last)
            atomic_json(run/"progress.json",dict(epoch=12*batch,batch=batch,steps=steps,incumbent=best[0],
                        observed_best=goal,calibration_eta=best[1],accepted=accepted,seconds=seconds,pid=os.getpid()))
            if batch%10==0:
                print(f"Round {number}, seed {seed}, epoch {12*batch}, retained {best}, observed path {goal}",flush=True)
        if batch==125:
            seal_tree(run,ident,retained,seed,steps,aux)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","train"))
    parser.add_argument("--round",type=int,default=14)
    parser.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    args=parser.parse_args()
    if os.name=="nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    freeze(args.round) if args.mode=="freeze" else train(args.round,args.seed)
