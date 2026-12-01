"""Independently train the two capacity-price PPO ablations on the frozen 1,500-epoch schedule.

The rollout/update loop mirrors the archived round-15 executable. That original source is
part of the identity of the already completed full model. All three arms share rollout,
PPO, pretraining, population data and checkpoint serialization.
"""
import argparse
from copy import deepcopy
import os
import time

from _bootstrap import ROOT
import numpy as np
import psutil
import torch

from agent.price_family import build_price_policy
from build_tree_corpus import population_shop
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from experience_graph_learning import rollout, step
from resource_price_learning import PriceGraph, PriceReturns, improve_price
from result.provenance import source_hash
from result.storage import atomic_json, atomic_torch_save, digest, object_hash, run_lock, state_hash
from train_drl_epochs import ANCHOR, light, read, round_path
from train_resource_prices import stream_hash
from train_tree_policy import seal_tree

PLAN = ROOT/"configs/price_comparison.json"
OUT = ROOT/"result/price_comparison"


def freeze_variant(method):
    registered = read(PLAN)
    variant = next((m for m in registered["methods"] if m["id"] == method and m["role"] == "ablation"), None)
    if variant is None:
        raise ValueError(f"Not a registered training ablation: {method}")
    base = read(round_path(15)/"freeze.json")
    spec = dict(base["spec"], name=variant["label"], price_policy=variant["policy"])
    files = dict(base["files"])
    for name in ("scripts/train_price_family.py", "agent/price_family.py", "configs/price_comparison.json"):
        files[name] = digest(ROOT/name)
    identity = dict(base, spec=spec, files=files, base_training=object_hash(base))
    root = OUT/"training"/method
    with run_lock(root):
        marker = root/"freeze.json"
        if marker.exists():
            if read(marker) != identity:
                raise ValueError(f"Previously frozen training inputs differ for {method}")
        else:
            atomic_json(marker,identity)
    return root


def train(method, seed, stop_at=None):
    root = freeze_variant(method)
    run = root/f"seed{seed}"
    ident = read(root/"freeze.json")
    spec, identity = ident["spec"], object_hash(ident)
    if (seed not in ident["seeds"] or digest(ANCHOR)!=ident["training_case"] or source_hash()!=ident["environment"]
            or any(digest(ROOT/k)!=v for k,v in ident["files"].items())):
        raise ValueError("A registered training input changed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed+157279)
    with run_lock(run):
        seal = run/"complete.json"
        if seal.exists():
            result = read(seal)
            if result["identity"]!=identity or any(digest(run/k)!=v for k,v in result["files"].items()):
                raise ValueError("A finished seed has damaged evidence")
            return
        corpus = PriceReturns()
        fixed = load_instance_csv(ANCHOR)
        cfg = environment_config(config())
        calibration = [population_shop(spec["calibration_domain"],i) for i in range(spec["calibration_shops"])]
        spaces = [PriceGraph() for _ in calibration]
        graph = PriceGraph()
        model = build_price_policy(spec)
        retained = deepcopy(model).eval()
        reference = deepcopy(model).eval()
        reference.view = "six_only"
        rng = np.random.default_rng(np.random.SeedSequence([63613279,seed]))
        optim = torch.optim.AdamW(model.parameters(),lr=spec["learning_rate"],weight_decay=.005)
        last = run/"checkpoint_last.pt"
        population, initial = run/"training_population.json", run/"checkpoint_initial.pt"
        batch = steps = aux = native_aux = accepted = 0
        best = (-1,-1.)
        receipts = {}
        elapsed = 0.
        if last.exists():
            cp = torch.load(last,map_location="cpu",weights_only=False)
            if (cp["identity"]!=identity or cp["seed"]!=seed or digest(initial)!=cp["initial_sha"]
                    or digest(population)!=cp["population_sha"] or any(digest(run/k)!=v for k,v in cp["batches"].items())):
                raise ValueError("Changed or incomplete committed state")
            model.load_state_dict(cp["learner"])
            retained.load_state_dict(cp["model"])
            optim.load_state_dict(cp["optimizer"])
            rng.bit_generator.state = cp["rng"]
            torch.set_rng_state(cp["torch_rng"])
            batch,graph,best,accepted = cp["batch"],cp["graph"],cp["best"],cp["accepted"]
            steps,aux,native_aux,elapsed,receipts = cp["steps"],cp["aux"],cp["native_aux"],cp["seconds"],cp["batches"]
        else:
            started = time.monotonic()
            random_init = state_hash(model.state_dict())
            pre = torch.optim.AdamW(model.parameters(),lr=spec["prefit_learning_rate"],weight_decay=.005)
            losses = []
            for _ in range(spec["prefit_steps"]):
                loss = corpus.loss(model,rng,96)
                step(model,pre,loss)
                losses.append(float(loss.detach()))
            retained.load_state_dict(model.state_dict())
            atomic_torch_save(light(model,seed,0,ident),initial)
            atomic_json(population,dict(corpus=corpus.meta["sha256"],population_shops=108,
                data_steps=sum(r["real_steps"]+r["assembled_steps"] for r in corpus.meta["shops"]),
                initial_random_weights=random_init,initial_prefitted_weights=state_hash(model.state_dict()),
                prefit_steps=spec["prefit_steps"],prefit_losses=losses,calibration=[stream_hash(s) for s in calibration]))
            elapsed = time.monotonic()-started
        initial_sha, pop_sha = digest(initial),digest(population)
        while batch<125 and (stop_at is None or batch<stop_at):
            started = time.monotonic()
            rate = batch/124.
            temperature,epsilon = .85-.35*rate,.065-.05*rate
            generated = population_shop(spec["generated_domain"]+101*seed,batch)
            proxy = PriceGraph()
            behavior_sha = state_hash(model.state_dict())
            rows, gen, paired, samples, cache, gen_cache = [], [], [], [], {}, {}
            for _ in range(8):
                r,trace = rollout(model,fixed,cfg,graph,cache,rng,temperature,epsilon,"on_policy_ppo")
                rows.append(r)
                samples.extend(trace)
            _, witness, policy = graph.solve()
            r,_ = rollout(model,fixed,cfg,graph,cache,rng,temperature,epsilon,"branch_explore",witness,policy)
            rows.append(r)
            goal,witness,_ = graph.solve()
            r,_ = rollout(model,fixed,cfg,graph,cache,rng,temperature,epsilon,"witness_replay",witness)
            if r["completed"]!=goal:
                raise ValueError("Infeasible fixed-shop witness")
            rows.append(r)
            r,_ = rollout(model,fixed,cfg,graph,cache,rng,temperature,epsilon,"greedy_before")
            rows.append(r)
            baseline,_ = rollout(reference,generated,cfg,proxy,{},rng,1.,0.,"paired_reference")
            for _ in range(2):
                r,trace = rollout(model,generated,cfg,proxy,gen_cache,rng,temperature,epsilon,"on_policy_ppo")
                gen.append(r)
                paired.append((trace,(r["completed"]-baseline["completed"])/np.sqrt(r["orders"])))
            gen.append(baseline)
            metrics = improve_price(model,optim,corpus,graph,witness,samples,paired,rng,spec,temperature,epsilon)
            r,_ = rollout(model,fixed,cfg,graph,{},rng,temperature,epsilon,"greedy_after")
            rows.append(r)
            batch += 1
            validation = []
            hit = False
            if r["completed"]>best[0] or (r["completed"]==best[0] and batch%25==0):
                for shop,space in zip(calibration,spaces,strict=True):
                    prior_work = space.native
                    trial,_ = rollout(model,shop,cfg,space,{},rng,1.,0.,"calibration")
                    validation.append(trial)
                    native_aux += space.native-prior_work
                proposed = (r["completed"],float(np.mean([t["eta"] for t in validation])))
                if proposed>best:
                    best = proposed
                    retained.load_state_dict(model.state_dict())
                    accepted += 1
                    hit = True
            for j,row in enumerate(rows):
                row["epoch"] = 12*(batch-1)+j+1
            steps += sum(v["steps"] for v in rows)
            aux += sum(v["steps"] for v in gen+validation)
            native_aux += proxy.native
            elapsed += time.monotonic()-started
            update = dict(**metrics,batch=batch,epoch=12*batch,steps=steps,imagined_steps=aux,
                optimizer_steps=spec["update_steps"]+(spec["prefit_steps"] if batch==1 else 0),seconds=elapsed,
                behavior_sha=behavior_sha,updated_sha=state_hash(model.state_dict()),retained_sha=state_hash(retained.state_dict()),
                incumbent_orders=best[0],calibration_eta=best[1],accepted=hit,accepted_policies=accepted,
                native_expansions=graph.native+native_aux,witness_return=goal,
                generated_reference_orders=baseline["completed"],sampled_minus_reference_orders=[v["completed"]-baseline["completed"] for v in gen[:2]])
            name = f"batches/{batch:04}.json"
            atomic_json(run/name,dict(rows=rows,generated=gen,generated_shop=stream_hash(generated),
                                      calibration=validation,update=update))
            receipts[name] = digest(run/name)
            atomic_torch_save(dict(identity=identity,seed=seed,batch=batch,epoch=batch*12,graph=graph,best=best,
                model=retained.state_dict(),learner=model.state_dict(),optimizer=optim.state_dict(),batches=receipts,
                rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),accepted=accepted,steps=steps,aux=aux,
                native_aux=native_aux,seconds=elapsed,initial_sha=initial_sha,population_sha=pop_sha),last)
            atomic_json(run/"progress.json",dict(batch=batch,epoch=batch*12,steps=steps,incumbent=best[0],
                        observed_best=goal,calibration_eta=best[1],accepted=accepted,seconds=elapsed,pid=os.getpid()))
            if batch%10==0:
                print(f"{method}, seed {seed}, epoch {batch*12}, retained {best}, graph {goal}",flush=True)
        if batch==125:
            seal_tree(run,ident,retained,seed,steps,aux)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("fixed_mix_ppo", "price_only_ppo"))
    parser.add_argument("--seed", type=int, choices=(1,2,3), required=True)
    args = parser.parse_args()
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    train(args.method, args.seed)
