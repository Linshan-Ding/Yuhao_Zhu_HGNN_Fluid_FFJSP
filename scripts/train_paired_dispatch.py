"""Train the posterior-return actor on 1,500 physically settled fixed-shop rollouts."""
import argparse
from copy import deepcopy
import os
import time

from _bootstrap import ROOT
import numpy as np
import psutil
import torch

from agent.paired_dispatch import PairedDispatchActor, base_frame, evidence_frame
from build_tree_corpus import population_shop
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from experience_graph_learning import TrajectoryGraph, current_state_key, rollout, step
from resource_price_learning import PriceReturns, improve_price
from result.provenance import source_hash
from result.storage import atomic_json, atomic_torch_save, digest, object_hash, run_lock, state_hash
from train_drl_epochs import ANCHOR, light, read, round_path
from train_resource_prices import stream_hash
from train_tree_policy import seal_tree

PLAN = ROOT/"configs/paired_search_comparison.json"
OUT = ROOT/"result/paired_search_comparison"


class PosteriorGraph(TrajectoryGraph):
    def __init__(self,spec):
        super().__init__()
        self.spec = spec

    def observe(self,env):
        key = current_state_key(env)
        if key not in self.by_state:
            frame,work = evidence_frame(env.public_state(),self.spec)
            self.native += work
            self.by_state[key] = len(self.frames)
            self.frames.append(frame)
            self.edges.append({})
        return self.by_state[key]


class Reference(torch.nn.Module):
    def forward(self,x,mask):
        return x[:,:,36].masked_fill(~mask,-1e9),torch.zeros(len(x))


def freeze(method):
    plan = read(PLAN)
    arm = next((m for m in plan["methods"] if m["id"]==method and m["role"] in ("main","ablation")),None)
    if arm is None:
        raise ValueError("Unregistered training method")
    base = read(round_path(15)/"freeze.json")
    files = dict(base["files"])
    for p in ("configs/paired_search_comparison.json","agent/paired_dispatch.py","scripts/train_paired_dispatch.py",
              "agent/_causal_six_population.py","agent/_causal_six_native.py"):
        files[p] = digest(ROOT/p)
    ident = dict(base,spec=dict(plan["actor"],name=arm["label"],policy=arm["policy"]),files=files,seeds=plan["training_seeds"])
    root = OUT/"training"/method
    with run_lock(root):
        mark = root/"freeze.json"
        if mark.exists() and read(mark)!=ident:
            raise ValueError("Previously frozen posterior actor training changed")
        if not mark.exists():
            atomic_json(mark,ident)
    return root,ident


def train(method,seed):
    root,ident = freeze(method)
    spec = ident["spec"]
    identity,run = object_hash(ident),root/f"seed{seed}"
    if (seed not in ident["seeds"] or digest(ANCHOR)!=ident["training_case"] or source_hash()!=ident["environment"]
            or any(digest(ROOT/k)!=v for k,v in ident["files"].items())):
        raise ValueError("A registered training input changed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed+157279)
    with run_lock(run):
        if (run/"complete.json").exists():
            seal = read(run/"complete.json")
            if seal["identity"]!=identity or any(digest(run/k)!=v for k,v in seal["files"].items()):
                raise ValueError("Completed training evidence changed")
            return
        corpus = PriceReturns()
        corpus.frames = [base_frame(f) for f in corpus.frames]
        shop,cfg = load_instance_csv(ANCHOR),environment_config(config())
        calibration = [population_shop(spec["calibration_domain"],i) for i in range(spec["calibration_shops"])]
        cache_cal = [PosteriorGraph(spec) for _ in calibration]
        graph = PosteriorGraph(spec)
        actor = PairedDispatchActor(spec)
        retained,reference = deepcopy(actor).eval(),Reference()
        optimizer = torch.optim.AdamW(actor.parameters(),lr=spec["learning_rate"],weight_decay=.005)
        rng = np.random.default_rng(np.random.SeedSequence([63613279,seed]))
        last,initial,population = (run/name for name in ("checkpoint_last.pt","checkpoint_initial.pt","training_population.json"))
        batch = steps = aux = native_aux = accepted = 0
        receipts,best,elapsed = {},(-1.,-1),0.
        if last.exists():
            cp = torch.load(last,map_location="cpu",weights_only=False)
            if (cp["identity"]!=identity or cp["seed"]!=seed or cp["initial_sha"]!=digest(initial)
                    or cp["population_sha"]!=digest(population) or any(digest(run/k)!=v for k,v in cp["batches"].items())):
                raise ValueError("Changed recovery data")
            actor.load_state_dict(cp["learner"])
            retained.load_state_dict(cp["model"])
            optimizer.load_state_dict(cp["optimizer"])
            rng.bit_generator.state = cp["rng"]
            torch.set_rng_state(cp["torch_rng"])
            graph.__dict__.update(cp["graph"])
            batch,best,accepted = cp["batch"],cp["best"],cp["accepted"]
            steps,aux,native_aux,elapsed,receipts = cp["steps"],cp["aux"],cp["native_aux"],cp["seconds"],cp["batches"]
        else:
            started = time.monotonic()
            pre = torch.optim.AdamW(actor.parameters(),lr=spec["prefit_learning_rate"],weight_decay=.005)
            random_init = state_hash(actor.state_dict())
            losses = []
            for _ in range(spec["prefit_steps"]):
                loss = corpus.loss(actor,rng,96)
                step(actor,pre,loss)
                losses.append(float(loss.detach()))
            retained.load_state_dict(actor.state_dict())
            atomic_torch_save(light(actor,seed,0,ident),initial)
            atomic_json(population,dict(corpus=corpus.meta["sha256"],population_shops=108,
                data_steps=sum(r["real_steps"]+r["assembled_steps"] for r in corpus.meta["shops"]),
                initial_random_weights=random_init,initial_prefitted_weights=state_hash(actor.state_dict()),
                prefit_steps=len(losses),prefit_losses=losses,calibration=[stream_hash(s) for s in calibration]))
            elapsed = time.monotonic()-started
        initial_sha,pop_sha = digest(initial),digest(population)
        while batch<125:
            started = time.monotonic()
            temperature,epsilon = .85-.35*batch/124,.065-.05*batch/124
            generated = population_shop(spec["generated_domain"]+101*seed,batch)
            proxy = PosteriorGraph(spec)
            before = state_hash(actor.state_dict())
            rows,samples,gen,paired,cache,gen_cache = [],[],[],[],{},{}
            for _ in range(8):
                row,trace = rollout(actor,shop,cfg,graph,cache,rng,temperature,epsilon,"on_policy_ppo")
                rows.append(row)
                samples.extend(trace)
            _,witness,policy = graph.solve()
            rows.append(rollout(actor,shop,cfg,graph,cache,rng,temperature,epsilon,"branch_explore",witness,policy)[0])
            goal,witness,_ = graph.solve()
            rows.append(rollout(actor,shop,cfg,graph,cache,rng,temperature,epsilon,"witness_replay",witness)[0])
            if rows[-1]["completed"]!=goal:
                raise ValueError("The fixed-shop witness is infeasible")
            rows.append(rollout(actor,shop,cfg,graph,cache,rng,temperature,epsilon,"greedy_before")[0])
            baseline,_ = rollout(reference,generated,cfg,proxy,{},rng,1.,0.,"paired_reference")
            for _ in range(2):
                row,trace = rollout(actor,generated,cfg,proxy,gen_cache,rng,temperature,epsilon,"on_policy_ppo")
                paired.append((trace,(row["completed"]-baseline["completed"])/np.sqrt(row["orders"])))
                gen.append(row)
            gen.append(baseline)
            metrics = improve_price(actor,optimizer,corpus,graph,witness,samples,paired,rng,spec,temperature,epsilon)
            rows.append(rollout(actor,shop,cfg,graph,{},rng,temperature,epsilon,"greedy_after")[0])
            batch += 1
            checks = []
            hit = False
            if batch==1 or batch%25==0:
                for inst,space in zip(calibration,cache_cal,strict=True):
                    paid = space.native
                    checks.append(rollout(actor,inst,cfg,space,{},rng,1.,0.,"calibration")[0])
                    native_aux += space.native-paid
                proposed = (float(np.mean([r["eta"] for r in checks])),rows[-1]["completed"])
                if proposed>best:
                    best,hit,accepted = proposed,True,accepted+1
                    retained.load_state_dict(actor.state_dict())
            for j,row in enumerate(rows):
                row["epoch"] = 12*(batch-1)+j+1
            steps += sum(r["steps"] for r in rows)
            aux += sum(r["steps"] for r in gen+checks)
            native_aux += proxy.native
            elapsed += time.monotonic()-started
            update = dict(**metrics,batch=batch,epoch=12*batch,steps=steps,imagined_steps=aux,
                optimizer_steps=spec["update_steps"]+(spec["prefit_steps"] if batch==1 else 0),seconds=elapsed,
                behavior_sha=before,updated_sha=state_hash(actor.state_dict()),retained_sha=state_hash(retained.state_dict()),
                incumbent_orders=best[1],calibration_eta=best[0],accepted=hit,accepted_policies=accepted,
                native_expansions=graph.native+native_aux,witness_return=goal,generated_reference_orders=baseline["completed"],
                sampled_minus_reference_orders=[r["completed"]-baseline["completed"] for r in gen[:2]])
            name = f"batches/{batch:04}.json"
            atomic_json(run/name,dict(rows=rows,generated=gen,generated_shop=stream_hash(generated),calibration=checks,update=update))
            receipts[name] = digest(run/name)
            # Store the graph as plain attributes so checkpoints resume through any script entry point.
            atomic_torch_save(dict(identity=identity,seed=seed,batch=batch,epoch=batch*12,graph=vars(graph),best=best,
                model=retained.state_dict(),learner=actor.state_dict(),optimizer=optimizer.state_dict(),batches=receipts,
                rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),accepted=accepted,steps=steps,aux=aux,
                native_aux=native_aux,seconds=elapsed,initial_sha=initial_sha,population_sha=pop_sha),last)
            atomic_json(run/"progress.json",dict(batch=batch,epoch=batch*12,steps=steps,incumbent=best[1],
                        observed_best=goal,calibration_eta=best[0],accepted=accepted,seconds=elapsed,pid=os.getpid()))
            if batch==1 or batch%10==0:
                print(f"{method}, seed {seed}, epoch {batch*12}, retained calibration {best}",flush=True)
        seal_tree(run,ident,retained,seed,steps,aux)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method",choices=("paired_ppo","mean_return_ppo","no_posterior_ppo"))
    p.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    args = p.parse_args()
    if os.name=="nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    train(args.method,args.seed)
