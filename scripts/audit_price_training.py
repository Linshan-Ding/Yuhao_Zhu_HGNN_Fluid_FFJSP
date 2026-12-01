"""Re-execute fixed-shop training actions and check PPO updates for a registered model."""
import argparse
from collections import Counter

from _bootstrap import ROOT
import numpy as np
import torch

from compare_price_family import OUT, PLAN, fingerprint, training_root
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from environment.public import SchedulingEnv
from result.storage import atomic_json, digest, object_hash, read_csv, run_lock, state_hash
from train_drl_epochs import ANCHOR, read
from verify_resource_price_training import verify_block


def audit(m,seed):
    root = training_root(m)
    run = root/f"seed{seed}"
    seal = read(run/"complete.json")
    identity = fingerprint(m,seed,thorough=True)
    evidence = dict(training=identity,case=digest(ANCHOR),auditor=digest(__file__),
                    update_checker=digest(ROOT/"scripts/verify_resource_price_training.py"))
    folder = OUT/"training_audit"/m["id"]/f"seed{seed}"
    with run_lock(folder):
        dest = folder/"verified.json"
        if dest.exists() and read(dest)["identity"]==evidence:
            return read(dest)
        spec = read(root/"freeze.json")["spec"]
        cp = torch.load(run/"checkpoint_initial.pt",map_location="cpu",weights_only=False)
        if cp["identity"]!=identity["training"] or cp["model_sha"]!=state_hash(cp["model"]) or cp["epoch"]!=0:
            raise ValueError("Invalid independent policy initialization")
        previous = None
        cfg, shop = environment_config(config()), load_instance_csv(ANCHOR)
        epochs = read_csv(run/"epochs.csv")
        roles, trace_hashes = Counter(), []
        steps = on_time = 0
        for batch in range(1,126):
            record = read(run/f"batches/{batch:04}.json")
            if batch==1 and record["update"]["behavior_sha"]!=cp["model_sha"]:
                raise ValueError("First PPO sampling weights differ from initialization")
            previous = verify_block(record,previous,spec,seed,batch)
            for row in record["rows"]:
                env = SchedulingEnv(shop,cfg)
                for action in row["actions"]:
                    move = tuple(action)
                    if env.done or move not in env.candidate_actions():
                        raise ValueError("Training contains an illegal dispatch")
                    env.step(move)
                epoch = len(trace_hashes)+1
                csv_row = epochs[epoch-1]
                if (not env.done or env.truncated or np.any(env.order_outcome<0)
                        or env.step_count!=row["steps"] or env.n_completed!=row["completed"]
                        or env.n_completed!=int(env.order_outcome.sum()) or row["orders"]!=shop.order_count
                        or row["epoch"]!=epoch or int(csv_row["epoch"])!=epoch or csv_row["role"]!=row["role"]
                        or int(csv_row["completed"])!=env.n_completed or int(csv_row["steps"])!=env.step_count
                        or abs(float(csv_row["eta"])-env.eta)>1e-12):
                    raise ValueError(f"Incorrect settled training epoch {epoch}")
                trace_hashes.append(object_hash(row["actions"]))
                roles[row["role"]]+=1
                steps+=env.step_count
                on_time+=env.n_completed
        final = torch.load(run/"checkpoint_final.pt",map_location="cpu",weights_only=False)
        if (len(epochs)!=len(trace_hashes) or len(epochs)!=1500 or steps!=seal["steps"]
                or final["model_sha"]!=state_hash(final["model"]) or final["model_sha"]!=previous["retained_sha"]
                or previous["aux"]!=seal["imagined_steps"] or final["identity"]!=identity["training"]):
            raise ValueError("Weights, training budget or physical episodes differ from the completion seal")
        result = dict(identity=evidence,method=m["id"],seed=seed,epochs=len(epochs),steps=steps,
                      all_resolved=len(epochs)*shop.order_count,on_time=on_time,roles=dict(roles),
                      ordered_traces=object_hash(trace_hashes),auxiliary_steps=seal["imagined_steps"],
                      optimizer_steps=seal["optimizer_steps"],initial_network=cp["model_sha"],
                      final_network=final["model_sha"],retained_greedy_orders=previous["best"][0])
        atomic_json(dest,result)
        return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method",choices=("capacity_ppo","fixed_mix_ppo","price_only_ppo"))
    p.add_argument("--seed",type=int,choices=(1,2,3))
    args=p.parse_args()
    for method in read(PLAN)["methods"]:
        if method["role"] not in ("main","ablation") or (args.method and method["id"]!=args.method):
            continue
        for seed in ([args.seed] if args.seed else (1,2,3)):
            result=audit(method,seed)
            print(method["id"],seed,result["epochs"],result["steps"],result["retained_greedy_orders"],flush=True)
