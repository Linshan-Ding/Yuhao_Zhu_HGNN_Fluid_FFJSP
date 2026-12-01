"""Independently replay training dispatches, weight transitions and checkpoint selection."""
import argparse
from collections import Counter
from fractions import Fraction
import math

from _bootstrap import ROOT
import numpy as np
import torch

from agent.experience_graph import pack
from agent.paired_dispatch import PairedDispatchActor
from build_tree_corpus import population_shop
from compare_paired_search import fingerprint
from agent.tree_baseline import RecourseReference
from configs.experiment import config,environment_config
from data.generator import load_instance_csv
from environment.public import SchedulingEnv
from result.storage import atomic_json,digest,object_hash,read_csv,run_lock,state_hash
from train_drl_epochs import ANCHOR,read
from train_paired_dispatch import OUT,PLAN
from train_resource_prices import stream_hash
from run_redesign_pilot import episode


def calibration_reference():
    torch.set_num_threads(1)
    spec = read(PLAN)["actor"]
    cfg = environment_config(config())
    shops = [population_shop(spec["calibration_domain"],i) for i in range(spec["calibration_shops"])]
    dest = OUT/"audit/calibration_reference"
    evidence = dict(shops=[stream_hash(s) for s in shops],evaluator=digest(__file__),
                    planner=digest(ROOT/"agent/causal_six.py"))
    with run_lock(dest):
        mark = dest/"scores.json"
        if mark.exists() and read(mark)["identity"]==evidence:
            return read(mark)
        planner = RecourseReference({},"six_only")
        rows = [episode(planner,"design",s,cfg)[0] for s in shops]
        result = dict(identity=evidence,rows=rows,mean_eta=float(np.mean([r["eta"] for r in rows])))
        atomic_json(mark,result)
        return result


def settle(shop,cfg,row):
    env = SchedulingEnv(shop,cfg)
    for raw in row["actions"]:
        action = tuple(raw)
        if env.done or action not in env.candidate_actions():
            raise ValueError("A recorded training action is illegal")
        env.step(action)
    if (not env.done or env.truncated or np.any(env.order_outcome<0) or env.step_count!=row["steps"]
            or env.n_completed!=int(env.order_outcome.sum()) or env.n_completed!=row["completed"]
            or row["orders"]!=shop.order_count or abs(env.eta-row["eta"])>1e-12):
        raise ValueError("An archived epoch did not settle its recorded orders")
    return env.n_completed,env.step_count


@torch.no_grad()
def policy_change(initial,final,frames,spec):
    left,right = PairedDispatchActor(spec).eval(),PairedDispatchActor(spec).eval()
    left.load_state_dict(initial)
    right.load_state_dict(final)
    changed = reference_changes = total = 0
    absolute = 0.
    for i in range(0,len(frames),128):
        x,mask = pack(frames[i:i+128])
        p,q = left(x,mask)[0],right(x,mask)[0]
        changed += int((p.argmax(1)!=q.argmax(1)).sum())
        reference_changes += int((q.argmax(1)!=x[:,:,36].argmax(1)).sum())
        absolute += float((p.softmax(1)-q.softmax(1)).abs().sum())/2
        total += len(x)
    return dict(visited_states=total,changed_from_prefit=changed,different_from_six_arrival=reference_changes,
                mean_policy_total_variation=absolute/total)


def audit(m,seed):
    torch.set_num_threads(1)
    identity = fingerprint(m,seed,True)
    run = OUT/"training"/m["id"]/f"seed{seed}"
    folder = OUT/"audit"/m["id"]/f"seed{seed}"
    evidence = dict(training=identity,case=digest(ANCHOR),auditor=digest(__file__))
    with run_lock(folder):
        mark = folder/"verified.json"
        if mark.exists() and read(mark)["identity"]==evidence:
            return read(mark)
        spec = read(run.parent/"freeze.json")["spec"]
        first = torch.load(run/"checkpoint_initial.pt",map_location="cpu",weights_only=False)
        final = torch.load(run/"checkpoint_final.pt",map_location="cpu",weights_only=False)
        last = torch.load(run/"checkpoint_last.pt",map_location="cpu",weights_only=False)
        for cp,epoch in ((first,0),(final,1500)):
            if (cp["epoch"]!=epoch or cp["seed"]!=seed or cp["identity"]!=identity["training"]
                    or cp["model_sha"]!=state_hash(cp["model"])):
                raise ValueError("Initial or deployment weights differ")
        epochs = read_csv(run/"epochs.csv")
        shop,cfg = load_instance_csv(ANCHOR),environment_config(config())
        calibration = [population_shop(spec["calibration_domain"],i) for i in range(spec["calibration_shops"])]
        previous,retained,best = first["model_sha"],None,(-1.,-1)
        exact_best,exact_weights,roundoff_differences = (Fraction(-1),-1),None,[]
        accepted = steps = aux = total = epoch = opt = 0
        roles,hashes = Counter(),[]
        expected = ["on_policy_ppo"]*8+["branch_explore","witness_replay","greedy_before","greedy_after"]
        greedy = None
        for batch in range(1,126):
            r = read(run/f"batches/{batch:04}.json")
            rows,u,gen = r["rows"],r["update"],r["generated"]
            if ([v["role"] for v in rows]!=expected or u["batch"]!=batch or u["epoch"]!=batch*12
                    or u["behavior_sha"]!=previous or previous==u["updated_sha"]
                    or rows[9]["completed"]!=u["witness_return"] or u["gradient_norm"]<=0
                    or any(not math.isfinite(u[k]) for k in ("gradient_norm","actor_loss","critic_loss","entropy","paired_policy_loss"))
                    or (greedy is not None and rows[10]["completed"]!=greedy)):
                raise ValueError("The PPO update or physical witness differs")
            if any(v["sampled_decisions"]<=0 for v in rows[:8]+gen[:2]):
                raise ValueError("A recorded on-policy epoch contains no sampled decisions")
            previous,greedy = u["updated_sha"],rows[-1]["completed"]
            for row in rows:
                hit,count = settle(shop,cfg,row)
                csv = epochs[epoch]
                epoch += 1
                if (row["epoch"]!=epoch or int(csv["epoch"])!=epoch or csv["role"]!=row["role"]
                        or int(csv["completed"])!=hit or int(csv["steps"])!=count):
                    raise ValueError("The plotted epoch differs from its trajectory")
                total += hit
                steps += count
                hashes.append(object_hash(row["actions"]))
                roles[row["role"]] += 1
            training_shop = population_shop(spec["generated_domain"]+101*seed,batch-1)
            if (r["generated_shop"]!=stream_hash(training_shop)
                    or [v["role"] for v in gen]!=["on_policy_ppo","on_policy_ppo","paired_reference"]
                    or u["generated_reference_orders"]!=gen[-1]["completed"]
                    or [v["completed"]-gen[-1]["completed"] for v in gen[:2]]!=u["sampled_minus_reference_orders"]):
                raise ValueError("Paired policy-gradient terminal returns differ")
            for row in gen:
                aux += settle(training_shop,cfg,row)[1]
            due = batch==1 or batch%25==0
            checks = r["calibration"]
            if len(checks)!=(len(calibration) if due else 0):
                raise ValueError("Wrong checkpoint selection schedule")
            if due:
                for inst,row in zip(calibration,checks,strict=True):
                    aux += settle(inst,cfg,row)[1]
                proposed = (float(np.mean([v["eta"] for v in checks])),greedy)
                rational = (sum(Fraction(v["completed"],v["orders"]) for v in checks)/len(checks),greedy)
                if rational>exact_best:
                    exact_best,exact_weights = rational,previous
                if proposed>best:
                    best,retained,accepted = proposed,previous,accepted+1
                    hit = True
                else:
                    hit = False
                if exact_weights!=retained:
                    roundoff_differences.append(batch)
            else:
                hit = False
            delta = spec["update_steps"]+(spec["prefit_steps"] if batch==1 else 0)
            opt += delta
            if (u["accepted"]!=hit or u["retained_sha"]!=retained or u["accepted_policies"]!=accepted
                    or u["incumbent_orders"]!=best[1] or abs(u["calibration_eta"]-best[0])>1e-12
                    or (u["steps"],u["imagined_steps"],u["optimizer_steps"])!=(steps,aux,delta)):
                raise ValueError("Checkpoint selection or physical work counters differ")
        seal = read(run/"complete.json")
        if (epoch!=len(epochs) or epoch!=1500 or (steps,aux,opt)!=(seal["steps"],seal["imagined_steps"],seal["optimizer_steps"])
                or state_hash(last["learner"])!=previous or final["model_sha"]!=retained):
            raise ValueError("The sealed policy disagrees with completed training")
        diagnostics = policy_change(first["model"],final["model"],last["graph"]["frames"],spec)
        result = dict(identity=evidence,method=m["id"],seed=seed,epochs=epoch,steps=steps,auxiliary_steps=aux,
            on_time=total,all_resolved=epoch*shop.order_count,roles=dict(roles),optimizer_steps=opt,
            initial_network=first["model_sha"],final_network=retained,retained_greedy_orders=best[1],
            calibration_eta=best[0],ordered_traces=object_hash(hashes),policy_change=diagnostics,
            exact_calibration=dict(mean=str(exact_best[0]),same_final_policy=exact_weights==retained,
                                   differing_checkpoints=roundoff_differences))
        atomic_json(mark,result)
        return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method")
    p.add_argument("--seed",type=int,choices=(1,2,3))
    p.add_argument("--reference",action="store_true")
    args = p.parse_args()
    if args.reference:
        result = calibration_reference()
        print("18 calibration shops, six-arrival mean",result["mean_eta"],flush=True)
        raise SystemExit(0)
    plan = read(PLAN)
    for m in plan["methods"]:
        if m["role"] in ("main","ablation") and (not args.method or args.method==m["id"]):
            for s in ([args.seed] if args.seed else plan["training_seeds"]):
                a = audit(m,s)
                print(m["id"],s,a["epochs"],a["policy_change"],flush=True)
