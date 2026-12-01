"""Reconcile generated PPO episodes, selected policies and the empirical witness at each update."""
import numpy as np


def verify_block(record, previous, spec, seed, batch):
    from build_tree_corpus import population_shop
    from result.storage import object_hash
    rows=record["rows"]
    u=record["update"]
    expected=["on_policy_ppo"]*8+["branch_explore","witness_replay","greedy_before","greedy_after"]
    if [r["role"] for r in rows]!=expected or len(record["generated"])!=3:
        raise ValueError("The registered complete-episode budget was not followed")
    if (len(record["calibration"]) not in (0,spec["calibration_shops"]) or u["batch"]!=batch
            or u["epoch"]!=12*batch or rows[9]["completed"]!=u["witness_return"]):
        raise ValueError("A measured training witness or calibration batch is missing")
    if any(r["sampled_decisions"]<=0 for r in (*rows[:8],*record["generated"])):
        raise ValueError("A claimed PPO trajectory has no actual sampled action")
    generated=population_shop(spec["generated_domain"]+seed*101,batch-1)
    if (record["generated_shop"]!=object_hash([generated.proc_times,generated.order_product,generated.arrival_times,generated.due_dates])
            or any(r["orders"]!=generated.order_count or r["role"]!="on_policy_ppo" for r in record["generated"])):
        raise ValueError("The training or scoring procedure used a different generated shop")
    if previous and previous["updated_sha"]!=u["behavior_sha"]:
        raise ValueError("PPO did not continue from its actual previous policy")
    if previous and rows[-2]["completed"]!=previous["greedy"]:
        raise ValueError("Successive greedy rollouts of the same policy disagree")
    best=previous["best"] if previous else (-1,-1.)
    proposed=rows[-1]["completed"]
    should_measure=proposed>best[0] or (proposed==best[0] and (batch%5==0 or batch==125))
    if should_measure!=bool(record["calibration"]):
        raise ValueError("Checkpoint selection used an unregistered calibration schedule")
    trial=(proposed,float(np.mean([r["eta"] for r in record["calibration"]]))) if should_measure else best
    accepted=trial>best
    objective=trial if accepted else best
    weight=u["updated_sha"] if accepted else previous["retained_sha"]
    if (u["accepted"]!=accepted or weight!=u["retained_sha"] or u["incumbent_orders"]!=objective[0]
            or abs(u["calibration_eta"]-objective[1])>1e-10 or u["accepted_policies"]!=(previous["accepted"] if previous else 0)+accepted):
        raise ValueError("Stored weights do not match the retained feasible policy")
    extra=sum(r["steps"] for r in (*record["generated"],*record["calibration"]))
    fixed=sum(r["steps"] for r in rows)
    if (u["steps"]!=(previous["steps"] if previous else 0)+fixed or
            u["imagined_steps"]!=(previous["aux"] if previous else 0)+extra or
            u["optimizer_steps"]!=spec["update_steps"]+(spec["prefit_steps"] if batch==1 else 0)):
        raise ValueError("Learning and environment work counters are inconsistent")
    return dict(best=objective,updated_sha=u["updated_sha"],retained_sha=weight,accepted=u["accepted_policies"],
                greedy=proposed,steps=u["steps"],aux=u["imagined_steps"])
