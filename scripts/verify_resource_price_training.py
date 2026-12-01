"""Check measured paired gains, model continuity, counter totals, and deployment selection."""
import numpy as np


def verify_block(record, previous, spec, seed, batch):
    from build_tree_corpus import population_shop
    from result.storage import object_hash
    u,rows,generated=record["update"],record["rows"],record["generated"]
    expected=["on_policy_ppo"]*8+["branch_explore","witness_replay","greedy_before","greedy_after"]
    if ([r["role"] for r in rows]!=expected or [r["role"] for r in generated]!=["on_policy_ppo"]*2+["paired_reference"]
            or u["batch"]!=batch or u["epoch"]!=batch*12 or rows[9]["completed"]!=u["witness_return"]):
        raise ValueError("Incomplete live policy sampling, witness or reference")
    shop=population_shop(spec["generated_domain"]+101*seed,batch-1)
    base=generated[-1]["completed"]
    if (record["generated_shop"]!=object_hash([shop.proc_times,shop.order_product,shop.arrival_times,shop.due_dates])
            or any(r["orders"]!=shop.order_count for r in generated)
            or any(r["sampled_decisions"]<=0 for r in rows[:8]+generated[:2]) or generated[-1]["sampled_decisions"]!=0
            or u["generated_reference_orders"]!=base or u["sampled_minus_reference_orders"]!=[r["completed"]-base for r in generated[:2]]):
        raise ValueError("The reference outcome or reported policy gradient advantages are inconsistent")
    if previous and (previous["updated_sha"]!=u["behavior_sha"] or previous["greedy"]!=rows[-2]["completed"]):
        raise ValueError("PPO weights or consecutive greedy episodes are inconsistent")
    best=previous["best"] if previous else (-1,-1.)
    score=rows[-1]["completed"]
    due=score>best[0] or (score==best[0] and batch%25==0)
    if len(record["calibration"])!=(spec["calibration_shops"] if due else 0):
        raise ValueError("The candidate was selected on an unregistered calibration schedule")
    proposed=(score,float(np.mean([r["eta"] for r in record["calibration"]]))) if due else best
    hit=proposed>best
    selected=max(proposed,best)
    weights=u["updated_sha"] if hit else previous["retained_sha"]
    if (hit!=u["accepted"] or weights!=u["retained_sha"] or u["incumbent_orders"]!=selected[0]
            or abs(u["calibration_eta"]-selected[1])>1e-10 or u["accepted_policies"]!=(previous["accepted"] if previous else 0)+hit):
        raise ValueError("Retained weights fail the published selection rule")
    fixed=sum(r["steps"] for r in rows)+(previous["steps"] if previous else 0)
    aux=sum(r["steps"] for r in generated+record["calibration"])+(previous["aux"] if previous else 0)
    if ((fixed,aux)!=(u["steps"],u["imagined_steps"]) or not np.isfinite(u["paired_policy_loss"])
            or u["optimizer_steps"]!=spec["update_steps"]+(spec["prefit_steps"] if batch==1 else 0)):
        raise ValueError("A work counter or learning update does not reconcile")
    return dict(best=selected,updated_sha=u["updated_sha"],retained_sha=weights,
                accepted=u["accepted_policies"],greedy=score,steps=fixed,aux=aux)
