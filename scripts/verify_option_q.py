"""Verify measured Q-learning transitions, target updates and the retained deployment policy."""
import numpy as np


def verify_block(record,previous,spec,seed,batch):
    from build_tree_corpus import population_shop
    from train_resource_prices import stream_hash
    rows,g,u=record["rows"],record["generated"],record["update"]
    expected=["epsilon_greedy"]*8+["branch_explore","witness_replay","greedy_before","greedy_after"]
    shop=population_shop(spec["generated_domain"]+101*seed,batch-1)
    if ([r["role"] for r in rows]!=expected or [r["role"] for r in g]!=["epsilon_greedy"]*2+["paired_reference"]
            or record["generated_shop"]!=stream_hash(shop) or any(r["orders"]!=shop.order_count for r in g)
            or u["batch"]!=batch or u["epoch"]!=12*batch or u["witness_return"]!=rows[9]["completed"]):
        raise ValueError("A registered complete Q-learning rollout differs")
    if (any(not 0<=r["random_decisions"]<=r["sampled_decisions"] or r["sampled_decisions"]<=0 for r in rows[:8]+g[:2])
            or any(r["random_decisions"] or r["sampled_decisions"] for r in rows[8:]+[g[-1]])
            or abs(u["epsilon"]-(.40-.34*(batch-1)/124))>1e-12):
        raise ValueError("The exploration schedule or action counters differ")
    if previous and (previous["updated_sha"]!=u["behavior_sha"] or previous["greedy"]!=rows[-2]["completed"]
                     or previous["target"]==u["target_sha"]):
        raise ValueError("Online/target updates are discontinuous")
    if (not 0<u["fixed_buffer"]<=2048 or not 0<u["generated_buffer"]<=3072 or
            any(not np.isfinite(u[k]) or u[k]<0 for k in ("fixed_td","generated_td","quantile_loss","gradient_norm"))
            or u["gradient_norm"]<=0 or u["updated_sha"]==u["behavior_sha"]):
        raise ValueError("Missing deep Q-learning update or experience buffer")
    best=previous["best"] if previous else (-1,-1.)
    proposed=rows[-1]["completed"]
    due=proposed>best[0] or (proposed==best[0] and (batch%10==0 or batch==125))
    if len(record["calibration"])!=(spec["calibration_shops"] if due else 0):
        raise ValueError("An unregistered calibrated checkpoint was chosen")
    trial=(proposed,float(np.mean([r["eta"] for r in record["calibration"]]))) if due else best
    hit=trial>best
    chosen=max(trial,best)
    weights=u["updated_sha"] if hit else previous["retained_sha"]
    fixed=sum(r["steps"] for r in rows)+(previous["steps"] if previous else 0)
    aux=sum(r["steps"] for r in g+record["calibration"])+(previous["aux"] if previous else 0)
    if (u["accepted"]!=hit or u["retained_sha"]!=weights or u["incumbent_orders"]!=chosen[0]
            or abs(u["calibration_eta"]-chosen[1])>1e-10 or u["steps"]!=fixed or u["imagined_steps"]!=aux
            or u["optimizer_steps"]!=spec["update_steps"]+(spec["prefit_steps"] if batch==1 else 0)
            or u["accepted_policies"]!=(previous["accepted"] if previous else 0)+hit):
        raise ValueError("The selected weights or measured work do not reconcile")
    return dict(best=chosen,greedy=proposed,updated_sha=u["updated_sha"],retained_sha=weights,target=u["target_sha"],
        steps=fixed,aux=aux,accepted=u["accepted_policies"])
