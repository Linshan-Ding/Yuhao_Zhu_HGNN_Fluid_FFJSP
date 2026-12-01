"""Equal-case comparisons with one independent observation per case and policy seed."""
from fractions import Fraction
import math


def check_roster(plan):
    methods = plan["methods"]
    ids = [m["id"] for m in methods]
    roles = [m["role"] for m in methods]
    candidates = [m["policy"] for m in methods if m["role"] in ("main","ablation")]
    if (not 1 <= len(methods) <= min(15,plan["method_limit_including_main"])
            or len(set(ids)) != len(ids) or roles.count("main") != 1
            or not set(roles) <= {"main","ablation","rule","other"}
            or len(set(candidates)) != len(candidates) or not ({"rule","other"} & set(roles))):
        raise ValueError("Invalid independent method roster or method limit")
    if plan["epochs_per_seed"] != 1500 or plan["training_seeds"] != [1,2,3]:
        raise ValueError("Expected three independent 1,500-epoch policies")
    return methods


def seeds_for(method, plan):
    return (0,) if method["policy"] in ("rule","planner","native_six") else tuple(plan["training_seeds"])


def summarize(plan, cases, scores):
    methods = check_roster(plan)
    ids = {m["id"]: m for m in methods}
    units = {r["case"]: int(r["orders"]) for r in cases}
    if not units or len(units) != len(cases) or min(units.values()) < 1:
        raise ValueError("Missing or duplicate evaluation case")
    outcomes = {}
    for r in scores:
        method, case, seed = r["method"], r["case"], int(r["seed"])
        key = (method,case,seed)
        count, orders = int(r["completed"]), int(r["orders"])
        if (method not in ids or case not in units or seed not in seeds_for(ids[method],plan)
                or key in outcomes or orders != units[case] or not 0 <= count <= orders
                or float(r["seed"]) != seed or float(r["completed"]) != count or float(r["orders"]) != orders
                or not math.isclose(float(r["eta"]), count/orders, rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f"Invalid or duplicate paired observation: {key}")
        outcomes[key] = Fraction(count,orders)
    values, means = {}, {}
    for m in methods:
        mid = m["id"]
        seeds = seeds_for(m,plan)
        for case in units:
            if any((mid,case,s) not in outcomes for s in seeds):
                raise ValueError(f"Missing case or seed for {mid} on {case}")
            values[mid,case] = sum(outcomes[mid,case,s] for s in seeds) / len(seeds)
        means[mid] = sum(values[mid,c] for c in units) / len(units)
    external = [m["id"] for m in methods if m["role"] in ("rule","other")]
    pairs, eligible = [], []
    for m in methods:
        mid = m["id"]
        if m["role"] not in ("main","ablation"):
            continue
        qualifies = True
        for other in ids:
            if other == mid:
                continue
            diffs = [values[mid,c]-values[other,c] for c in units]
            wins, losses = sum(d>0 for d in diffs), sum(d<0 for d in diffs)
            delta = means[mid]-means[other]
            superior = delta>0 and wins>losses
            if other in external:
                qualifies &= superior
            pairs.append(dict(candidate=mid,other=other,mean_delta=float(delta),wins=wins,
                              ties=len(units)-wins-losses,losses=losses,superior=superior))
        if qualifies:
            eligible.append(mid)
    # Stable registration order breaks exact ties after preferring the original main policy.
    best = max(eligible,key=lambda mid:(means[mid],ids[mid]["role"]=="main")) if eligible else None
    leaders = {}
    for c in units:
        maximum = max(values[mid,c] for mid in ids)
        leaders[c] = {mid for mid in ids if values[mid,c]==maximum}
    ranking = [dict(method=mid,role=ids[mid]["role"],mean_eta=float(means[mid]),exact_mean=str(means[mid]),
                    sole_first=sum(w=={mid} for w in leaders.values()),
                    tied_first=sum(mid in w and len(w)>1 for w in leaders.values()),
                    cases=len(units),seeds=len(seeds_for(ids[mid],plan)),qualifies=mid in eligible)
               for mid in sorted(ids,key=lambda mid:-means[mid])]
    case_scores = [dict(case=c,method=m,orders=units[c],seed_mean_eta=float(values[m,c]),
                        exact_eta=str(values[m,c])) for c in units for m in ids]
    return dict(selected=best,eligible=eligible,passed=best is not None),ranking,pairs,case_scores
