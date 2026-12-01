"""Recompute the limited-roster result using the portable files, optionally rerunning the winning policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from math import lcm
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from _bootstrap import ROOT
import torch

from agent.deployment import DEFAULT_RELEASE, load_deployed
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from result.paired_methods import check_roster, seeds_for, summarize
from result.storage import atomic_json, digest, object_hash, read_csv
from run_redesign_pilot import episode
from run_price_comparison import available_commit

DEST=ROOT/"docs/price-comparison"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_integer_ordering(plan,cases,scores,outcome,ranking,pairs):
    methods={m["id"]:m for m in plan["methods"]}
    scale=lcm(*(c["orders"] for c in cases))*len(plan["training_seeds"])
    points={mid:{c["case"]:0 for c in cases} for mid in methods}
    for r in scores:
        n=len(seeds_for(methods[r["method"]],plan))
        multiplier,remainder=divmod(scale,r["orders"]*n)
        if remainder:
            raise ValueError("The common integer scale does not represent all observations")
        points[r["method"]][r["case"]]+=r["completed"]*multiplier
    totals={mid:sum(vector.values()) for mid,vector in points.items()}
    for r in ranking:
        if abs(r["mean_eta"]-totals[r["method"]]/(scale*len(cases)))>1e-12:
            raise ValueError("Integer-weighted mean differs")
    accepted={mid for mid,m in methods.items() if m["role"] in ("main","ablation")}
    for r in pairs:
        candidate,other=r["candidate"],r["other"]
        differences=[points[candidate][key]-points[other][key] for key in points[candidate]]
        wins=sum(d>0 for d in differences)
        losses=sum(d<0 for d in differences)
        ties=len(differences)-wins-losses
        if (wins,ties,losses)!=(r["wins"],r["ties"],r["losses"]):
            raise ValueError("Integer-weighted case outcomes differ")
        if methods[other]["role"] in ("rule","other") and (totals[candidate]<=totals[other] or wins<=losses):
            accepted.discard(candidate)
    best=max((mid for mid in methods if mid in accepted),
             key=lambda mid:(totals[mid],methods[mid]["role"]=="main"),default=None)
    if set(outcome["eligible"])!=accepted or outcome["selected"]!=best:
        raise ValueError("Independent integer arithmetic gives a different promotion")


def replay_seed(seed, *, destination=DEST, release_dir=DEFAULT_RELEASE, loader=load_deployed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model=loader(seed,release_dir)
    method=read(release_dir/"manifest.json")["method_id"]
    cfg=environment_config(config())
    with ZipFile(destination/"evidence.zip") as z, TemporaryDirectory() as tmp:
        cases=json.loads(z.read("panel/manifest.json"))["cases"]
        expected=json.loads(z.read(f"eval/{method}/seed{seed}/scores.json"))
        for row,record in zip(cases,expected,strict=True):
            path=Path(tmp)/(row["case"]+".csv")
            path.write_bytes(z.read("panel/"+row["file"]))
            if digest(path)!=row["sha"] or record["case"]!=row["case"]:
                raise ValueError("Incorrect portable fixed case or case ordering")
            shop=load_instance_csv(path,tier="price-confirm",instance_id=row["case"])
            value,_=episode(model,"design",shop,cfg)
            if value["trace_sha"]!=record["trace_sha"] or value["completed"]!=record["completed"]:
                raise ValueError(f"Released actions differ on {row['case']}, seed {seed}")
    return len(cases)


def verify(replay=False,jobs=1,*,destination=DEST,release_dir=DEFAULT_RELEASE,loader=load_deployed):
    if jobs<1:
        raise ValueError("Jobs must be positive")
    torch.set_num_threads(1)
    receipt=read(destination/"manifest.json")
    if any(digest(destination/name)!=sha for name,sha in receipt["files"].items()):
        raise ValueError("A published result or its evidence package changed")
    stored=read(destination/"verdict.json")
    with ZipFile(destination/"evidence.zip") as z:
        get=lambda f:json.loads(z.read(f))
        selection=get("selection.json")
        plan=selection["plan"]
        cases=get("panel/manifest.json")["cases"]
        methods=check_roster(plan)
        scores=[]
        for m in methods:
            for seed in seeds_for(m,plan):
                folder=f'eval/{m["id"]}/seed{seed}'
                seal=get(folder+"/complete.json")
                raw=get(folder+"/scores.json")
                traces=get(folder+"/traces.json")
                if seal["identity"]["policy"]!=selection["policies"][m["id"]][str(seed)]:
                    raise ValueError("The scored method differs from its sealed input")
                for r,t,case in zip(raw,traces,cases,strict=True):
                    if (r["case"]!=case["case"] or t["case"]!=r["case"] or r["method"]!=m["id"] or r["seed"]!=seed
                            or r["trace_sha"]!=object_hash(t["trace"]) or r["steps"]!=len(t["trace"])
                            or r["completed"]!=sum(step["completed"] for step in t["trace"])):
                        raise ValueError("A published dispatch trajectory differs from the reported score")
                    scores.append(r)
        outcome,ranking,pairs,_=summarize(plan,cases,scores)
        verify_integer_ordering(plan,cases,scores,outcome,ranking,pairs)
        if (outcome!=receipt["outcome"] or any(stored[k]!=v for k,v in outcome.items())
                or stored["observations"]!=len(scores) or stored["methods"]!=len(ranking) or stored["cases"]!=len(cases)):
            raise ValueError("The independent ordering or promotion outcome changed")
        for r,saved in zip(ranking,read_csv(destination/"ranking.csv"),strict=True):
            if (r["method"]!=saved["method"] or r["exact_mean"]!=saved["exact_mean"]
                    or any(r[k]!=int(saved[k]) for k in ("sole_first","tied_first"))):
                raise ValueError("The published ordering differs from the integer counts")
        for r,saved in zip(pairs,read_csv(destination/"pairs.csv"),strict=True):
            if (r["candidate"]!=saved["candidate"] or r["other"]!=saved["other"] or
                    any(r[k]!=int(saved[k]) for k in ("wins","ties","losses"))):
                raise ValueError("Incorrect published win/tie/loss tally")
        histories=read_csv(destination/"epochs.csv")
        audits=read(destination/"training_audits.json")
        for m in (m for m in methods if m["role"] in ("main","ablation")):
            for s in (1,2,3):
                rows=[r for r in histories if r["method"]==m["id"] and int(r["seed"])==s]
                audit=next(a for a in audits if a["method"]==m["id"] and a["seed"]==s)
                if ([int(r["epoch"]) for r in rows]!=list(range(1,1501))
                        or any(int(r["orders"])!=24 or abs(float(r["eta"])-int(r["completed"])/24)>1e-12 for r in rows)
                        or sum(int(r["steps"]) for r in rows)!=audit["steps"] or audit["all_resolved"]!=36000
                        or audit["identity"]["training"]!=selection["policies"][m["id"]][str(s)]):
                    raise ValueError("The public epoch curve disagrees with the physical replay")
        expected={(m["id"],s):0 for m in methods for s in seeds_for(m,plan) if s}
        all_curves=read_csv(destination/"all_learning_curves.csv")
        for r in all_curves:
            key=r["method"],int(r["seed"])
            if (key not in expected or int(r["epoch"])!=expected[key]+1 or int(r["orders"])!=24
                    or not 0<=int(r["on_time"])<=24):
                raise ValueError("Unregistered or misaligned control training curve")
            expected[key]+=1
        if any(n!=1500 for n in expected.values()):
            raise ValueError("An independent learning method lacks completed epochs")
        replayed=0
        if outcome["passed"]:
            if receipt["weights"]!=digest(release_dir/"manifest.json"):
                raise ValueError("Numerical release differs from the selected method")
            weights=read(release_dir/"manifest.json")
            if weights["method_id"]!=outcome["selected"]:
                raise ValueError("The deployed policy is not the selected model")
            if replay:
                free=available_commit()
                workers=min(jobs,3) if free is None else max(1,min(jobs,3,free//(4*2**30)))
                replay_one=partial(replay_seed,destination=destination,release_dir=release_dir,loader=loader)
                if workers==1:
                    replayed=sum(replay_one(s) for s in (1,2,3))
                else:
                    with ProcessPoolExecutor(max_workers=workers) as pool:
                        replayed=sum(pool.map(replay_one,(1,2,3)))
            else:
                for seed in (1,2,3):
                    loader(seed,release_dir)
    return dict(**outcome,methods=len(methods),cases=len(cases),paired_episodes=len(scores),
                candidate_training_epochs=len(histories),all_learning_epochs=len(all_curves),
                replayed_deployed_episodes=replayed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--jobs",type=int,default=3,help="Maximum independent seed replay processes")
    parser.add_argument("--receipt",type=Path,help="Save the verified outcome and identity of the portable release")
    args=parser.parse_args()
    result=verify(args.replay,args.jobs)
    if args.receipt:
        atomic_json(args.receipt,dict(**result,release_sha256=digest(DEST/"manifest.json")))
    print(json.dumps(result,ensure_ascii=False,indent=2))
