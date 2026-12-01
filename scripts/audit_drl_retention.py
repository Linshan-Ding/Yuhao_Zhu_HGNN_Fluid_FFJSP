"""Compare recorded checkpoint choices against exact rational on-time order fractions."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

from _bootstrap import ROOT
import numpy as np
from result.storage import atomic_json,digest


def exact_return(rows):
    if not rows:
        raise ValueError("A calibration comparison requires complete shops")
    values=[]
    for row in rows:
        completed,orders=row["completed"],row["orders"]
        if type(completed) is not int or type(orders) is not int or not 0<=completed<=orders or orders==0:
            raise ValueError("Invalid integer order counts")
        values.append(Fraction(completed,orders))
    return sum(values,Fraction())/len(values)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def audit(number,seed,partial):
    run=ROOT/f"result/drl_epoch_pilot/rounds/r{number:02}/seed{seed}"
    progress=run/"progress.json"
    if not progress.is_file() and partial:
        return dict(seed=seed,epochs=0)
    last=read(progress)["batch"] if partial else 125
    if not partial and read(run/"complete.json")["epoch"]!=1500:
        raise ValueError("A final audit requires every completed training episode")
    reported=(-1,-1.)
    precise=(-1,Fraction(-1))
    retained=initial=None
    ties=[]
    exact_batch=None
    for i in range(1,last+1):
        block=read(run/f"batches/{i:04}.json")
        u=block["update"]
        if i==1:
            initial=u["behavior_sha"]
            exact_weights=initial
            retained=initial
        cases=block["calibration"]
        if cases:
            fixed=block["rows"][-1]["completed"]
            measured=(fixed,float(np.mean([x["eta"] for x in cases])))
            fraction=(fixed,exact_return(cases))
            if measured>reported:
                if fraction<precise:
                    raise ValueError("A rounding error favored a strictly worse policy")
                if fraction==precise:
                    ties.append(dict(epoch=u["epoch"],previous_exact_epoch=12*exact_batch,orders=fixed,
                                     exact_return=str(precise[1]),floating_change=measured[1]-reported[1]))
                reported=measured
                retained=u["updated_sha"]
            if fraction>precise:
                precise=fraction
                exact_weights=u["updated_sha"]
                exact_batch=i
        if (reported[0]!=u["incumbent_orders"] or abs(reported[1]-u["calibration_eta"])>1e-12
                or retained!=u["retained_sha"]):
            raise ValueError("Recorded retained weights do not reproduce the frozen selection program")
    return dict(seed=seed,epochs=12*last,fixed=precise[0],calibration_eta=str(precise[1]),
        earliest_maximum_epoch=12*exact_batch,reported_sha=retained,earliest_exact_sha=exact_weights,
        same_retained_weights=retained==exact_weights,roundoff_ties=ties)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round",type=int,required=True,choices=(14,15,16))
    p.add_argument("--progress",action="store_true")
    args=p.parse_args()
    result=dict(round=args.round,final=not args.progress,source=digest(Path(__file__)),
                seeds=[audit(args.round,s,args.progress) for s in (1,2,3)])
    folder=(ROOT/"result/drl_epoch_pilot/qa" if args.progress else ROOT/"docs/drl-epoch-pilot/evidence/engineering")
    atomic_json(folder/f"r{args.round:02}_exact_retention.json",result)
    print([(row["seed"],row["epochs"],len(row.get("roundoff_ties",())),row.get("same_retained_weights")) for row in result["seeds"]])
