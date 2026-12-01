"""Construct policy-conditioned action values only from complete, physically crossed continuations."""
import argparse
import json
from _bootstrap import ROOT
import numpy as np

from result.storage import atomic_json,digest,replace_file,run_lock
SOURCE=ROOT/"result/drl_epoch_pilot/qa/policy_option_returns"
ASSET=ROOT/"configs/drl_rounds/assets/option_returns.npz"
METADATA=ASSET.with_suffix(".json")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def cross(row):
    chosen=np.asarray(row["proposal"],dtype=np.int64)
    if len(set(chosen))!=len(chosen) or not 2<=len(chosen)<=3 or int(chosen[0])!=row["reference"]:
        raise ValueError("Invalid reference or duplicate proposed action")
    actions=len(row["frame"])
    returns=np.full((actions,3,3),-32768,dtype=np.int16)
    for p in row["results"]:
        a,k,w=p["action"],p["option"],p["world"]
        if returns[a,k,w]!=-32768 or a not in chosen or len(p["tape"])!=p["steps"] or len(p["fulfilled"])!=p["completed"]:
            raise ValueError("Repeated, missing or inconsistent complete option return")
        returns[a,k,w]=p["completed"]
    if (np.any(returns[chosen]==-32768) or returns[chosen[0],0,0]!=row["actual_reference"]
            or np.count_nonzero(returns!=-32768)!=len(chosen)*9):
        raise ValueError("All three continuations must share the same three feasible futures")
    return chosen,returns


def pack(count,seal):
    frames,returns,lengths,anchors,owners,shops=[],[],[],[],[],[]
    measures=[]
    for i in range(count):
        folder=SOURCE/f"shops/{i:04}"
        proof=read(folder/"verified.json")
        if (proof["shop"]!=i or proof["rows"]!=digest(folder/"crossed.json") or proof["roots"]!=3
                or proof["identity"]["source"]!=digest(SOURCE/"collect.py") or proof["identity"]["protocol"]!=digest(SOURCE/"PROTOCOL.md")
                or proof["identity"]["features"]!=digest(ROOT/"agent/price_actor.py") or proof["identity"]["physics"]!=digest(ROOT/"agent/resource_prices.py")):
            raise ValueError("An input to the measured policy option corpus changed")
        rows=read(folder/"crossed.json")
        if [r["window"] for r in rows]!=[0,1,2] or [r["tick"] for r in rows]!=sorted({r["tick"] for r in rows}):
            raise ValueError("Ambiguous temporal windows")
        for row in rows:
            chosen,raw=cross(row)
            frame=np.asarray(row["frame"],dtype=np.float32)
            if frame.shape!=(len(row["raw"]),37) or not np.isfinite(frame).all():
                raise ValueError("An invalid public observation entered the corpus")
            if not np.all(np.array([frame[:,-1].argmax(),frame[:,34].argmax(),frame[:,29].argmax()])==row["policy_choices"]):
                raise ValueError("Option identities or public proposals disagree with the actual state")
            values=raw[chosen].astype(np.float64)
            values-=values[0,0,:].copy()[None,None,:]
            # Leave each conditional future out when selecting a first action and a fixed subsequent policy.
            for w in range(3):
                observed=np.delete(values,w,axis=2)
                means=observed.mean(2)
                a,k=np.unravel_index(means.argmax(),means.shape)
                adaptive=int(observed.max(1).mean(1).argmax())
                fixed_k=int(means[adaptive].argmax())
                allowed=observed.min(2)>.0
                protected=np.where(allowed,means,-np.inf)
                wa,wk=np.unravel_index(protected.argmax(),protected.shape) if allowed.any() else (0,0)
                measures.append(dict(shop=i,window=row["window"],world=w,expected_then_best=values[a,k,w],
                    hindsight_then_expected=values[adaptive,fixed_k,w],two_world_agreement=values[wa,wk,w],
                    first_action_contribution=values[a,k,w]-values[0,k,w],expected_penalty=observed.max(1).mean(1).max()-means.max()))
            frames.append(frame)
            # Retain every matched world, including ties, instead of treating an unqueried row as a negative label.
            label=np.full_like(raw,-32768)
            label[chosen]=values.astype(np.int16)
            lengths.append(len(frame))
            returns.append(label)
            anchors.append(row["reference"])
            owners.append(i)
        shops.append({k:proof[k] for k in ("shop","stream","orders","roots","complete_pairs","trajectory_steps","replay_steps","rows")})
    if len({s["stream"] for s in shops})!=count:
        raise ValueError("Repeated training stream")
    summary=dict(shops=count,roots=len(frames),conditional_futures=3,total_rollouts=sum(s["complete_pairs"] for s in shops),
        trajectory_steps=sum(s["trajectory_steps"] for s in shops),means={k:float(np.mean([r[k] for r in measures])) for k in
            ("expected_then_best","hindsight_then_expected","two_world_agreement","first_action_contribution","expected_penalty")})
    with run_lock(SOURCE/"pack"):
        atomic_json(SOURCE/f"pack/diagnostic_{count}.json",dict(**summary,rows=measures))
        if seal:
            if count!=54:
                raise ValueError("The registered training corpus consists of 54 catalogs")
            if ASSET.exists() or METADATA.exists():
                m=read(METADATA)
                if digest(ASSET)!=m["sha256"] or m["shops"]!=shops:
                    raise ValueError("The registered option corpus changed")
            else:
                f=ASSET.with_suffix(".partial")
                with f.open("wb") as stream:
                    np.savez_compressed(stream,frames=np.concatenate(frames),returns=np.concatenate(returns),
                        offsets=np.r_[0,np.cumsum(lengths)].astype(np.int32),reference=np.asarray(anchors,dtype=np.int16),
                        shop=np.asarray(owners,dtype=np.int16))
                replace_file(f,ASSET)
                atomic_json(METADATA,dict(sha256=digest(ASSET),shops=shops,summary=summary,nodes=len(frames),
                    packer=digest(__file__),options=["six","deadline","low"],source=digest(SOURCE/"collect.py")))
    print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shops",type=int,required=True)
    p.add_argument("--seal",action="store_true")
    a=p.parse_args()
    pack(a.shops,a.seal)
