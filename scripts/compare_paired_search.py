"""Freeze the complete 15-method roster, then generate and evaluate the independent panel."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from _bootstrap import ROOT
import torch

from agent.paired_dispatch import PairedDispatchActor
from build_tree_corpus import population_shop
import compare_price_family as previous
from configs.experiment import config,environment_config
from data.generator import load_instance_csv,save_instance_csv
from result.paired_methods import check_roster,seeds_for,summarize
from result.storage import atomic_json,digest,object_hash,run_lock,state_hash,write_csv
import run_redesign_pilot as benchmark
from train_drl_epochs import ANCHOR,read
from train_paired_dispatch import OUT,PLAN
from train_resource_prices import stream_hash


def fingerprint(m,seed,thorough=False):
    if m["role"] not in ("main","ablation"):
        return previous.fingerprint(m,seed,thorough)
    root = OUT/"training"/m["id"]
    run = root/f"seed{seed}"
    freeze = read(root/"freeze.json")
    seal = read(run/"complete.json")
    plan = read(PLAN)
    if (freeze["spec"]!=dict(plan["actor"],name=m["label"],policy=m["policy"]) or freeze["training_case"]!=digest(ANCHOR)
            or seal["identity"]!=object_hash(freeze) or seal["seed"]!=seed or seal["epoch"]!=1500
            or seal["optimizer_steps"]!=plan["actor"]["prefit_steps"]+125*plan["actor"]["update_steps"]):
        raise ValueError("The independent training receipt is incompatible")
    if thorough and any(digest(ROOT/f)!=h for f,h in freeze["files"].items()):
        raise ValueError("Frozen training code differs")
    for f in (seal["files"] if thorough else ("checkpoint_final.pt",)):
        if digest(run/f)!=seal["files"][f]:
            raise ValueError(f"Changed training evidence: {run/f}")
    return dict(checkpoint=seal["files"]["checkpoint_final.pt"],training=object_hash(freeze),
                completion=digest(run/"complete.json"),epochs=seal["epoch"])


def instantiate(m,seed):
    if m["role"] not in ("main","ablation"):
        return previous.instantiate(m,seed)
    root = OUT/"training"/m["id"]
    freeze = read(root/"freeze.json")
    cp = torch.load(root/f"seed{seed}/checkpoint_final.pt",map_location="cpu",weights_only=False)
    if (cp["epoch"]!=1500 or cp["seed"]!=seed or cp["spec"]!=freeze["spec"]
            or cp["model_sha"]!=state_hash(cp["model"]) or cp["identity"]!=object_hash(freeze)):
        raise ValueError("The candidate network differs from its training evidence")
    actor = PairedDispatchActor(cp["spec"])
    actor.load_state_dict(cp["model"],strict=True)
    return actor.eval(),"design"


def program():
    files = ("scripts/compare_paired_search.py","agent/paired_dispatch.py","scripts/train_paired_dispatch.py")
    return dict(common=previous.code_identity(),files={p:digest(ROOT/p) for p in files})


def inputs():
    selection = read(OUT/"selection.json")
    plan = read(PLAN)
    if selection["program"]!=program() or selection["plan"]!=plan or selection["training_case"]!=digest(ANCHOR):
        raise ValueError("A selected policy or evaluation program changed")
    return plan,selection


def cases(plan):
    manifest = read(OUT/"panel/manifest.json")
    rows = manifest["cases"]
    expected = [(i,r) for i in range(len(benchmark.CELLS)) for r in range(plan["replicates_per_cell"])]
    if (len(rows)!=54 or len({r["sha"] for r in rows})!=len(rows)
            or manifest["selection"]!=digest(OUT/"selection.json")):
        raise ValueError("Incomplete or duplicate independent panel")
    for r,(i,j) in zip(rows,expected,strict=True):
        key = f'p{plan["case_panel"]}-c{i:02}-r{j}'
        if ((r["cell"],r["replicate"])!=(i,j) or (r["orders"],r["rho"],r["due"])!=benchmark.CELLS[i]
                or r["case"]!=key or r["file"]!=key+".csv" or digest(OUT/"panel"/r["file"])!=r["sha"]):
            raise ValueError(f"Evaluation case differs: {key}")
    return rows


def prepare():
    plan = read(PLAN)
    methods = check_roster(plan)
    with run_lock(OUT/"preparation"):
        policies = {m["id"]:{str(s):fingerprint(m,s,True) for s in seeds_for(m,plan)} for m in methods}
        historical = read(previous.OUT/"selection.json")
        for m in methods:
            if m["role"] in ("rule","other") and policies[m["id"]]!=historical["policies"][m["id"]]:
                raise ValueError(f"The common external comparator changed: {m['id']}")
        body = dict(plan=plan,program=program(),policies=policies,training_case=digest(ANCHOR))
        marker = OUT/"selection.json"
        folder = OUT/"panel"
        if marker.exists():
            if any(read(marker)[k]!=v for k,v in body.items()):
                raise ValueError("This panel was already assigned to different inputs")
        else:
            if folder.exists() or (OUT/"eval").exists():
                raise ValueError("Evaluation evidence predates policy selection")
            atomic_json(marker,dict(**body,selected_unix=time.time()))
        if not (folder/"manifest.json").exists():
            historic = {digest(ANCHOR)}
            learned_streams = {stream_hash(load_instance_csv(ANCHOR))}
            corpus = read(ROOT/"configs/drl_rounds/assets/price_returns.json")
            learned_streams.update(s["stream"] for s in corpus["shops"])
            actor = plan["actor"]
            learned_streams.update(stream_hash(population_shop(actor["calibration_domain"],j))
                                   for j in range(actor["calibration_shops"]))
            learned_streams.update(stream_hash(population_shop(actor["generated_domain"]+101*s,j))
                                   for s in plan["training_seeds"] for j in range(125))
            for parent in (previous.STUDY,benchmark.STUDY):
                for file in (parent/"panels").glob("*/manifest.json"):
                    historic.update(r["sha"] for r in read(file))
            historic.update(r["sha"] for r in read(previous.OUT/"panel/manifest.json")["cases"])
            rows = []
            for i,(n,rho,due) in enumerate(benchmark.CELLS):
                for j in range(plan["replicates_per_cell"]):
                    inst = benchmark.cell_case(plan["case_panel"],i,j)
                    path = save_instance_csv(inst,folder/f"{inst.instance_id}.csv")
                    sha = digest(path)
                    stream = stream_hash(inst)
                    if sha in historic or stream in learned_streams:
                        raise ValueError("Evaluation case already used")
                    historic.add(sha)
                    rows.append(dict(case=inst.instance_id,cell=i,orders=n,rho=rho,due=due,replicate=j,file=path.name,sha=sha,stream=stream))
            atomic_json(folder/"manifest.json",dict(selection=digest(marker),cases=rows,
                excluded_training_streams=len(learned_streams),excluded_streams_sha=object_hash(sorted(learned_streams))))
        with TemporaryDirectory() as tmp:
            for r in cases(plan):
                original = benchmark.cell_case(plan["case_panel"],r["cell"],r["replicate"])
                if digest(save_instance_csv(original,Path(tmp)/r["file"]))!=r["sha"] or stream_hash(original)!=r["stream"]:
                    raise ValueError("Panel regeneration failed")
    print("Sealed weights and subsequently generated 54 paired shops",flush=True)


def evaluation_id(m,seed,selection):
    fp = fingerprint(m,seed)
    if fp!=selection["policies"][m["id"]][str(seed)]:
        raise ValueError("The evaluated policy differs from the sealed policy")
    return dict(method=m["id"],seed=seed,policy=fp,selection=digest(OUT/"selection.json"),
                panel=digest(OUT/"panel/manifest.json"))


def evaluate(mid,seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan,selection = inputs()
    m = next(m for m in check_roster(plan) if m["id"]==mid)
    if seed not in seeds_for(m,plan):
        raise ValueError("Unregistered seed")
    shops = cases(plan)
    identity = evaluation_id(m,seed,selection)
    folder = OUT/"eval"/mid/f"seed{seed}"
    with run_lock(folder):
        if not (folder/"complete.json").exists():
            actor,family = instantiate(m,seed)
            rows,traces = [],[]
            for case in shops:
                inst = load_instance_csv(OUT/"panel"/case["file"],tier="posterior-confirm",instance_id=case["case"])
                outcome,trace = benchmark.episode(actor,family,inst,environment_config(config()))
                rows.append(dict(method=mid,seed=seed,case=case["case"],cell=case["cell"],**outcome))
                traces.append(dict(case=case["case"],trace=trace))
            atomic_json(folder/"scores.json",rows)
            atomic_json(folder/"traces.json",traces)
            atomic_json(folder/"complete.json",dict(identity=identity,files={k:digest(folder/k) for k in ("scores.json","traces.json")}))
        rows = previous.verified_scores(folder,identity)
        if [r["case"] for r in rows]!=[r["case"] for r in shops]:
            raise ValueError("Wrong evaluation case sequence")
    print(mid,seed,len(rows),flush=True)


def report():
    from verify_price_release import verify_integer_ordering
    plan,selection = inputs()
    shops = cases(plan)
    rows = []
    for m in check_roster(plan):
        for s in seeds_for(m,plan):
            rows.extend(previous.verified_scores(OUT/"eval"/m["id"]/f"seed{s}",evaluation_id(m,s,selection)))
    outcome,ranks,pairs,by_case = summarize(plan,shops,rows)
    verify_integer_ordering(plan,shops,rows,outcome,ranks,pairs)
    dest = OUT/"report"
    with run_lock(dest):
        for name,table in (("ranking",ranks),("pairs",pairs),("case_means",by_case),
                           ("seed_scores",[{k:v for k,v in r.items() if k!="fulfilled"} for r in rows])):
            write_csv(dest/f"{name}.csv",table)
        atomic_json(dest/"verdict.json",dict(**outcome,methods=len(ranks),observations=len(rows),cases=len(shops),
            selection=digest(OUT/"selection.json"),files={p.name:digest(p) for p in dest.glob("*.csv")}))
    return outcome


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","evaluate","report"))
    p.add_argument("method",nargs="?")
    p.add_argument("seed",type=int,nargs="?")
    a = p.parse_args()
    if a.command=="prepare":
        prepare()
    elif a.command=="evaluate":
        evaluate(a.method,a.seed)
    else:
        print(report())
