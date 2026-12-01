"""Freeze, run and aggregate the 15-method paired scheduling pilot."""
import argparse
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from _bootstrap import ROOT
import torch

from agent.price_family import build_price_policy
from agent.tree_baseline import RecourseReference
from configs.experiment import config, environment_config
from data.generator import load_instance_csv, save_instance_csv
from evaluate_drl_epochs import Entry, artifact, load
from result.paired_methods import check_roster, seeds_for, summarize
from result.provenance import evaluation_hash
from result.storage import atomic_json, digest, object_hash, run_lock, state_hash, write_csv
import run_redesign_pilot as old
from train_drl_epoch_controls import FAMILIES, STUDY, specs_for
from train_drl_epochs import ANCHOR, read, round_path
from train_price_family import OUT, PLAN


@lru_cache
def fixed_entries():
    entries = {}
    for (_,method,seed), run, spec in old.controls("archive"):
        entries[method,seed] = Entry("fixed",method,seed,run,spec)
    for family in FAMILIES:
        for spec in specs_for(family)[1]:
            entries[spec.method,spec.seed] = Entry("fixed",spec.method,spec.seed,
                STUDY/"controls"/family/"runs"/spec.name,spec)
    return entries


def training_root(m):
    return round_path(15) if m["role"]=="main" else OUT/"training"/m["id"]


def fingerprint(m, seed, thorough=False):
    mid, policy = m["id"], m["policy"]
    if m["role"] in ("main","ablation"):
        root = training_root(m)
        ident, run = read(root/"freeze.json"), root/f"seed{seed}"
        seal = read(run/"complete.json")
        if (ident["spec"].get("price_policy","deep") != policy or ident["training_case"] != digest(ANCHOR)
                or seal["identity"]!=object_hash(ident) or seal["seed"]!=seed or seal["epoch"]!=1500
                or seal["optimizer_steps"]<=0):
            raise ValueError(f"Invalid independent training: {mid}, seed {seed}")
        files = seal["files"] if thorough else ("checkpoint_final.pt",)
        if any(digest(run/k)!=seal["files"][k] for k in files):
            raise ValueError(f"Training evidence differs for {mid}, seed {seed}")
        if thorough and any(digest(ROOT/k)!=v for k,v in ident["files"].items()):
            raise ValueError(f"Changed training program for {mid}")
        return dict(checkpoint=seal["files"]["checkpoint_final.pt"],training=object_hash(ident),
                    completion=digest(run/"complete.json"),epochs=seal["epoch"])
    if policy=="fixed":
        entry = fixed_entries()[mid,seed]
        return dict(checkpoint=artifact(entry),spec=object_hash(asdict(entry.spec)),
                    completion=digest(entry.run/"completion_manifest.json"),epochs=1500)
    if policy=="planner":
        return dict(planner=artifact(Entry("planner",mid,0)))
    if policy=="native_six":
        return dict(implementation=digest(ROOT/"agent/causal_six.py"))
    if policy=="rule":
        return dict(rule=mid,implementation=digest(ROOT/"agent/rules.py"))
    raise ValueError(f"No complete policy factory: {mid}")


def instantiate(m,seed):
    mid, kind = m["id"], m["policy"]
    if m["role"] in ("main","ablation"):
        root = training_root(m)
        ident = read(root/"freeze.json")
        saved = torch.load(root/f"seed{seed}/checkpoint_final.pt",map_location="cpu",weights_only=False)
        if (saved["spec"]!=ident["spec"] or saved["identity"]!=object_hash(ident) or saved["epoch"]!=1500
                or saved["model_sha"]!=state_hash(saved["model"]) or saved["seed"]!=seed):
            raise ValueError("The numerical model does not match its training receipt")
        model = build_price_policy(saved["spec"])
        model.load_state_dict(saved["model"],strict=True)
        return model.eval(), "design"
    if kind=="native_six":
        return RecourseReference({},"six_only"), "design"
    entry = fixed_entries()[mid,seed] if kind=="fixed" else Entry(kind,mid,seed)
    model, public = load(entry)
    return model, "design" if public else "reference"


def code_identity():
    files = ("configs/price_comparison.json","scripts/compare_price_family.py","result/paired_methods.py",
             "scripts/run_redesign_pilot.py","scripts/evaluate_drl_epochs.py","scripts/train_drl_epoch_controls.py",
             "agent/deployment.py","agent/price_family.py","agent/tree_baseline.py")
    return dict(files={k:digest(ROOT/k) for k in files},environment=evaluation_hash(),episode=old.EPISODE_HASH)


def frozen_inputs():
    plan, receipt = read(PLAN), read(OUT/"selection.json")
    if receipt["program"]!=code_identity() or receipt["plan"]!=plan:
        raise ValueError("The roster or the paired evaluation program changed after selection")
    return plan, receipt


def prepare():
    plan = read(PLAN)
    methods = check_roster(plan)
    if plan["replicates_per_cell"]!=3 or len(old.CELLS)!=18 or plan["training_case"]!=old.CASE:
        raise ValueError("Unexpected comparison design")
    with run_lock(OUT/"preparation"):
        files = {m["id"]:{str(s):fingerprint(m,s,thorough=True) for s in seeds_for(m,plan)} for m in methods}
        spec = dict(plan=plan,program=code_identity(),policies=files,training_case=digest(ANCHOR))
        selection = OUT/"selection.json"
        if selection.exists():
            saved = read(selection)
            if {k:saved[k] for k in spec}!=spec:
                raise ValueError("Selection already sealed for different programs or weights")
        else:
            if (OUT/"panel").exists() or (OUT/"eval").exists():
                raise ValueError("The independent panel already exists without a frozen selection")
            atomic_json(selection,dict(**spec,selected_unix=time.time()))
        folder = OUT/"panel"
        manifest = folder/"manifest.json"
        if not manifest.exists():
            old_hashes = {row["sha"] for base in (STUDY,old.STUDY)
                          for p in (base/"panels").glob("*/manifest.json") for row in read(p)}
            old_hashes.add(digest(ANCHOR))
            rows = []
            for cell,(orders,rho,due) in enumerate(old.CELLS):
                for rep in range(plan["replicates_per_cell"]):
                    inst = old.cell_case(plan["case_panel"],cell,rep)
                    file = save_instance_csv(inst,folder/f"{inst.instance_id}.csv")
                    sha = digest(file)
                    if sha in old_hashes:
                        raise ValueError(f"Repeated test or training shop: {inst.instance_id}")
                    old_hashes.add(sha)
                    rows.append(dict(case=inst.instance_id,cell=cell,orders=orders,rho=rho,due=due,
                                     replicate=rep,file=file.name,sha=sha))
            atomic_json(manifest,dict(selection=digest(selection),cases=rows))
        with TemporaryDirectory() as tmp:
            for row in panel(plan):
                regenerated = old.cell_case(plan["case_panel"],row["cell"],row["replicate"])
                saved = save_instance_csv(regenerated,Path(tmp)/row["file"])
                if digest(saved)!=row["sha"]:
                    raise ValueError("An evaluation shop differs from its registered generator seed")
    print("Frozen 15 methods and 54 paired cases", flush=True)


def panel(plan):
    manifest = read(OUT/"panel/manifest.json")
    rows = manifest["cases"]
    if manifest["selection"]!=digest(OUT/"selection.json") or len(rows)!=54 or len({r["sha"] for r in rows})!=54:
        raise ValueError("Invalid panel or selection identity")
    for row,(cell,rep) in zip(rows,((c,r) for c in range(18) for r in range(3)),strict=True):
        file = OUT/"panel"/row["file"]
        if ((row["cell"],row["replicate"])!=(cell,rep)
                or tuple(old.CELLS[cell])!=(row["orders"],row["rho"],row["due"])
                or row["case"]!=f'p{plan["case_panel"]}-c{cell:02}-r{rep}' or row["file"]!=row["case"]+".csv"
                or digest(file)!=row["sha"]):
            raise ValueError(f"Incorrect fixed evaluation case: {file}")
    return rows


def evaluation_id(m,seed,frozen):
    identity = fingerprint(m,seed)
    if identity!=frozen["policies"][m["id"]][str(seed)]:
        raise ValueError("Weights differ from the pre-evaluation selection")
    return dict(method=m["id"],seed=seed,selection=digest(OUT/"selection.json"),
                panel=digest(OUT/"panel/manifest.json"),policy=identity)


def verified_scores(folder, identity):
    seal = read(folder/"complete.json")
    if seal["identity"]!=identity or set(seal["files"])!={"scores.json","traces.json"}:
        raise ValueError(f"Incompatible evaluation: {folder}")
    if any(digest(folder/k)!=v for k,v in seal["files"].items()):
        raise ValueError(f"Damaged evaluation: {folder}")
    rows = read(folder/"scores.json")
    for r,trace in zip(rows,read(folder/"traces.json"),strict=True):
        if (r["case"]!=trace["case"] or r["trace_sha"]!=object_hash(trace["trace"])
                or len(trace["trace"])!=r["steps"] or sum(t["completed"] for t in trace["trace"])!=r["completed"]
                or r["method"]!=identity["method"] or r["seed"]!=identity["seed"]):
            raise ValueError("The action trace and recorded fulfilled orders differ")
    return rows


def evaluate(mid,seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan, frozen = frozen_inputs()
    m = next((m for m in check_roster(plan) if m["id"]==mid),None)
    if m is None or seed not in seeds_for(m,plan):
        raise ValueError("Unregistered method or seed")
    cases = panel(plan)
    identity = evaluation_id(m,seed,frozen)
    folder = OUT/"eval"/mid/f"seed{seed}"
    with run_lock(folder):
        if not (folder/"complete.json").exists():
            model, family = instantiate(m,seed)
            cfg = environment_config(config())
            rows, traces = [], []
            for case in cases:
                instance = load_instance_csv(OUT/"panel"/case["file"],tier="price-confirm",instance_id=case["case"])
                outcome, trace = old.episode(model,family,instance,cfg)
                rows.append(dict(method=mid,seed=seed,case=case["case"],cell=case["cell"],**outcome))
                traces.append(dict(case=case["case"],trace=trace))
            atomic_json(folder/"scores.json",rows)
            atomic_json(folder/"traces.json",traces)
            atomic_json(folder/"complete.json",dict(identity=identity,
                        files={k:digest(folder/k) for k in ("scores.json","traces.json")}))
        rows = verified_scores(folder,identity)
        if [r["case"] for r in rows]!=[r["case"] for r in cases]:
            raise ValueError("The registered case sequence changed")
    print(mid,seed,len(rows),flush=True)


def report():
    plan,frozen = frozen_inputs()
    cases = panel(plan)
    rows = []
    for m in check_roster(plan):
        for seed in seeds_for(m,plan):
            identity = evaluation_id(m,seed,frozen)
            rows.extend(verified_scores(OUT/"eval"/m["id"]/f"seed{seed}",identity))
    verdict,ranks,pairs,per_case = summarize(plan,cases,rows)
    dest = OUT/"report"
    with run_lock(dest):
        write_csv(dest/"seed_scores.csv",[{k:v for k,v in r.items() if k!="fulfilled"} for r in rows])
        write_csv(dest/"ranking.csv",ranks)
        write_csv(dest/"pairs.csv",pairs)
        write_csv(dest/"case_means.csv",per_case)
        atomic_json(dest/"verdict.json",dict(**verdict,selection=digest(OUT/"selection.json"),
            cases=len(cases),methods=len(ranks),observations=len(rows),
            files={k:digest(dest/k) for k in ("seed_scores.csv","ranking.csv","pairs.csv","case_means.csv")}))
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","evaluate","report"))
    parser.add_argument("--method")
    parser.add_argument("--seed",type=int)
    args = parser.parse_args()
    if args.command=="prepare":
        prepare()
    elif args.command=="evaluate":
        evaluate(args.method,args.seed)
    else:
        outcome = report()
        print(json.dumps(outcome),flush=True)
        raise SystemExit(0 if outcome["passed"] else 2)
