import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from _bootstrap import ROOT
from agent.posterior_release import RELEASE,load_posterior
from result.storage import TEXT_SUFFIXES,atomic_json,digest,object_hash
from verify_price_release import verify

DEST = RELEASE.parent


def verify_sources_and_batches():
    with ZipFile(DEST/"evidence.zip") as archive:
        def check(member,expected):
            data = archive.read(member)
            if Path(member).suffix.lower() in TEXT_SUFFIXES:
                data = data.replace(b"\r\n",b"\n")
            if sha256(data).hexdigest()!=expected:
                raise ValueError(f"Changed portable training evidence: {member}")
        selection = json.loads(archive.read("selection.json"))
        sources = {**selection["program"]["common"]["files"],**selection["program"]["files"]}
        batches = 0
        for m in selection["plan"]["methods"]:
            if m["role"] not in ("main","ablation"):
                continue
            folder = f'training/{m["id"]}'
            frozen = json.loads(archive.read(folder+"/freeze.json"))
            sources.update(frozen["files"])
            for seed in selection["plan"]["training_seeds"]:
                run = f"{folder}/seed{seed}/"
                policy = selection["policies"][m["id"]][str(seed)]
                check(run+"complete.json",policy["completion"])
                seal = json.loads(archive.read(run+"complete.json"))
                if seal["identity"]!=object_hash(frozen) or seal["files"]["checkpoint_final.pt"]!=policy["checkpoint"]:
                    raise ValueError("The portable training seal disagrees with the selected checkpoint")
                for name in ("epochs.csv","updates.csv","resource_final.json","training_population.json"):
                    check(run+name,seal["files"][name])
                for i in range(1,126):
                    name = f"batches/{i:04}.json"
                    check(run+name,seal["files"][name])
                    batches += 1
        for name,expected in sources.items():
            check("sources/"+name,expected)
        source_case = f'sources/data/instances/fixed2/cases/{selection["plan"]["training_case"]}.csv'
        check(source_case,selection["training_case"])
    return len(sources),batches


def verify_posterior(replay,jobs):
    result = verify(replay,jobs,destination=DEST,release_dir=RELEASE,loader=load_posterior)
    count,batches = verify_sources_and_batches()
    return dict(**result,checked_frozen_source_assets=count,checked_training_batches=batches,
                release_sha256=digest(DEST/"manifest.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description="Recompute the paired posterior-return pilot from its public records")
    p.add_argument("--replay",action="store_true")
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--receipt",action="store_true")
    a = p.parse_args()
    result = verify_posterior(a.replay,a.jobs)
    if a.receipt:
        atomic_json(ROOT/"result/paired_search_comparison/report/deployment_verification.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
