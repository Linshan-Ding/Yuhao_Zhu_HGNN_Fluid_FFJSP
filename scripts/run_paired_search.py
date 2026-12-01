"""Run the registered posterior-return pilot with independent, recoverable Windows processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_price_comparison import available_commit
from result.paired_methods import check_roster,seeds_for
from result.storage import atomic_json,run_lock

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"result/paired_search_comparison"
PLAN = ROOT/"configs/paired_search_comparison.json"


def prepare_training_inputs():
    shared = ROOT/"result/drl_epoch_pilot/rounds/r15/freeze.json"
    public = ROOT/"docs/paired-search-comparison/shared_training_inputs.json"
    if public.is_file():
        record = json.loads(public.read_text(encoding="utf-8"))
        with run_lock(shared.parent):
            if shared.exists() and json.loads(shared.read_text(encoding="utf-8"))!=record:
                raise ValueError("Shared training inputs differ from the published evidence")
            if not shared.exists():
                atomic_json(shared,record)


def tasks(phase,plan):
    arms = check_roster(plan)
    if phase=="train":
        return [(f'{m["id"]}_{s}',["scripts/train_paired_dispatch.py",m["id"],"--seed",str(s)])
                for s in plan["training_seeds"] for m in arms if m["role"] in ("main","ablation")]
    return [(f'{m["id"]}_{s}',["scripts/compare_paired_search.py","evaluate",m["id"],str(s)])
            for m in arms for s in seeds_for(m,plan)]


def run(phase,capacity):
    if capacity<1:
        raise ValueError("The process limit must be positive")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if phase=="train":
        prepare_training_inputs()
    queue = tasks(phase,plan)
    path = OUT/"logs"/phase
    env = dict(os.environ,PYTHONUTF8="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    flags = subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0
    workers,error,next_launch = {},None,0.
    with run_lock(path):
        while workers or (queue and not error):
            for name,(child,log,record) in list(workers.items()):
                code = child.poll()
                if code is not None:
                    log.close()
                    atomic_json(path/f"{name}.json",dict(**record,ended=time.time(),returncode=code))
                    del workers[name]
                    print(name,code,flush=True)
                    if code and not error:
                        error = f"{name} failed with exit code {code}"
            commit = available_commit()
            if (queue and not error and len(workers)<capacity and time.monotonic()>=next_launch
                    and (commit is None or commit>=4*2**30)):
                name,args = queue.pop(0)
                cmd = [sys.executable,"-B","-u","-X","utf8",*args]
                log = (path/f"{name}.log").open("a",encoding="utf-8")
                try:
                    child = subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=flags)
                except BaseException:
                    log.close()
                    raise
                record = dict(argv=cmd,pid=child.pid,started=time.time(),available_commit=commit)
                atomic_json(path/f"{name}.json",record)
                workers[name] = (child,log,record)
                print("Started",name,child.pid,flush=True)
                next_launch = time.monotonic()+10
            atomic_json(path/"status.json",dict(active=list(workers),pending=[k for k,_ in queue],failure=error))
            if workers or (queue and not error):
                time.sleep(3)
        if error:
            raise RuntimeError(error)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("train","evaluate","finish","all"))
    p.add_argument("--jobs",type=int,default=4)
    args = p.parse_args()
    if args.phase in ("train","evaluate"):
        run(args.phase,args.jobs)
    else:
        if args.phase=="all":
            run("train",args.jobs)
        prefix = [sys.executable,"-B","-u","-X","utf8"]
        subprocess.run([*prefix,"scripts/compare_paired_search.py","prepare"],check=True,cwd=ROOT)
        run("evaluate",args.jobs)
        subprocess.run([*prefix,"scripts/publish_paired_search.py"],check=True,cwd=ROOT)
        subprocess.run([*prefix,"scripts/verify_paired_search.py","--replay","--receipt","--jobs",str(args.jobs)],check=True,cwd=ROOT)
        outcome = json.loads((OUT/"report/verdict.json").read_text(encoding="utf-8"))
        raise SystemExit(0 if outcome["passed"] else 2)
