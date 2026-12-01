"""Run independent training jobs or paired evaluations within the registered comparison."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from result.storage import atomic_json, run_lock

OUT = ROOT / "result/price_comparison"
PLAN = ROOT / "configs/price_comparison.json"


def available_commit():
    if os.name != "nt":
        return None
    buf = ctypes.create_string_buffer(64)
    struct.pack_into("I", buf, 0, 64)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(buf):
        raise OSError("Cannot read available Windows commit")
    return struct.unpack("=II7Q", buf.raw)[5]


def jobs_for(phase):
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    methods = plan["methods"]
    if len(methods) > min(15,plan["method_limit_including_main"]) or len({m["id"] for m in methods}) != len(methods):
        raise ValueError("Invalid comparison roster")
    if phase == "train":
        return [(f'{m["id"]}_{s}', ["scripts/train_price_family.py", m["id"], "--seed", str(s)])
                for s in plan["training_seeds"] for m in methods if m["role"] == "ablation"]
    tasks = []
    for m in methods:
        seeds = (0,) if m["policy"] in ("rule", "planner", "native_six") else plan["training_seeds"]
        for s in seeds:
            tasks.append((f'{m["id"]}_{s}', ["scripts/compare_price_family.py", "evaluate", "--method", m["id"], "--seed", str(s)]))
    return tasks


def run(phase, capacity):
    if capacity < 1:
        raise ValueError("Jobs must be positive")
    directory = OUT / "logs" / phase
    pending = jobs_for(phase)
    active, failure = {}, None
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","MKL_NUM_THREADS"):
        env[k] = "1"
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with run_lock(directory):
        next_start = 0.
        while active or (pending and failure is None):
            for key, (proc, stream, receipt) in list(active.items()):
                status = proc.poll()
                if status is None:
                    continue
                stream.close()
                atomic_json(directory/f"{key}.json",dict(**receipt,ended=time.time(),returncode=status))
                del active[key]
                print(key, status, flush=True)
                if status and failure is None:
                    failure = f"{key} exited {status}; see {directory/key}.log"
            commit = available_commit()
            if (failure is None and pending and len(active)<capacity and time.monotonic()>=next_start
                    and (commit is None or commit >= 4*2**30)):
                key, args = pending.pop(0)
                argv = [sys.executable, "-B", "-u", "-X", "utf8", *args]
                stream = (directory/f"{key}.log").open("a",encoding="utf-8")
                try:
                    proc = subprocess.Popen(argv,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,creationflags=flags)
                except BaseException:
                    stream.close()
                    raise
                receipt = dict(argv=argv, pid=proc.pid, started=time.time(), available_commit=commit)
                active[key] = proc, stream, receipt
                atomic_json(directory/f"{key}.json",receipt)
                print("Started", key, proc.pid, flush=True)
                next_start = time.monotonic()+12
            atomic_json(directory/"status.json",dict(active=list(active),pending=[k for k,_ in pending],failure=failure))
            if active or (pending and failure is None):
                time.sleep(4)
        if failure:
            raise RuntimeError(failure)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("train","evaluate","finish","all"))
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    if args.phase in ("train","evaluate"):
        run(args.phase,args.jobs)
    else:
        if args.phase=="all":
            run("train",args.jobs)
        prefix=[sys.executable,"-B","-u","-X","utf8"]
        subprocess.run([*prefix,"scripts/compare_price_family.py","prepare"],cwd=ROOT,check=True)
        run("evaluate",args.jobs)
        subprocess.run([*prefix,"scripts/publish_price_comparison.py"],cwd=ROOT,check=True)
        subprocess.run([*prefix,"scripts/verify_price_release.py","--replay","--receipt",
                        str(OUT/"report/deployment_verification.json")],cwd=ROOT,check=True)
        verdict=json.loads((OUT/"report/verdict.json").read_text(encoding="utf-8"))
        raise SystemExit(0 if verdict["passed"] else 2)
