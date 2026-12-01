"""Run the selected paired posterior-return scheduling paper from a clean checkout."""

import argparse
from collections import Counter, deque
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from _bootstrap import ROOT
from paper_study.design import Study
from result.storage import atomic_json, disk_check, run_lock
from run_price_comparison import available_commit

STAGES = (
    "plan",
    "prepare",
    "train-main",
    "train-ablations",
    "train-controls",
    "evaluate",
    "reference",
    "timing",
    "report",
    "verify",
    "all",
    "smoke",
)
ORDER = (
    "prepare",
    "train-main",
    "train-ablations",
    "train-controls",
    "evaluate",
    "reference",
    "timing",
    "report",
    "verify",
)


def plan(study):
    tiers = dict(Counter(row["tier"] for row in study.cells()))
    return dict(
        main=study.settings["main"],
        methods=len(study.methods),
        seeds=study.seeds,
        training_jobs=len(study.training_jobs()),
        epochs_per_job=study.epochs,
        tiers=tiers,
        online_episodes=len(study.evaluation_jobs()) * sum(tiers.values()),
    )


def command(study, action, *item):
    mode = "smoke" if study.smoke else "formal"
    return [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        "-u",
        str(ROOT / "scripts/paper_worker.py"),
        mode,
        str(study.root),
        action,
        *map(str, item),
    ]


def worker_env():
    return dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONUTF8="1",
    )


def room(method, action, smoke, active):
    import psutil

    memory = psutil.virtual_memory().available
    commit = available_commit()
    q_training = action == "train" and method in {"dqn", "ddqn"} and not smoke
    # CUDA-enabled Torch also reserves Windows commit when these CPU-only jobs import its DLLs.
    physical = (8 if q_training else 1.5) * 2**30
    virtual = (9 if q_training else 5 if active else 1.75) * 2**30
    return memory >= physical and (commit is None or commit >= virtual), dict(ram=memory, commit=commit)


def bounded_jobs(study, action, sequence, capacity):
    queue, active = deque(sequence), {}
    limit = min(capacity, os.cpu_count() or 1)
    logs = study.root / "logs" / action
    logs.mkdir(parents=True, exist_ok=True)
    next_launch, failure, waiting_since = 0.0, None, None
    retries = set()
    try:
        while active or (queue and not failure):
            for item, (proc, log, record) in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                log.close()
                del active[item]
                atomic_json(
                    logs / f"{item[0]}_s{item[1]}.json", dict(**record, ended=time.time(), returncode=code)
                )
                if code:
                    tail = Path(log.name).read_text(encoding="utf-8", errors="replace")[-4000:]
                    memory_error = any(
                        msg in tail.lower()
                        for msg in (
                            "winerror 1455",
                            "页面文件太小",
                            "paging file is too small",
                            "out of memory",
                            "memoryerror",
                        )
                    )
                    if memory_error and limit > 1 and item not in retries and not failure:
                        retries.add(item)
                        limit = 1
                        queue.appendleft(item)
                        print(f"Retrying {item} serially after memory pressure", flush=True)
                    else:
                        failure = f"{item} failed ({code}); {log.name}\n{tail}"
                else:
                    print(f"[OK] {item[0]} seed {item[1]}", flush=True)
            if queue and not failure and len(active) < limit and time.monotonic() >= next_launch:
                item = queue[0]
                ok, memory = room(item[0], action, study.smoke, bool(active))
                if ok:
                    waiting_since = None
                    queue.popleft()
                    key = f"{item[0]}_s{item[1]}"
                    log = (logs / (key + ".log")).open("a", encoding="utf-8")
                    try:
                        proc = subprocess.Popen(
                            command(study, action, *item),
                            cwd=ROOT,
                            env=worker_env(),
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                        )
                    except BaseException:
                        log.close()
                        raise
                    record = dict(
                        method=item[0], seed=item[1], pid=proc.pid, started=time.time(), available=memory
                    )
                    active[item] = proc, log, record
                    atomic_json(logs / (key + ".json"), record)
                    print(f"[start] {key} pid={proc.pid}", flush=True)
                    next_launch = time.monotonic() + (10 if os.name == "nt" else 1)
                elif not active:
                    if waiting_since is None:
                        waiting_since = time.monotonic()
                        print(f"Waiting for available memory to start {item}: {memory}", flush=True)
                    if time.monotonic() - waiting_since >= 180:
                        raise MemoryError(
                            f"Insufficient memory to start {item}; available bytes {memory}. Resume this stage when memory is available."
                        )
            if active or (queue and not failure):
                time.sleep(0.5)
    except BaseException:
        for proc, log, _ in active.values():
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
            log.close()
        raise
    if failure:
        raise RuntimeError(failure)


def drive(study, stage, capacity):
    if stage.startswith("train-"):
        group = {"train-main": "main", "train-ablations": "ablation", "train-controls": "other"}[stage]
        jobs = [(m, s) for m, s in study.training_jobs() if study.methods[m]["role"] == group]
        bounded_jobs(study, "train", jobs, capacity)
    elif stage == "evaluate":
        subprocess.run(command(study, "seal"), env=worker_env(), cwd=ROOT, check=True)
        bounded_jobs(study, "evaluate", study.evaluation_jobs(), capacity)
    else:
        subprocess.run(command(study, stage), env=worker_env(), cwd=ROOT, check=True)


def launch(study, stage, capacity):
    if stage == "plan":
        print(json.dumps(plan(study), indent=2, ensure_ascii=False))
        return
    disk_check(study.root, reserve_gb=1 if study.smoke else 5)
    with run_lock(study.root / "coordinator"):
        if stage in {"all", "smoke"} and (study.root / "verified.json").is_file():
            print(f"[verify] Rechecking the completed experiment in {study.root}", flush=True)
            drive(study, "verify", capacity)
            return
        for phase in ORDER if stage in {"all", "smoke"} else (stage,):
            print(f"[{phase}] {study.root}", flush=True)
            drive(study, phase, capacity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=STAGES, default="all")
    parser.add_argument(
        "jobs", type=int, nargs="?", help="maximum concurrent independent training/evaluation jobs"
    )
    parser.add_argument("--output", type=Path, help="separate output directory for this experiment")
    args = parser.parse_args()
    smoke = args.stage == "smoke"
    root = args.output or ROOT / "result" / ("paired_paper_smoke" if smoke else "paired_paper")
    study = Study(root.resolve(), smoke)
    jobs = study.settings["jobs"] if args.jobs is None else args.jobs
    if jobs < 1:
        parser.error("jobs must be a positive integer")
    launch(study, args.stage, jobs)


if __name__ == "__main__":
    main()
