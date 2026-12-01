"""Certify CS24's reachable count using the official action set and a physical upper bound.

Reads the archived fixed-instance data only for an independent existence check.
Writes aggregate evidence. No action, schedule, per-order outcome or episode identifier
is exported. This script is independent of policy training and online inference.
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CASE = "CS24-R1.3-K1.5-r1"
FIXTURE = ROOT / "data" / "instances" / "fixed2" / "cases" / f"{CASE}.csv"
ARCHIVE = ROOT / "result" / "instance" / CASE / "runs" / f"ppo_{CASE}_s3" / "raw"
RESULT = ROOT / "result" / "drl_epoch_pilot" / "oracle" / "cs24_reachability.json"


def _windows_memory_cap(byte_limit):
    from ctypes import wintypes as wt

    size = ctypes.c_size_t

    class Basic(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
                    ("flags", wt.DWORD), ("working_min", size), ("working_max", size),
                    ("process_count", wt.DWORD), ("affinity", size), ("priority", wt.DWORD),
                    ("scheduling", wt.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("process_memory", size),
                    ("job_memory", size), ("peak_process", size), ("peak_job", size)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wt.LPCWSTR)
    kernel.CreateJobObjectW.restype = wt.HANDLE
    kernel.SetInformationJobObject.argtypes = (wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD)
    kernel.AssignProcessToJobObject.argtypes = (wt.HANDLE, wt.HANDLE)
    kernel.GetCurrentProcess.restype = wt.HANDLE
    job = kernel.CreateJobObjectW(None, None)
    limit = Extended()
    limit.basic.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    limit.process_memory = byte_limit
    if (not job or not kernel.SetInformationJobObject(job, 9, ctypes.byref(limit), ctypes.sizeof(limit))
            or not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())):
        raise ctypes.WinError(ctypes.get_last_error())
    return job  # Keep the memory-limiting job handle open until this process ends.


def _resource_limits(memory_mb):
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    import psutil

    process = psutil.Process()
    if hasattr(process, "cpu_affinity"):
        process.cpu_affinity([process.cpu_affinity()[-1]])
    if os.name == "nt":
        handle = _windows_memory_cap(memory_mb * 1024**2)
    else:
        import resource
        cap = memory_mb * 1024**2
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS, (cap if hard < 0 else min(cap, hard), hard))
        handle = None
    return process, handle


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _physical_upper(instance, seconds, memory_mb):
    import numpy as np
    from ortools import __version__ as ortools_version
    from ortools.sat.python import cp_model
    from environment.offline_cpsat import _TimeScale, _build_cpsat, _horizon, _require_integer_proc_times
    from environment.problem import Problem

    problem = Problem(instance)
    _require_integer_proc_times(problem)
    orders = list(range(instance.order_count))
    scale = _TimeScale(instance.arrival_times, orders)
    # Legal event times arise only at an arrival or after adding integer durations.
    # Check that simulator tolerances and floating-point additions cannot merge
    # distinct event-grid points or flip a deadline comparison on this fixture.
    frac = np.asarray(scale.fracs)
    grid_separation = float(np.diff(np.r_[frac, frac[0] + 1.0]).min())
    due_residual = np.remainder(instance.due_dates[:, None] - frac[None, :], 1.0)
    due_separation = float(np.minimum(due_residual, 1.0 - due_residual).min())
    operations = instance.order_count * instance.stage_count
    horizon = float(instance.arrival_times.max() + operations * instance.proc_times.max())
    float_guard = 2e-9 + 4.0 * (operations + 1) * math.ulp(horizon)
    if min(grid_separation, due_separation) <= float_guard:
        raise ValueError("this fixture needs a separate audit of event-time tolerance")
    model, served, _, _, _ = _build_cpsat(problem, scale, orders, dict.fromkeys(orders, 0),
                                           {i: scale.arrival(i) for i in orders}, {},
                                           (_horizon(problem) + 1) * scale.K)
    model.maximize(sum(served.values()))
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.max_memory_in_mb = memory_mb
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"physical bound solve ended with {solver.status_name(status)}")
    return dict(status=solver.status_name(status), upper_completed=int(math.ceil(solver.best_objective_bound)),
                feasible_physical_completed=int(round(solver.objective_value)), branches=solver.num_branches,
                conflicts=solver.num_conflicts, seconds=solver.wall_time, workers=1,
                solver_memory_mb=memory_mb, ortools=ortools_version, time_grid_modulus=scale.K,
                minimum_distinct_event_spacing=grid_separation, minimum_deadline_distance=due_separation,
                tolerance_guard=float_guard)


def _collect_candidates(instance):
    import numpy as np
    from data.generator import load_instance_csv
    from result.recording import records

    manifest = json.loads((ARCHIVE / "manifest.json").read_text(encoding="utf-8"))
    metadata = {}
    for row in records(ARCHIVE, "episodes"):
        if row["kind"] == "real":
            metadata[row["episode_id"]] = row["instance"]
    for key in set(metadata.values()):
        item = manifest["instances"][key]
        raw_path = ARCHIVE / item["file"]
        if _sha(raw_path) != item["sha256"]:
            raise ValueError("archived physical input checksum mismatch")
        old = load_instance_csv(raw_path)
        if (old.product_count, old.stage_count, old.machines_per_stage) != (
                instance.product_count, instance.stage_count, instance.machines_per_stage):
            raise ValueError("archived shop dimensions differ")
        for name in ("proc_times", "order_product", "arrival_times", "due_dates"):
            if not np.array_equal(getattr(old, name), getattr(instance, name)):
                raise ValueError(f"archived physical inputs differ in {name}")
    # Compact bitmasks check every order exactly once. Transition chunks are
    # streamed below only for the highest claimed real completed episodes.
    totals = {}
    for row in records(ARCHIVE, "orders"):
        episode = row["episode_id"]
        if episode not in metadata or row["episode_reason"] != "resolved":
            continue
        seen, good = totals.get(episode, (0, 0))
        bit = 1 << int(row["order"])
        if seen & bit or row["outcome"] not in (0, 1):
            raise ValueError("archived terminal order record repeated or invalid")
        totals[episode] = seen | bit, good + row["outcome"]
    complete = (1 << instance.order_count) - 1
    candidates = {ep: good for ep, (seen, good) in totals.items() if seen == complete}
    best = max(candidates.values())
    traces = {ep: [] for ep in sorted(candidates) if candidates[ep] == best}
    for row in records(ARCHIVE, "decisions"):
        if row["episode_id"] in traces:
            traces[row["episode_id"]].append(row)
    return traces.values(), best, len(metadata), len(candidates)


def _action_tuple(raw, env):
    if raw.get("wait"):
        return (-1, -1, -1)
    if "tuple" in raw:
        return tuple(raw["tuple"])
    order, machine = int(raw["order"]), int(raw["machine"])
    return env.problem.task_of(order, int(env.stage[order])), machine, order


def _legal_lower(instance):
    from configs.experiment import config, environment_config
    from environment.public import SchedulingEnv
    from environment.interfaces import Dispatch, Wait

    traces, reported, real_count, completed_count = _collect_candidates(instance)
    cfg = environment_config(config())
    checks = []
    for trace in traces:
        env = SchedulingEnv(instance, cfg)
        waits, candidate_checks = 0, 0
        digest = hashlib.sha256()
        for i, row in enumerate(sorted(trace, key=lambda x: x["step"]), start=1):
            if env.done or env.step_count + 1 != i or row["step"] != i or abs(row["start"] - env.now) > 1e-9:
                raise ValueError("recorded decision time/index disagrees with fresh simulator")
            raw = _action_tuple(row["action"], env)
            legal = set(env.candidate_actions())
            archived = {(-1, -1, -1) if a.get("wait") else (a["task"], a["machine"], a["order"])
                        for a in row["legal_actions"]}
            if raw not in legal or archived != legal:
                raise ValueError("fresh legal action set disagrees with archived decision")
            candidate_checks += len(legal)
            task, machine, order = raw
            action = Wait() if task < 0 else Dispatch(order, machine)
            waits += task < 0
            reward, done, info = env.step(action)
            if (abs(env.now - row["end"]) > 1e-9 or done != row["done"] or
                    abs(reward - row["reward"]) > 1e-12 or
                    any(info[k] != row["info"][k] for k in ("d_completed", "d_discarded", "truncated"))):
                raise ValueError("fresh event transition differs from archived decision")
            digest.update(json.dumps([i, row["start"], raw, env.now, reward], separators=(",", ":")).encode())
        if not env.done or env.truncated or env.n_completed != reported:
            raise ValueError("archived count did not reproduce to normal termination")
        checks.append(dict(completed=env.n_completed, failed=env.n_discarded, decisions=env.step_count,
                           waits=waits, checked_legal_candidates=candidate_checks,
                           complete_legal_sets_equal=env.step_count, terminated=env.done,
                           truncated=env.truncated, witness_digest=digest.hexdigest()))
    return dict(lower_completed=max(item["completed"] for item in checks), real_episodes_scanned=real_count,
                complete_real_episodes_scanned=completed_count, verified_witnesses=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wall-seconds", type=float, default=90.0)
    parser.add_argument("--memory-mb", type=int, default=1024)
    args = parser.parse_args()
    process, _job = _resource_limits(args.memory_mb)
    from data.generator import load_instance_csv

    instance = load_instance_csv(FIXTURE)
    upper = _physical_upper(instance, args.wall_seconds, min(args.memory_mb, 512))
    lower = _legal_lower(instance)
    lo, hi = lower["lower_completed"], upper["upper_completed"]
    if lo > hi:
        raise AssertionError("certified bounds are inconsistent")
    sources = [Path(__file__), ROOT / "environment/env.py", ROOT / "environment/problem.py",
               ROOT / "environment/public.py", ROOT / "environment/offline_cpsat.py",
               ROOT / "configs/experiment.py", ROOT / "configs/experiment.yaml", ROOT / "result/recording.py"]
    memory = process.memory_info()
    evidence = dict(
        case=CASE, orders=instance.order_count, action_space="all eligible dispatches and legal machine-dominance wait",
        reachable_lower=lo, reachable_upper=hi, status="PROVEN" if lo == hi else "BOUNDED",
        lower=lower, physical_relaxation=upper,
        argument="Deleting work for unsuccessful orders from any legal trace gives a feasible relaxed physical "
                 "schedule for its successful orders. The relaxation also permits arbitrary idling. "
                 "A witnessed legal count equal to its proven upper bound certifies the reachable optimum.",
        fixture_sha256=_sha(FIXTURE), archive_manifest_sha256=_sha(ARCHIVE / "manifest.json"),
        source_sha256={p.relative_to(ROOT).as_posix(): _sha(p) for p in sources},
        process_memory_cap_mb=args.memory_mb, process_affinity=process.cpu_affinity(),
        observed_peak_or_current_rss_mb=round(getattr(memory, "peak_wset", memory.rss) / 1024**2, 2),
    )
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    temp = RESULT.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(RESULT)
    print(f"{evidence['status']} reachable interval [{lo}, {hi}] out of {instance.order_count}")


if __name__ == "__main__":
    main()
